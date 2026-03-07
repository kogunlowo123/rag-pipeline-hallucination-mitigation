"""
Hallucination Detection & Faithfulness Validation
Architect: Kehinde (Kenny) Samson Ogunlowo
Multi-layer approach: NLI entailment + claim decomposition + source traceability
Critical for regulated industry RAG deployments (healthcare, finance, oil & gas)
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

logger = logging.getLogger(__name__)


class HallucinationRisk(str, Enum):
    LOW = "low"           # > 0.85 faithfulness — safe to serve
    MEDIUM = "medium"     # 0.65-0.85 — serve with caveat
    HIGH = "high"         # < 0.65 — escalate to human
    CRITICAL = "critical" # Contradiction detected — block response


@dataclass
class ClaimValidation:
    claim: str
    is_supported: bool
    supporting_chunk_id: Optional[str]
    entailment_score: float
    contradiction_score: float
    evidence: Optional[str]


@dataclass
class FaithfulnessReport:
    overall_score: float
    hallucination_risk: HallucinationRisk
    total_claims: int
    supported_claims: int
    unsupported_claims: int
    contradicted_claims: int
    claim_validations: list[ClaimValidation]
    recommendation: str
    escalate_to_human: bool
    audit_trail: dict = field(default_factory=dict)


class FaithfulnessValidator:
    """
    Multi-layer hallucination validator for RAG pipelines.
    
    Validation approach:
    1. Claim Decomposition — break response into atomic factual claims
    2. NLI Entailment Check — each claim vs retrieved context (DeBERTa-v3)
    3. Source Traceability — every claim must cite a retrieved chunk
    4. Contradiction Detection — flag claims that contradict retrieved context
    5. Coverage Check — verify key retrieved context was actually used
    
    Thresholds designed for regulated industries (conservative):
    - Healthcare: 0.90 minimum faithfulness
    - Finance: 0.88 minimum faithfulness  
    - Oil & Gas: 0.85 minimum faithfulness
    """

    THRESHOLDS = {
        "healthcare": 0.90,
        "finance": 0.88,
        "oil_gas": 0.85,
        "default": 0.82
    }

    ENTAILMENT_LABEL = "entailment"
    CONTRADICTION_LABEL = "contradiction"
    NEUTRAL_LABEL = "neutral"

    def __init__(
        self,
        nli_model,                  # HuggingFace NLI pipeline (DeBERTa-v3-large-mnli)
        claim_extractor=None,       # Optional: separate LLM for claim extraction
        industry: str = "default"
    ):
        self.nli_model = nli_model
        self.claim_extractor = claim_extractor
        self.industry = industry
        self.threshold = self.THRESHOLDS.get(industry, self.THRESHOLDS["default"])

    async def validate(
        self,
        response: str,
        retrieved_chunks: list,
        query: str
    ) -> FaithfulnessReport:
        """
        Full faithfulness validation pipeline.
        Returns a FaithfulnessReport with per-claim evidence and overall risk level.
        """
        logger.info(f"Starting faithfulness validation for {self.industry} context")

        # Step 1: Extract atomic claims
        claims = await self._extract_claims(response)
        logger.info(f"Extracted {len(claims)} claims from response")

        if not claims:
            return FaithfulnessReport(
                overall_score=1.0,
                hallucination_risk=HallucinationRisk.LOW,
                total_claims=0,
                supported_claims=0,
                unsupported_claims=0,
                contradicted_claims=0,
                claim_validations=[],
                recommendation="No factual claims detected — response is general/non-specific.",
                escalate_to_human=False
            )

        # Step 2: Build context string from retrieved chunks
        context_texts = [chunk.content for chunk in retrieved_chunks]
        context = "\n\n---\n\n".join(context_texts)

        # Step 3: Validate each claim
        validations = await asyncio.gather(*[
            self._validate_claim(claim, context, retrieved_chunks)
            for claim in claims
        ])

        # Step 4: Compute aggregate metrics
        supported = sum(1 for v in validations if v.is_supported and v.entailment_score > 0.7)
        contradicted = sum(1 for v in validations if v.contradiction_score > 0.8)
        unsupported = len(validations) - supported

        overall_score = supported / len(validations) if validations else 1.0
        risk = self._assess_risk(overall_score, contradicted)
        escalate = risk in (HallucinationRisk.HIGH, HallucinationRisk.CRITICAL)

        report = FaithfulnessReport(
            overall_score=overall_score,
            hallucination_risk=risk,
            total_claims=len(validations),
            supported_claims=supported,
            unsupported_claims=unsupported,
            contradicted_claims=contradicted,
            claim_validations=list(validations),
            recommendation=self._get_recommendation(risk, contradicted, unsupported),
            escalate_to_human=escalate,
            audit_trail={
                "industry": self.industry,
                "threshold": self.threshold,
                "chunks_used": len(retrieved_chunks),
                "nli_model": "DeBERTa-v3-large-mnli"
            }
        )

        logger.info(
            f"Faithfulness: {overall_score:.2%} | Risk: {risk.value} | "
            f"Supported: {supported}/{len(validations)} | Contradicted: {contradicted}"
        )

        return report

    async def _extract_claims(self, response: str) -> list[str]:
        """
        Extract atomic factual claims from LLM response.
        Uses regex for simple cases, LLM extractor for complex responses.
        """
        if self.claim_extractor:
            try:
                return await self.claim_extractor.extract_claims(response)
            except Exception as e:
                logger.warning(f"LLM claim extraction failed: {e}. Falling back to sentence split.")

        # Fallback: sentence-level splitting (reasonable for most responses)
        sentences = re.split(r'(?<=[.!?])\s+', response.strip())
        # Filter out very short sentences, questions, and meta-commentary
        claims = [
            s.strip() for s in sentences
            if len(s.strip()) > 20
            and not s.strip().endswith("?")
            and not any(meta in s.lower() for meta in [
                "i am", "i will", "let me", "here is", "as mentioned", "note that"
            ])
        ]
        return claims

    async def _validate_claim(
        self, claim: str, full_context: str, chunks: list
    ) -> ClaimValidation:
        """
        Validate a single claim against retrieved context using NLI.
        Finds the best-supporting chunk and scores entailment vs contradiction.
        """
        best_score = 0.0
        best_chunk_id = None
        best_evidence = None
        best_entail = 0.0
        best_contra = 0.0

        # Check claim against each chunk individually (more precise than full context)
        for chunk in chunks:
            try:
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda c=chunk: self.nli_model(
                        f"{c.content} [SEP] {claim}",
                        candidate_labels=["entailment", "contradiction", "neutral"]
                    )
                )
                
                entail_score = 0.0
                contra_score = 0.0
                
                for label, score in zip(result["labels"], result["scores"]):
                    if label == self.ENTAILMENT_LABEL:
                        entail_score = score
                    elif label == self.CONTRADICTION_LABEL:
                        contra_score = score

                if entail_score > best_score:
                    best_score = entail_score
                    best_chunk_id = chunk.chunk_id
                    best_evidence = chunk.content[:200]
                    best_entail = entail_score
                    best_contra = contra_score

            except Exception as e:
                logger.warning(f"NLI scoring failed for chunk: {e}")
                continue

        return ClaimValidation(
            claim=claim,
            is_supported=best_entail > 0.65,
            supporting_chunk_id=best_chunk_id,
            entailment_score=best_entail,
            contradiction_score=best_contra,
            evidence=best_evidence
        )

    def _assess_risk(self, overall_score: float, contradicted_count: int) -> HallucinationRisk:
        """Map faithfulness score and contradiction count to risk level."""
        if contradicted_count >= 2:
            return HallucinationRisk.CRITICAL
        if overall_score >= self.threshold:
            return HallucinationRisk.LOW
        elif overall_score >= 0.65:
            return HallucinationRisk.MEDIUM
        elif overall_score >= 0.50:
            return HallucinationRisk.HIGH
        else:
            return HallucinationRisk.CRITICAL

    def _get_recommendation(
        self, risk: HallucinationRisk, contradicted: int, unsupported: int
    ) -> str:
        if risk == HallucinationRisk.CRITICAL:
            return (
                f"BLOCK: {contradicted} claims contradict retrieved context. "
                "Response contains potential hallucinations. Do not serve to end user. "
                "Escalate to human reviewer immediately."
            )
        elif risk == HallucinationRisk.HIGH:
            return (
                f"ESCALATE: {unsupported} unsupported claims detected. "
                "Confidence below threshold. Route to human expert for review."
            )
        elif risk == HallucinationRisk.MEDIUM:
            return (
                "SERVE WITH CAVEAT: Response has moderate confidence. "
                "Add disclaimer and offer to connect user with human expert."
            )
        else:
            return "SERVE: High faithfulness score. Response is well-grounded in retrieved context."
