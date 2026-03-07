"""
Grounded Generation — Citation-Injected LLM Responses
Architect: Kehinde (Kenny) Samson Ogunlowo
Every factual claim is tied to a retrieved chunk — enforces source grounding
"""

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

GROUNDED_SYSTEM_PROMPT = """You are a precise, citation-grounded AI assistant for regulated industries.

CRITICAL RULES:
1. ONLY use information from the provided CONTEXT DOCUMENTS below
2. After every factual claim, cite the source using [Source N] notation
3. If the context doesn't contain enough information to answer confidently, say:
   "Based on available context, I cannot fully answer this. Please consult [specific expert/resource]."
4. NEVER fabricate statistics, dates, regulatory citations, or technical specifications
5. Use hedging language ("according to the provided documentation", "as stated in Source N") 
   rather than asserting facts as universal truth
6. If sources contradict each other, explicitly note the discrepancy

RESPONSE FORMAT:
- Start with a direct answer to the question
- Support each major claim with [Source N] citations
- End with a confidence statement and any caveats

CONTEXT DOCUMENTS:
{context}
"""

@dataclass
class GenerationConfig:
    model: str = "gpt-4o"
    temperature: float = 0.1     # Near-zero for factual accuracy
    max_tokens: int = 2048
    top_p: float = 0.95
    frequency_penalty: float = 0.3  # Reduce repetition
    presence_penalty: float = 0.1


class GroundedGenerator:
    """
    Citation-injected LLM generator that constrains responses to retrieved context.
    Implements "constrained generation" — the LLM is explicitly forbidden from using
    parametric knowledge and must cite sources for every claim.
    
    Why this reduces hallucination:
    1. System prompt creates a strong behavioral constraint against fabrication
    2. Citation requirement forces the model to map claims to actual text
    3. Low temperature reduces creative (hallucinatory) deviation from context
    4. Explicit instructions to express uncertainty reduce confident hallucinations
    """

    def __init__(self, llm_client, config: Optional[GenerationConfig] = None):
        self.llm_client = llm_client
        self.config = config or GenerationConfig()

    async def generate(self, query: str, retrieved_chunks: list, conversation_history: list = None) -> str:
        context = self._format_context(retrieved_chunks)
        system_prompt = GROUNDED_SYSTEM_PROMPT.format(context=context)

        messages = []
        if conversation_history:
            messages.extend(conversation_history[-10:])  # Last 5 turns
        messages.append({"role": "user", "content": query})

        response = await self.llm_client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "system", "content": system_prompt}] + messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            top_p=self.config.top_p,
            frequency_penalty=self.config.frequency_penalty,
            presence_penalty=self.config.presence_penalty,
        )

        return response.choices[0].message.content

    def _format_context(self, chunks: list) -> str:
        if not chunks:
            return "No relevant documents found."
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[Source {i}] {chunk.source_document}"
                + (f" (Page {chunk.page_number})" if chunk.page_number else "")
                + f"\n{chunk.content}"
            )
        return "\n\n---\n\n".join(parts)
