"""
Hybrid RAG Retriever — Dense + Sparse + Reranking
Architect: Kehinde (Kenny) Samson Ogunlowo
Implements Reciprocal Rank Fusion (RRF) for superior retrieval accuracy
Used in enterprise AI deployments at Ceretax and healthcare platforms
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional
import math

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    content: str
    source_document: str
    page_number: Optional[int]
    metadata: dict
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: float = 0.0
    rrf_score: float = 0.0
    embedding_model: str = "text-embedding-3-large"


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    retrieval_strategy: str
    dense_candidates: int
    sparse_candidates: int
    final_chunks: int
    latency_ms: float
    metadata: dict = field(default_factory=dict)


class HybridRetriever:
    """
    Production RAG retriever combining dense semantic search with sparse BM25,
    fused via Reciprocal Rank Fusion (RRF), then reranked with a cross-encoder.
    
    Why hybrid?
    - Dense retrieval excels at semantic similarity ("similar meaning")
    - Sparse (BM25) excels at exact keyword matching (codes, IDs, specific terms)
    - RRF fusion captures the best of both without requiring score normalization
    - Cross-encoder reranking adds a compute-intensive but highly accurate final sort
    
    This architecture reduces hallucination by ensuring the LLM receives 
    genuinely relevant context — garbage in, garbage out applies directly 
    to RAG hallucination rates.
    """

    RRF_K = 60  # Standard RRF constant; higher = less aggressive rank fusion

    def __init__(
        self,
        vector_store,          # Azure AI Search / pgvector client
        bm25_index,            # BM25 index (rank_bm25 or Elasticsearch)
        cross_encoder,         # CrossEncoder model (sentence-transformers)
        embedding_model,       # OpenAI / Azure OpenAI embedding client
        top_k_dense: int = 20,
        top_k_sparse: int = 20,
        top_k_rerank: int = 8,
        min_relevance_score: float = 0.70
    ):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.cross_encoder = cross_encoder
        self.embedding_model = embedding_model
        self.top_k_dense = top_k_dense
        self.top_k_sparse = top_k_sparse
        self.top_k_rerank = top_k_rerank
        self.min_relevance_score = min_relevance_score

    async def retrieve(
        self,
        query: str,
        filters: Optional[dict] = None,
        namespace: Optional[str] = None
    ) -> RetrievalResult:
        """
        Main retrieval pipeline: dense + sparse → RRF fusion → cross-encoder rerank
        """
        import time
        start = time.monotonic()

        logger.info(f"Hybrid retrieval for query: '{query[:80]}...'")

        # Parallel execution of dense and sparse retrieval
        dense_task = asyncio.create_task(
            self._dense_retrieve(query, filters, namespace)
        )
        sparse_task = asyncio.create_task(
            self._sparse_retrieve(query, filters, namespace)
        )

        dense_results, sparse_results = await asyncio.gather(dense_task, sparse_task)
        logger.info(f"Dense: {len(dense_results)} chunks | Sparse: {len(sparse_results)} chunks")

        # RRF Fusion
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results)
        logger.info(f"After RRF fusion: {len(fused)} unique chunks")

        # Cross-encoder reranking (compute-intensive, run on top-N only)
        top_candidates = fused[:min(self.top_k_dense, len(fused))]
        reranked = await self._cross_encoder_rerank(query, top_candidates)

        # Filter by minimum relevance
        final_chunks = [c for c in reranked if c.rerank_score >= self.min_relevance_score]
        final_chunks = final_chunks[:self.top_k_rerank]

        latency = (time.monotonic() - start) * 1000

        logger.info(
            f"Retrieval complete: {len(final_chunks)} final chunks "
            f"(min_score={self.min_relevance_score}) in {latency:.1f}ms"
        )

        return RetrievalResult(
            query=query,
            chunks=final_chunks,
            retrieval_strategy="hybrid-rrf-crossencoder",
            dense_candidates=len(dense_results),
            sparse_candidates=len(sparse_results),
            final_chunks=len(final_chunks),
            latency_ms=latency
        )

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[RetrievedChunk],
        sparse_results: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """
        Reciprocal Rank Fusion (RRF) combines ranked lists without score normalization.
        
        Formula: RRF(d) = Σ 1/(k + rank(d))
        where k=60 is the RRF constant and rank(d) is the rank in each list.
        
        Key advantage: Robust to different score scales between dense and sparse.
        """
        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, RetrievedChunk] = {}

        # Process dense results
        for rank, chunk in enumerate(dense_results, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0) + (1 / (self.RRF_K + rank))
            chunk_map[chunk.chunk_id] = chunk

        # Process sparse results
        for rank, chunk in enumerate(sparse_results, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0) + (1 / (self.RRF_K + rank))
            if chunk.chunk_id not in chunk_map:
                chunk_map[chunk.chunk_id] = chunk

        # Sort by RRF score
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        
        result = []
        for chunk_id in sorted_ids:
            chunk = chunk_map[chunk_id]
            chunk.rrf_score = rrf_scores[chunk_id]
            result.append(chunk)

        return result

    async def _dense_retrieve(
        self, query: str, filters: Optional[dict], namespace: Optional[str]
    ) -> list[RetrievedChunk]:
        """Semantic vector search via Azure AI Search or pgvector."""
        try:
            query_embedding = await self.embedding_model.embed(query)
            
            raw_results = await self.vector_store.search(
                vector=query_embedding,
                top_k=self.top_k_dense,
                filters=filters,
                namespace=namespace
            )

            chunks = []
            for r in raw_results:
                chunks.append(RetrievedChunk(
                    chunk_id=r["id"],
                    content=r["content"],
                    source_document=r["metadata"].get("source", "unknown"),
                    page_number=r["metadata"].get("page"),
                    metadata=r["metadata"],
                    dense_score=r.get("score", 0.0)
                ))
            return chunks
        except Exception as e:
            logger.error(f"Dense retrieval failed: {e}")
            return []

    async def _sparse_retrieve(
        self, query: str, filters: Optional[dict], namespace: Optional[str]
    ) -> list[RetrievedChunk]:
        """BM25 keyword search for exact-match scenarios."""
        try:
            raw_results = await self.bm25_index.search(
                query=query,
                top_k=self.top_k_sparse,
                filters=filters
            )

            chunks = []
            for r in raw_results:
                chunks.append(RetrievedChunk(
                    chunk_id=r["id"],
                    content=r["content"],
                    source_document=r["metadata"].get("source", "unknown"),
                    page_number=r["metadata"].get("page"),
                    metadata=r["metadata"],
                    sparse_score=r.get("score", 0.0)
                ))
            return chunks
        except Exception as e:
            logger.error(f"Sparse retrieval failed: {e}")
            return []

    async def _cross_encoder_rerank(
        self, query: str, candidates: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """
        Cross-encoder reranking: concatenates query+document and scores relevance directly.
        More accurate than bi-encoder (ANN) because it sees both simultaneously.
        
        Model: cross-encoder/ms-marco-MiniLM-L-12-v2 (fast + accurate)
        """
        if not candidates:
            return []

        try:
            pairs = [(query, chunk.content) for chunk in candidates]
            scores = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.cross_encoder.predict(pairs)
            )

            for chunk, score in zip(candidates, scores):
                # Sigmoid to normalize to [0,1]
                chunk.rerank_score = float(1 / (1 + math.exp(-score)))

            return sorted(candidates, key=lambda c: c.rerank_score, reverse=True)

        except Exception as e:
            logger.error(f"Cross-encoder reranking failed: {e}. Falling back to RRF scores.")
            for chunk in candidates:
                chunk.rerank_score = chunk.rrf_score
            return sorted(candidates, key=lambda c: c.rerank_score, reverse=True)
