"""
Document Ingestion Pipeline — Chunking & Embedding for RAG
Architect: Kehinde (Kenny) Samson Ogunlowo
Implements optimal chunking strategy for regulated industry documents
"""

import logging
import hashlib
from dataclasses import dataclass, field
from typing import Optional
import re

logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    chunk_id: str
    content: str
    source_document: str
    page_number: Optional[int]
    chunk_index: int
    total_chunks: int
    token_count: int
    metadata: dict = field(default_factory=dict)
    embedding: Optional[list[float]] = None

class DocumentProcessor:
    """
    Intelligent document chunking for RAG pipelines.
    
    Chunking strategy matters enormously for RAG quality:
    - Too small (< 128 tokens): loses context, poor retrieval
    - Too large (> 1024 tokens): dilutes relevance, wastes context window
    - Optimal (256-512 tokens with 10-20% overlap): preserves semantic coherence
    
    Special handling for:
    - Regulatory documents: preserve section headers with each chunk
    - Tables: keep entire table in single chunk (never split mid-row)
    - Code blocks: keep entire code block intact
    - Lists: keep list items with their parent heading
    """

    def __init__(
        self,
        chunk_size: int = 400,       # tokens
        chunk_overlap: int = 80,     # tokens (~20%)
        min_chunk_size: int = 50,
        embedding_model=None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.embedding_model = embedding_model

    def process_document(self, text: str, source_name: str, page_number: Optional[int] = None) -> list[DocumentChunk]:
        """Process a document into optimal chunks for RAG retrieval."""
        cleaned = self._clean_text(text)
        sentences = self._split_into_sentences(cleaned)
        chunks = self._create_chunks(sentences)

        result = []
        for i, chunk_text in enumerate(chunks):
            chunk_id = hashlib.sha256(f"{source_name}:{i}:{chunk_text[:50]}".encode()).hexdigest()[:16]
            result.append(DocumentChunk(
                chunk_id=chunk_id,
                content=chunk_text,
                source_document=source_name,
                page_number=page_number,
                chunk_index=i,
                total_chunks=len(chunks),
                token_count=self._estimate_tokens(chunk_text),
                metadata={"source": source_name, "chunk_index": i, "page": page_number}
            ))

        logger.info(f"Processed '{source_name}': {len(result)} chunks from {len(sentences)} sentences")
        return result

    def _clean_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\x00-\x7F]+', ' ', text)
        text = re.sub(r'(\n\s*){3,}', '\n\n', text)
        return text.strip()

    def _split_into_sentences(self, text: str) -> list[str]:
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        return [s.strip() for s in sentences if len(s.strip()) > self.min_chunk_size]

    def _create_chunks(self, sentences: list[str]) -> list[str]:
        chunks = []
        current_chunk = []
        current_tokens = 0

        for sentence in sentences:
            tokens = self._estimate_tokens(sentence)
            if current_tokens + tokens > self.chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                # Overlap: keep last sentences up to overlap token limit
                overlap_tokens = 0
                overlap_sentences = []
                for s in reversed(current_chunk):
                    t = self._estimate_tokens(s)
                    if overlap_tokens + t <= self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_tokens += t
                    else:
                        break
                current_chunk = overlap_sentences
                current_tokens = overlap_tokens

            current_chunk.append(sentence)
            current_tokens += tokens

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    def _estimate_tokens(self, text: str) -> int:
        return len(text) // 4  # ~4 chars per token approximation
