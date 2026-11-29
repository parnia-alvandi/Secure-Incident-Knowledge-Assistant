"""Builds the retriever selected by `retrieval.mode` (phase 5d).

    vector         baseline semantic search (bi-encoder + Chroma)
    bm25           keyword search only (no embedding model is loaded)
    hybrid         vector + BM25 fused with RRF
    hybrid_rerank  hybrid top-N re-scored by a cross-encoder (best Hit@1 / MRR in phase 5c)

Every mode yields an object with `retrieve(query, k) -> list[RetrievedChunk]`, so RAGPipeline and
the scripts do not care which one they got. The scripts used to build `VectorRetriever` directly;
they now call `build_retrieval` so the choice lives in ONE place (config.yaml or --mode).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from sia.config import RETRIEVAL_MODES, Settings, validate_min_score
from sia.processing.models import Chunk
from sia.retrieval.bm25 import Bm25Retriever
from sia.retrieval.hybrid import HybridRetriever
from sia.retrieval.reranker import CrossEncoderReranker, RerankingRetriever

# What `RetrievedChunk.score` means in each mode (shown by the scripts; never compare across modes).
SCORE_UNITS = {
    "vector": "cosine similarity",
    "bm25": "BM25 score",
    "hybrid": "RRF score (rank-based)",
    "hybrid_rerank": "cross-encoder score",
}


@dataclass
class RetrievalStack:
    retriever: object                       # has retrieve(query, k) and top_k
    chunks_by_id: dict[str, Chunk]
    mode: str

    @property
    def score_unit(self) -> str:
        return SCORE_UNITS[self.mode]

    def set_top_k(self, k: int) -> None:
        """Change how many results retrieve(query) returns by default (inner stages are unaffected)."""
        if k < 1:
            raise ValueError("k must be >= 1")
        self.retriever.top_k = k

    def warmup(self) -> float:
        """Load models now (embedding model, cross-encoder); returns seconds spent."""
        warm: Callable[[], float] | None = getattr(self.retriever, "warmup", None)
        return warm() if callable(warm) else 0.0


def build_retrieval(settings: Settings, index_dir: Path, mode: str | None = None) -> RetrievalStack:
    """Raises IndexNotReadyError (no/inconsistent index) or ValueError (bad mode / min_score)."""
    cfg = settings.retrieval
    mode = mode or cfg.mode
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"unknown retrieval mode '{mode}'; choose one of {RETRIEVAL_MODES}")
    validate_min_score(mode, cfg.min_score)          # the gate's unit must make sense for this mode
    index_dir = Path(index_dir)

    if mode == "bm25":
        bm25 = Bm25Retriever.from_index(index_dir, settings)
        return RetrievalStack(bm25, {c.chunk_id: c for c in bm25.chunks}, mode)

    from sia.retrieval.vector_retriever import VectorRetriever      # heavy imports only when needed
    vector = VectorRetriever.from_index(index_dir, settings)
    chunks_by_id: dict[str, Chunk] = vector.chunks_by_id
    if mode == "vector":
        return RetrievalStack(vector, chunks_by_id, mode)

    bm25 = Bm25Retriever(list(chunks_by_id.values()), top_k=cfg.top_k)     # same chunks, same order
    hybrid = HybridRetriever(vector, bm25, cfg.top_k, cfg.hybrid_depth, cfg.rrf_k)
    if mode == "hybrid":
        return RetrievalStack(hybrid, chunks_by_id, mode)

    reranker = CrossEncoderReranker(settings.models.reranker)
    reranking = RerankingRetriever(hybrid, reranker, cfg.top_k, cfg.rerank_candidates, cfg.rerank_input)
    return RetrievalStack(reranking, chunks_by_id, mode)
