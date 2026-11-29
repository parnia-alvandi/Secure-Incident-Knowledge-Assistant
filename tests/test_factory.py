"""build_retrieval (phase 5d): modes, settings, min_score guard. No model and no Chroma are loaded."""
from dataclasses import replace
from pathlib import Path

import pytest

import sia.retrieval.vector_retriever as vr
from sia.config import RERANK_INPUTS, RETRIEVAL_MODES, load_settings, validate_min_score
from sia.processing.models import Chunk
from sia.retrieval.bm25 import Bm25Retriever
from sia.retrieval.factory import SCORE_UNITS, build_retrieval
from sia.retrieval.hybrid import HybridRetriever
from sia.retrieval.reranker import INPUT_MODES, RerankingRetriever
from sia.retrieval.vector_retriever import IndexNotReadyError, RetrievedChunk
from sia.storage.chunk_store import (CHUNKS_FILE, MANIFEST_FILE, IndexManifest, save_manifest,
                                     write_chunks)


def mk(i, text) -> Chunk:
    return Chunk(chunk_id=f"c{i}", doc_id="d", filename="guide.pdf", title="Guide", doc_kind="public",
                 publisher=None, publication_date=None, page=1, chunk_index=i, text=text,
                 n_tokens=len(text.split()), char_start=0, char_end=len(text))


CHUNKS = [mk(0, "isolate the infected host"), mk(1, "restore from offline backups"),
          mk(2, "report phishing emails")]


def settings(**retrieval):
    base = load_settings(Path(__file__).resolve().parents[1] / "config.yaml")
    return replace(base, retrieval=replace(base.retrieval, **retrieval))


def make_index(tmp_path):
    write_chunks(tmp_path / CHUNKS_FILE, CHUNKS)
    save_manifest(tmp_path / MANIFEST_FILE,
                  IndexManifest(created_at="t", embedding_model="m", embedding_dim=3, query_instruction="",
                                chunking={}, cleaning={}, collection="c", n_documents=1, n_chunks=len(CHUNKS)))


class FakeVector:
    """Stands in for VectorRetriever.from_index (no embedding model, no Chroma)."""
    warmed = 0

    def __init__(self):
        self.chunks_by_id = {c.chunk_id: c for c in CHUNKS}
        self.top_k = 5

    @classmethod
    def from_index(cls, index_dir, settings):
        return cls()

    def retrieve(self, query, k=None):
        return [RetrievedChunk(c, 0.9 - 0.1 * i, i + 1) for i, c in enumerate(CHUNKS[:k])]

    def warmup(self):
        FakeVector.warmed += 1
        return 0.25


def with_fake_vector(fn):
    original = vr.VectorRetriever
    vr.VectorRetriever = FakeVector
    try:
        return fn()
    finally:
        vr.VectorRetriever = original


def test_shipped_config_defaults_to_hybrid_rerank():
    s = settings()
    assert s.retrieval.mode == "hybrid_rerank" and s.retrieval.min_score is None
    assert s.retrieval.hybrid_depth == 50 and s.retrieval.rrf_k == 60
    assert s.retrieval.rerank_candidates == 20 and s.retrieval.rerank_input == "text"


def test_constants_stay_in_sync_with_the_code():
    assert set(RERANK_INPUTS) == set(INPUT_MODES)
    assert set(RETRIEVAL_MODES) == set(SCORE_UNITS)


def test_bm25_mode_loads_no_model(tmp_path):
    make_index(tmp_path)
    stack = build_retrieval(settings(), tmp_path, "bm25")
    assert stack.mode == "bm25" and isinstance(stack.retriever, Bm25Retriever)
    assert set(stack.chunks_by_id) == {"c0", "c1", "c2"} and stack.score_unit == "BM25 score"
    assert [r.chunk.chunk_id for r in stack.retriever.retrieve("phishing")] == ["c2"]
    assert stack.warmup() == 0.0                                     # BM25 has nothing to load


def test_mode_comes_from_config_unless_overridden(tmp_path):
    make_index(tmp_path)
    assert build_retrieval(settings(mode="bm25"), tmp_path).mode == "bm25"
    assert build_retrieval(settings(mode="vector"), tmp_path, "bm25").mode == "bm25"


def test_vector_mode_returns_the_baseline_retriever():
    stack = with_fake_vector(lambda: build_retrieval(settings(), Path("."), "vector"))
    assert isinstance(stack.retriever, FakeVector) and stack.mode == "vector"
    assert stack.chunks_by_id is stack.retriever.chunks_by_id
    assert stack.warmup() == 0.25


def test_hybrid_mode_uses_the_configured_parameters():
    stack = with_fake_vector(lambda: build_retrieval(
        settings(mode="hybrid", hybrid_depth=30, rrf_k=40, top_k=4), Path(".")))
    h = stack.retriever
    assert isinstance(h, HybridRetriever) and (h.depth, h.k_rrf, h.top_k) == (30, 40, 4)
    assert isinstance(h.bm25, Bm25Retriever) and len(h.bm25.chunks) == 3
    assert len(stack.retriever.retrieve("isolate host")) >= 1


def test_hybrid_rerank_mode_builds_the_full_stack_without_loading_the_reranker():
    stack = with_fake_vector(lambda: build_retrieval(
        settings(mode="hybrid_rerank", rerank_candidates=12, rerank_input="title_section_text"), Path(".")))
    r = stack.retriever
    assert isinstance(r, RerankingRetriever) and isinstance(r.base, HybridRetriever)
    assert (r.candidates, r.input_mode) == (12, "title_section_text")
    assert r.reranker.model_name == settings().models.reranker and r.reranker._model is None   # lazy


def test_set_top_k_changes_the_default_number_of_results(tmp_path):
    make_index(tmp_path)
    stack = build_retrieval(settings(), tmp_path, "bm25")
    stack.set_top_k(1)
    assert len(stack.retriever.retrieve("isolate host report phishing")) == 1
    with pytest.raises(ValueError):
        stack.set_top_k(0)


def test_unknown_mode_and_missing_index(tmp_path):
    with pytest.raises(ValueError):
        build_retrieval(settings(), tmp_path, "semantic")
    with pytest.raises(IndexNotReadyError):
        build_retrieval(settings(), tmp_path, "bm25")


def test_min_score_guard_per_mode(tmp_path):
    validate_min_score("vector", 0.55)
    validate_min_score("hybrid_rerank", -3.5)               # a calibrated cross-encoder threshold
    validate_min_score("hybrid", None)
    for mode, value in (("vector", 2.0), ("bm25", 0.5), ("hybrid", 0.55),
                        ("hybrid_rerank", float("nan")), ("hybrid_rerank", float("inf"))):
        with pytest.raises(ValueError):
            validate_min_score(mode, value)
    make_index(tmp_path)
    with pytest.raises(ValueError):                         # 0.55 would block every hybrid answer
        build_retrieval(settings(min_score=0.55), tmp_path, "bm25")
    with pytest.raises(ValueError):
        with_fake_vector(lambda: build_retrieval(settings(min_score=0.55), Path("."), "hybrid"))
    stack = with_fake_vector(lambda: build_retrieval(settings(min_score=-3.0), Path("."), "hybrid_rerank"))
    assert stack.mode == "hybrid_rerank"
