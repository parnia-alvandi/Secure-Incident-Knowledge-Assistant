import tempfile
from pathlib import Path

from sia.config import load_settings

BASE = """
paths: {docs_dir: data/docs, vector_db_dir: vector_db, logs_dir: logs}
models: {embedding: BAAI/bge-small-en-v1.5, reranker: cross-encoder/ms-marco-MiniLM-L-6-v2}
llm: {provider: ollama, model: m, temperature: 0.0, num_ctx: 4096, num_predict: 300}
ingestion: {manifest_path: data/manifest.yaml, supported_extensions: [".pdf"], min_chars_per_page: 50}
logging: {level: INFO}
"""


def _load(extra=""):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.yaml"
        p.write_text(BASE + extra, encoding="utf-8")
        return load_settings(p)


def test_defaults_without_sections():
    s = _load()
    assert s.retrieval.top_k == 5 and s.retrieval.min_score is None and s.answering.excerpt_chars == 350


def test_overrides_and_validation():
    s = _load("retrieval: {top_k: 3, min_score: 0.55}\nanswering: {excerpt_chars: 200}\n")
    assert s.retrieval.top_k == 3 and s.retrieval.min_score == 0.55 and s.answering.excerpt_chars == 200
    for extra in ("retrieval: {top_k: 0}\n", "retrieval: {min_score: 2}\n",
                  "answering: {excerpt_chars: 10}\n", "retrieval: {topk: 3}\n"):
        try:
            _load(extra)
        except ValueError:
            continue
        raise AssertionError(f"accepted {extra}")


def test_shipped_config_yaml_loads():
    s = load_settings(Path(__file__).resolve().parents[1] / "config.yaml")
    assert s.retrieval.top_k == 5 and s.retrieval.min_score is None


def test_answering_prompt_version_and_retries():
    s = _load()
    assert s.answering.prompt_version == 1 and s.answering.max_retries == 1
    s = _load("answering: {prompt_version: 2, max_retries: 0}\n")
    assert s.answering.prompt_version == 2 and s.answering.max_retries == 0
    assert _load("answering: {prompt_version: 3}\n").answering.prompt_version == 3     # phase 5e
    for extra in ("answering: {prompt_version: 4}\n", "answering: {max_retries: 9}\n"):
        try:
            _load(extra)
        except ValueError:
            continue
        raise AssertionError(f"accepted {extra}")


def test_retrieval_mode_defaults_and_overrides():
    s = _load()
    r = s.retrieval
    assert (r.mode, r.hybrid_depth, r.rrf_k, r.rerank_candidates, r.rerank_input) == ("vector", 50, 60, 20, "text")
    s = _load("retrieval: {mode: hybrid_rerank, hybrid_depth: 30, rrf_k: 40, rerank_candidates: 10, "
              "rerank_input: title_section_text}\n")
    r = s.retrieval
    assert (r.mode, r.hybrid_depth, r.rrf_k, r.rerank_candidates, r.rerank_input) == \
        ("hybrid_rerank", 30, 40, 10, "title_section_text")


def test_retrieval_mode_validation():
    for extra in ("retrieval: {mode: semantic}\n", "retrieval: {hybrid_depth: 0}\n", "retrieval: {rrf_k: 0}\n",
                  "retrieval: {rerank_candidates: 0}\n", "retrieval: {rerank_input: title}\n"):
        try:
            _load(extra)
        except ValueError:
            continue
        raise AssertionError(f"accepted {extra}")


def test_min_score_unit_depends_on_the_mode():
    assert _load("retrieval: {mode: hybrid_rerank, min_score: -3.5}\n").retrieval.min_score == -3.5
    assert _load("retrieval: {mode: vector, min_score: 0.55}\n").retrieval.min_score == 0.55
    for extra in ("retrieval: {mode: hybrid, min_score: 0.55}\n", "retrieval: {mode: bm25, min_score: 1.0}\n",
                  "retrieval: {mode: vector, min_score: -3.5}\n"):
        try:
            _load(extra)
        except ValueError:
            continue
        raise AssertionError(f"accepted {extra}")
