"""llm.max_total_s in config.yaml (phase 5e)."""
import tempfile
from pathlib import Path

from sia.config import load_settings

BASE = """
paths: {docs_dir: data/docs, vector_db_dir: vector_db, logs_dir: logs}
models: {embedding: BAAI/bge-small-en-v1.5, reranker: cross-encoder/ms-marco-MiniLM-L-6-v2}
llm: {provider: ollama, model: m, temperature: 0.0, num_ctx: 4096, num_predict: 300%s}
ingestion: {manifest_path: data/manifest.yaml, supported_extensions: [".pdf"], min_chars_per_page: 50}
logging: {level: INFO}
"""


def _load(extra_llm=""):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.yaml"
        p.write_text(BASE % extra_llm, encoding="utf-8")
        return load_settings(p)


def test_default_budget_is_120_seconds_when_the_key_is_absent():
    assert _load().llm.max_total_s == 120.0


def test_explicit_value_and_null_switch_off():
    assert _load(", max_total_s: 45").llm.max_total_s == 45.0
    assert _load(", max_total_s: null").llm.max_total_s is None


def test_non_positive_budget_is_rejected():
    for bad in (", max_total_s: 0", ", max_total_s: -5"):
        try:
            _load(bad)
        except ValueError as e:
            assert "max_total_s" in str(e)
        else:
            raise AssertionError(f"accepted {bad}")


def test_project_config_yaml_has_the_budget_and_keeps_prompt_version_1():
    s = load_settings(Path(__file__).resolve().parents[1] / "config.yaml")
    assert s.llm.max_total_s == 120.0 and s.answering.prompt_version == 1
