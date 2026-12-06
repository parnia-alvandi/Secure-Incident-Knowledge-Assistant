"""AgentSettings in config.yaml (phase 6c)."""
import tempfile
from pathlib import Path

import yaml

from sia import config as config_module
from sia.agent import memory, prompt, tools
from sia.config import AgentSettings, load_settings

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


def test_defaults_without_agent_section():
    a = _load().agent
    assert a == AgentSettings()
    assert (a.max_steps, a.max_total_s, a.decision_tokens, a.history_turns) == (1, 45.0, 120, 3)
    assert (a.search_k, a.snippet_chars, a.read_chars, a.schema_form) == (5, 220, 800, "anyof")


def test_overrides():
    a = _load("agent: {max_steps: 2, max_total_s: 30, decision_tokens: 80, history_turns: 2, "
              "search_k: 4, snippet_chars: 150, read_chars: 500, schema_form: flat}\n").agent
    assert (a.max_steps, a.max_total_s, a.decision_tokens, a.history_turns) == (2, 30, 80, 2)
    assert (a.search_k, a.snippet_chars, a.read_chars, a.schema_form) == (4, 150, 500, "flat")


def test_time_budget_can_be_switched_off():
    assert _load("agent: {max_total_s: null}\n").agent.max_total_s is None


def test_invalid_values_and_unknown_keys_are_rejected():
    bad = ["agent: {max_steps: 0}", "agent: {max_steps: 7}", "agent: {max_steps: 2.5}", "agent: {max_steps: true}",
           "agent: {decision_tokens: 10}", "agent: {decision_tokens: 600}",
           "agent: {history_turns: 0}", "agent: {history_turns: 11}",
           "agent: {search_k: 0}", "agent: {search_k: 9}",
           "agent: {snippet_chars: 10}", "agent: {read_chars: 10}",
           "agent: {max_total_s: 0}", "agent: {max_total_s: -5}", "agent: {max_total_s: abc}",
           "agent: {schema_form: nested}", "agent: {max_step: 3}", "agent: [1, 2]"]
    for extra in bad:
        try:
            _load(extra + "\n")
        except ValueError:
            continue
        raise AssertionError(f"accepted {extra}")


def test_bounds_stay_equal_to_the_agent_modules():
    # config.py cannot import the agent package, so the constants are duplicated: keep them equal
    assert config_module.AGENT_MAX_SEARCH_K == tools.ToolLimits().max_k
    assert config_module.AGENT_MAX_HISTORY_TURNS == memory.MAX_TURNS_LIMIT
    assert config_module.SCHEMA_FORMS == prompt.SCHEMA_FORMS


def test_agent_defaults_match_the_tool_defaults():
    a, t = AgentSettings(), tools.ToolLimits()
    assert (a.search_k, a.snippet_chars, a.read_chars) == (t.default_k, t.snippet_chars, t.read_chars)


def test_shipped_config_yaml_has_an_agent_section():
    root = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    assert isinstance(raw.get("agent"), dict)
    assert load_settings(root / "config.yaml").agent.max_steps >= 1
