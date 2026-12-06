"""Typed configuration loader.

This is the ONLY module that reads config.yaml. Other modules receive a
`Settings` object, so models/paths/thresholds can change without touching logic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass(frozen=True)
class PathsConfig:
    docs_dir: Path
    vector_db_dir: Path
    logs_dir: Path


@dataclass(frozen=True)
class ModelsConfig:
    embedding: str
    reranker: str


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    temperature: float
    num_ctx: int
    num_predict: int
    keep_alive: str = "30m"     # how long Ollama keeps the model in RAM after a request
    timeout_s: float = 300.0    # upper bound for any single wait on the server
    max_total_s: float | None = 120.0   # wall-clock budget for all LLM calls of one question (None = off)


@dataclass(frozen=True)
class IngestionConfig:
    manifest_path: Path
    supported_extensions: tuple[str, ...]
    min_chars_per_page: int


@dataclass(frozen=True)
class LoggingConfig:
    level: str


@dataclass(frozen=True)
class ChunkingSettings:
    """Chunking parameters (tokens are counted with the embedding model's tokenizer)."""
    chunk_tokens: int = 256
    overlap_tokens: int = 40
    min_tokens: int = 40


@dataclass(frozen=True)
class EmbeddingSettings:
    batch_size: int = 32
    max_seq_length: int = 512
    offline: bool = False      # True = never contact the Hugging Face Hub (model must be cached)
    # BGE v1.5 retrieval prefix for QUERIES only (passages are embedded without it)
    query_instruction: str = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class IndexSettings:
    collection_name: str = "sia_chunks"


RETRIEVAL_MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")
RERANK_INPUTS = ("text", "title_section_text")


def validate_min_score(mode: str, value: float | None) -> None:
    """The gate compares `min_score` with the best result's score, whose unit depends on the mode:
    vector = cosine (-1..1), hybrid_rerank = cross-encoder score (any real number, calibrate it),
    bm25 / hybrid = BM25 or RRF scores, which are not comparable between questions: no gate."""
    if value is None:
        return
    if mode in ("bm25", "hybrid"):
        raise ValueError(f"retrieval.min_score must be null in mode '{mode}': its scores "
                         f"(BM25 / RRF) cannot be used as an evidence threshold")
    if mode == "vector" and not -1.0 <= value <= 1.0:
        raise ValueError("retrieval.min_score must be None or between -1 and 1 in mode 'vector'")
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError("retrieval.min_score must be a finite number")


@dataclass(frozen=True)
class RetrievalSettings:
    top_k: int = 5
    # Insufficient-evidence gate: if the best result's score is below this value the LLM is not
    # called. None = gate disabled. The unit depends on `mode` (see validate_min_score).
    min_score: float | None = None
    use_query_instruction: bool = True
    # Phase 5: which retriever feeds the pipeline (default stays the baseline vector search).
    mode: str = "vector"            # vector | bm25 | hybrid | hybrid_rerank
    hybrid_depth: int = 50          # candidates taken from EACH retriever before RRF
    rrf_k: int = 60                 # RRF constant
    rerank_candidates: int = 20     # hybrid results re-scored by the cross-encoder
    rerank_input: str = "text"      # text | title_section_text


@dataclass(frozen=True)
class AnsweringSettings:
    excerpt_chars: int = 350
    prompt_version: int = 1     # 1 = inline [n] citations (safer refusals); 2 = ANSWER:/SOURCES: (rejected, see docs); 3 = JSON schema (phase 5e)
    max_retries: int = 1        # repair attempts when the model returns no answer text


SCHEMA_FORMS = ("anyof", "flat")        # shape of the agent's action schema (see agent/prompt.py)
# Bounds that must stay equal to agent.tools.ToolLimits.max_k and agent.memory.MAX_TURNS_LIMIT
# (this module cannot import the agent package; tests/test_config_agent.py checks the equality).
AGENT_MAX_SEARCH_K = 8
AGENT_MAX_HISTORY_TURNS = 10


@dataclass(frozen=True)
class AgentSettings:
    """Bounded ReAct agent (phase 6). Every limit here is a hard bound, not a hint."""
    max_steps: int = 1                  # model decisions per question (S1: ONE; the forced first search is free)
    max_total_s: float | None = 45.0    # wall-clock budget of the decision phase (None = off)
    decision_tokens: int = 120          # num_predict of the decision calls (the answer call keeps llm.num_predict)
    history_turns: int = 3              # turns of session memory
    search_k: int = 5                   # default k of the search_documents tool
    snippet_chars: int = 220            # snippet per hit shown to the model
    read_chars: int = 800               # cap per chunk shown by read_chunk
    schema_form: str = "anyof"          # anyof | flat


@dataclass(frozen=True)
class Settings:
    paths: PathsConfig
    models: ModelsConfig
    llm: LLMConfig
    ingestion: IngestionConfig
    logging: LoggingConfig
    # Phase 3 sections are optional in config.yaml: defaults apply when absent.
    chunking: ChunkingSettings = field(default_factory=ChunkingSettings)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    index: IndexSettings = field(default_factory=IndexSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    answering: AnsweringSettings = field(default_factory=AnsweringSettings)
    agent: AgentSettings = field(default_factory=AgentSettings)


def load_settings(config_path: Path | str | None = None) -> Settings:
    """Load settings from YAML. Relative paths are resolved against PROJECT_ROOT."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Config file is empty or malformed: {path}")

    try:
        p = raw["paths"]
        paths = PathsConfig(
            docs_dir=_resolve(p["docs_dir"]),
            vector_db_dir=_resolve(p["vector_db_dir"]),
            logs_dir=_resolve(p["logs_dir"]),
        )
        models = ModelsConfig(**raw["models"])
        llm = LLMConfig(
            provider=raw["llm"]["provider"],
            model=raw["llm"]["model"],
            temperature=float(raw["llm"]["temperature"]),
            num_ctx=int(raw["llm"]["num_ctx"]),
            num_predict=int(raw["llm"]["num_predict"]),
            keep_alive=str(raw["llm"].get("keep_alive", "30m")),
            timeout_s=float(raw["llm"].get("timeout_s", 300.0)),
            max_total_s=(None if raw["llm"].get("max_total_s", 120.0) is None
                         else float(raw["llm"].get("max_total_s", 120.0))),
        )
        ing = raw["ingestion"]
        ingestion = IngestionConfig(
            manifest_path=_resolve(ing["manifest_path"]),
            supported_extensions=tuple(e.lower() for e in ing["supported_extensions"]),
            min_chars_per_page=int(ing["min_chars_per_page"]),
        )
        logging_cfg = LoggingConfig(level=str(raw["logging"]["level"]).upper())
    except KeyError as exc:
        raise ValueError(f"Missing required config key: {exc}") from exc

    chunking = ChunkingSettings(**_section(raw, "chunking", ChunkingSettings))
    embedding = EmbeddingSettings(**_section(raw, "embedding", EmbeddingSettings))
    index = IndexSettings(**_section(raw, "index", IndexSettings))
    retrieval = RetrievalSettings(**_section(raw, "retrieval", RetrievalSettings))
    answering = AnsweringSettings(**_section(raw, "answering", AnsweringSettings))
    agent = AgentSettings(**_section(raw, "agent", AgentSettings))
    if retrieval.top_k < 1:
        raise ValueError("retrieval.top_k must be >= 1")
    if retrieval.mode not in RETRIEVAL_MODES:
        raise ValueError(f"retrieval.mode must be one of {RETRIEVAL_MODES}")
    if retrieval.hybrid_depth < 1 or retrieval.rrf_k < 1 or retrieval.rerank_candidates < 1:
        raise ValueError("retrieval.hybrid_depth, rrf_k and rerank_candidates must be >= 1")
    if retrieval.rerank_input not in RERANK_INPUTS:
        raise ValueError(f"retrieval.rerank_input must be one of {RERANK_INPUTS}")
    validate_min_score(retrieval.mode, retrieval.min_score)
    if answering.excerpt_chars < 50:
        raise ValueError("answering.excerpt_chars must be >= 50")
    if answering.prompt_version not in (1, 2, 3):
        raise ValueError("answering.prompt_version must be 1, 2 or 3")
    if llm.max_total_s is not None and llm.max_total_s <= 0:
        raise ValueError("llm.max_total_s must be > 0 (or null to switch the budget off)")
    if not 0 <= answering.max_retries <= 3:
        raise ValueError("answering.max_retries must be between 0 and 3")
    if not 0 <= chunking.overlap_tokens < chunking.chunk_tokens:
        raise ValueError("chunking.overlap_tokens must be >= 0 and < chunking.chunk_tokens")
    if chunking.chunk_tokens <= 0 or chunking.min_tokens < 0:
        raise ValueError("chunking.chunk_tokens must be > 0 and chunking.min_tokens >= 0")
    validate_agent(agent)

    return Settings(paths=paths, models=models, llm=llm, ingestion=ingestion,
                    logging=logging_cfg, chunking=chunking, embedding=embedding, index=index,
                    retrieval=retrieval, answering=answering, agent=agent)


def validate_agent(agent: AgentSettings) -> None:
    ints = {"max_steps": agent.max_steps, "decision_tokens": agent.decision_tokens,
            "history_turns": agent.history_turns, "search_k": agent.search_k,
            "snippet_chars": agent.snippet_chars, "read_chars": agent.read_chars}
    for name, value in ints.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"agent.{name} must be an integer")
    if not 1 <= agent.max_steps <= 6:
        raise ValueError("agent.max_steps must be between 1 and 6")
    if not 32 <= agent.decision_tokens <= 512:
        raise ValueError("agent.decision_tokens must be between 32 and 512")
    if not 1 <= agent.history_turns <= AGENT_MAX_HISTORY_TURNS:
        raise ValueError(f"agent.history_turns must be between 1 and {AGENT_MAX_HISTORY_TURNS}")
    if not 1 <= agent.search_k <= AGENT_MAX_SEARCH_K:
        raise ValueError(f"agent.search_k must be between 1 and {AGENT_MAX_SEARCH_K}")
    if agent.snippet_chars < 50 or agent.read_chars < 50:
        raise ValueError("agent.snippet_chars and agent.read_chars must be >= 50")
    if agent.max_total_s is not None:
        if isinstance(agent.max_total_s, bool) or not isinstance(agent.max_total_s, (int, float)) \
                or agent.max_total_s <= 0:
            raise ValueError("agent.max_total_s must be > 0 (or null to switch the budget off)")
    if agent.schema_form not in SCHEMA_FORMS:
        raise ValueError(f"agent.schema_form must be one of {SCHEMA_FORMS}")


def _section(raw: dict, name: str, cls: type) -> dict:
    """Optional YAML section -> kwargs. Unknown keys are an error (typo protection)."""
    values = raw.get(name) or {}
    if not isinstance(values, dict):
        raise ValueError(f"Config section '{name}' must be a mapping")
    allowed = set(cls.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown key(s) in config section '{name}': {sorted(unknown)}")
    return dict(values)


def _resolve(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else PROJECT_ROOT / p