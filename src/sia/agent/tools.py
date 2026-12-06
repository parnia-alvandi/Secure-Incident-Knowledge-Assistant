"""Read-only tools of the bounded ReAct agent (phase 6a).

The agent loop (6c) never touches documents directly. It names a tool and gives arguments;
`ToolBox.execute` validates both and builds the observation text IN CODE, so the model can
neither invent a tool result nor reach anything but the three tools below:

    search_documents(query, k)          -> short hits: id, title, location, snippet
    read_chunk(chunk_id, neighbors)     -> text of one chunk (+ its neighbours in the same document)
    get_source_info(chunk_id)           -> title, publisher, date, page, section, kind

Safety properties (each one has a test):
  * the box holds only `retriever.retrieve` and a read-only view of the chunks: no file paths,
    no shell, no network, no imports of os / subprocess / socket;
  * unknown tool names, non-dict args, unknown keys, wrong types and unknown chunk ids are
    rejected with a message the model can read; nothing is executed;
  * numbers outside their range (`k`, `neighbors`) are clamped and the observation says so;
  * everything that comes from a document is untrusted DATA: whitespace is collapsed to one
    line and placed between delimiters that the document text cannot forge;
  * the same query is not searched twice in one question.

Scores are kept in `ToolResult.hits` for the evidence adapter but are NOT shown to the model
(the cross-encoder score is an uncalibrated logit).

Expected bad input is reported through `ToolResult(ok=False)`. Unexpected failures of the
retriever (e.g. IndexNotReadyError) propagate: they are bugs, not mistakes of the model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Protocol

from sia.answering.excerpts import best_excerpt
from sia.processing.models import Chunk
from sia.retrieval.vector_retriever import RetrievedChunk, normalize_query

TOOL_SEARCH = "search_documents"
TOOL_READ = "read_chunk"
TOOL_INFO = "get_source_info"
TOOL_NAMES: tuple[str, ...] = (TOOL_SEARCH, TOOL_READ, TOOL_INFO)    # the closed enum of D1

# tool -> (required arguments, optional arguments)
TOOL_ARGS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    TOOL_SEARCH: (("query",), ("k",)),
    TOOL_READ: (("chunk_id",), ("neighbors",)),
    TOOL_INFO: (("chunk_id",), ()),
}

# The marks carry NO description on purpose: the spike (round 1) showed the model copying the old
# explanatory sentence into its search queries and doubting the documents because of the word
# "untrusted". What the marks mean is explained once, in the system prompt (agent/prompt.py).
OPEN_MARK = "<<<DOCUMENT_DATA"
CLOSE_MARK = "DOCUMENT_DATA>>>"


@dataclass(frozen=True)
class ToolLimits:
    """Size limits of the tools. Character counts are rough token budgets (about 4 chars/token);
    they are starting values, to be tuned in the 6c spike."""
    default_k: int = 5
    max_k: int = 8
    default_neighbors: int = 0
    max_neighbors: int = 1          # 3 chunks of ~256 tokens must still fit the 4096-token window
    snippet_chars: int = 220        # snippet per hit of search_documents
    read_chars: int = 800           # cap per chunk shown by read_chunk (the full chunk stays in `chunks`)

    def __post_init__(self) -> None:
        if not 1 <= self.default_k <= self.max_k:
            raise ValueError("need 1 <= default_k <= max_k")
        if not 0 <= self.default_neighbors <= self.max_neighbors:
            raise ValueError("need 0 <= default_neighbors <= max_neighbors")
        if self.snippet_chars < 50 or self.read_chars < 50:
            raise ValueError("snippet_chars and read_chars must be >= 50")


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    tool: str
    observation: str                           # the only text the model sees
    error: str | None = None
    hits: tuple[RetrievedChunk, ...] = ()      # search_documents: full hits (with score/rank)
    chunks: tuple[Chunk, ...] = ()             # read_chunk: full chunks, in document order


class _Retriever(Protocol):
    def retrieve(self, query: str, k: int | None = ...) -> list[RetrievedChunk]: ...


class ToolInputError(ValueError):
    """The model gave an invalid tool name or invalid arguments."""


# --------------------------------------------------------------------------- text helpers
_ANGLES = re.compile(r"[<>]{3,}")
_MARK_WORD = re.compile(r"DOCUMENT_DATA", re.IGNORECASE)


def _clean(text: object) -> str:
    """Document-derived text -> one safe line: no runs of '<<<' / '>>>' and no delimiter word,
    so the text cannot close or fake the DATA block; whitespace (incl. newlines) collapsed."""
    s = _ANGLES.sub(" ", str(text if text is not None else ""))
    s = _MARK_WORD.sub("DOCUMENT DATA", s)
    return " ".join(s.split())


clean_text = _clean     # public name for the other agent modules (memory.py): ONE sanitizer for untrusted text


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip() + " ..."


def _block(lines: list[str]) -> str:
    return "\n".join([OPEN_MARK, *lines, CLOSE_MARK])


def _short(value: object, n: int = 60) -> str:
    return repr(value if isinstance(value, str) else type(value).__name__)[:n]


# --------------------------------------------------------------------------- the toolbox
class ToolBox:
    def __init__(self, retriever: _Retriever, chunks_by_id: Mapping[str, Chunk],
                 limits: ToolLimits | None = None) -> None:
        self._retriever = retriever
        self._chunks: Mapping[str, Chunk] = MappingProxyType(dict(chunks_by_id))   # read-only copy
        self.limits = limits or ToolLimits()
        self._seen_queries: set[str] = set()
        # neighbours: chunks of one document ordered by chunk_index
        by_doc: dict[str, list[Chunk]] = {}
        for c in self._chunks.values():
            by_doc.setdefault(c.doc_id, []).append(c)
        self._doc_chunks = {d: sorted(cs, key=lambda c: (c.chunk_index, c.chunk_id))
                            for d, cs in by_doc.items()}
        self._position = {c.chunk_id: i for cs in self._doc_chunks.values()
                          for i, c in enumerate(cs)}

    def reset(self) -> None:
        """Start of a new question: forget the searched queries."""
        self._seen_queries.clear()

    # ------------------------------------------------------------------ public entry point
    def execute(self, name: object, args: object) -> ToolResult:
        tool = name if isinstance(name, str) else ""
        try:
            if tool not in TOOL_NAMES:
                raise ToolInputError(f"unknown tool {_short(name)}; allowed tools: {', '.join(TOOL_NAMES)}")
            self._check_args(tool, args)
            assert isinstance(args, dict)
            if tool == TOOL_SEARCH:
                return self._search(args)
            if tool == TOOL_READ:
                return self._read(args)
            return self._info(args)
        except ToolInputError as exc:
            return ToolResult(False, tool or "unknown", f"ERROR ({tool or 'unknown'}): {exc}", str(exc))

    # ------------------------------------------------------------------ validation
    @staticmethod
    def _check_args(tool: str, args: object) -> None:
        if not isinstance(args, dict):
            raise ToolInputError("arguments must be a JSON object")
        required, optional = TOOL_ARGS[tool]
        unknown = sorted(str(k) for k in args if k not in required + optional)
        if unknown:
            raise ToolInputError(f"unknown argument(s) {unknown}; {tool} takes: "
                                 f"{', '.join(required + optional)}")
        missing = [k for k in required if k not in args]
        if missing:
            raise ToolInputError(f"missing required argument(s): {', '.join(missing)}")

    @staticmethod
    def _int_arg(args: dict, key: str, default: int, lo: int, hi: int) -> tuple[int, str | None]:
        """Optional integer. Wrong type -> error; outside [lo, hi] -> clamped, with a note."""
        if key not in args or args[key] is None:
            return default, None
        v = args[key]
        if isinstance(v, bool) or not isinstance(v, int):
            raise ToolInputError(f"'{key}' must be an integer")
        if v < lo:
            return lo, f"{key} raised to {lo}"
        if v > hi:
            return hi, f"{key} reduced to {hi}"
        return v, None

    def _chunk_arg(self, args: dict) -> Chunk:
        cid = args["chunk_id"]
        if not isinstance(cid, str):
            raise ToolInputError("'chunk_id' must be a string")
        chunk = self._chunks.get(cid.strip())
        if chunk is None:
            raise ToolInputError(f"unknown chunk_id {_short(cid)}; copy an id exactly from a "
                                 f"search_documents result")
        return chunk

    # ------------------------------------------------------------------ the three tools
    def _search(self, args: dict) -> ToolResult:
        q_raw = args["query"]
        if not isinstance(q_raw, str):
            raise ToolInputError("'query' must be a string")
        try:
            query = normalize_query(q_raw)
        except ValueError:
            raise ToolInputError("'query' is empty") from None
        k, note = self._int_arg(args, "k", self.limits.default_k, 1, self.limits.max_k)
        key = query.casefold()
        if key in self._seen_queries:
            raise ToolInputError("this query was already searched; use different keywords, "
                                 "read_chunk on a result, or answer")

        hits = tuple(self._retriever.retrieve(query, k)[:k])
        self._seen_queries.add(key)
        head = f"search_documents: {len(hits)} result(s)" + (f" ({note})" if note else "")
        if not hits:
            return ToolResult(True, TOOL_SEARCH, f"{head}; no matching passages found.")
        lines: list[str] = []
        for i, h in enumerate(hits, start=1):
            c = h.chunk
            snippet = _clean(best_excerpt(c.text, query, self.limits.snippet_chars))
            lines.append(f"[{i}] id={c.chunk_id} | {_clean(c.title)} | {_clean(c.location())}")
            lines.append(f"    {snippet}")
        return ToolResult(True, TOOL_SEARCH, f"{head}\n{_block(lines)}", hits=hits)

    def _read(self, args: dict) -> ToolResult:
        chunk = self._chunk_arg(args)
        n, note = self._int_arg(args, "neighbors", self.limits.default_neighbors, 0,
                                self.limits.max_neighbors)
        siblings = self._doc_chunks[chunk.doc_id]
        pos = self._position[chunk.chunk_id]
        window = siblings[max(0, pos - n): pos + n + 1]          # document order
        lines: list[str] = []
        for c in window:
            label = "chunk" if c.chunk_id == chunk.chunk_id else ("before" if c.chunk_index < chunk.chunk_index else "after")
            lines.append(f"[{label}] id={c.chunk_id} | {_clean(c.title)} | {_clean(c.location())}")
            lines.append(f"    {_cut(_clean(c.text), self.limits.read_chars)}")
        head = f"read_chunk: {len(window)} chunk(s)" + (f" ({note})" if note else "")
        return ToolResult(True, TOOL_READ, f"{head}\n{_block(lines)}", chunks=tuple(window))

    def _info(self, args: dict) -> ToolResult:
        c = self._chunk_arg(args)
        na = lambda v: _clean(v) if v not in (None, "") else "n/a"      # noqa: E731
        lines = [f"chunk_id: {c.chunk_id}",
                 f"title: {na(c.title)}",
                 f"publisher: {na(c.publisher)}",
                 f"publication_date: {na(c.publication_date)}",
                 f"document_kind: {na(c.doc_kind)}",
                 f"page: {na(c.page)}",
                 f"section: {na(c.section)}",
                 f"position: {na(c.location())}"]
        return ToolResult(True, TOOL_INFO, f"get_source_info:\n{_block(lines)}")
