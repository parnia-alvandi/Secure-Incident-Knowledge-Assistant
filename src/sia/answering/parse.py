"""Parsing of the model's raw reply: citations, the ANSWER/SOURCES format, the JSON reply of
prompt version 3, empty-answer detection."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

VERDICT_ANSWER = "answer"
VERDICT_INSUFFICIENT = "insufficient_evidence"

CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_BRACKET_TOKEN = re.compile(r"\[[^\]\n]{0,8}\]")                 # "[1]", "[11]", "[N1]", "[3, 4]"
_STRUCTURED = re.compile(r"ANSWER\s*:\s*(.*?)\s*SOURCES?\s*:\s*(.*)", re.S | re.I)
_ANSWER_ONLY = re.compile(r"ANSWER\s*:\s*(.*)", re.S | re.I)


def parse_citations(text: str, n_passages: int) -> tuple[list[int], list[int]]:
    """(valid numbers in order of first use, invalid numbers)."""
    valid: list[int] = []
    invalid: list[int] = []
    for m in CITATION.finditer(text):
        for num in re.split(r"[,;]", m.group(1)):
            n = int(num)
            bucket = valid if 1 <= n <= n_passages else invalid
            if n not in bucket:
                bucket.append(n)
    return valid, invalid


def has_answer_text(text: str) -> bool:
    """False when the reply is empty or consists only of citation markers like "[1]" or "[4] [1]"."""
    cleaned = _BRACKET_TOKEN.sub(" ", text or "")
    return len(re.findall(r"[A-Za-z0-9]", cleaned)) >= 2


def split_structured(text: str) -> tuple[str, list[int] | None]:
    """'ANSWER: ... SOURCES: 1, 3' -> (answer text, [1, 3]).

    Replies without the format are returned unchanged with sources None (inline [n] citations
    are then used). A reply with ANSWER: but no SOURCES: gives sources None as well.
    """
    m = _STRUCTURED.search(text)
    if m:
        return m.group(1).strip(), [int(x) for x in re.findall(r"\d+", m.group(2))]
    m = _ANSWER_ONLY.search(text)
    if m:
        return m.group(1).strip(), None
    return text.strip(), None


@dataclass(frozen=True)
class StructuredReply:
    """Result of parsing the JSON reply of prompt version 3. `ok` False -> see `error`."""
    ok: bool
    verdict: str | None = None
    answer: str = ""
    sources: list[int] = field(default_factory=list)
    error: str | None = None
    ignored_sources: int = 0        # entries of "sources" that are not integers


def parse_structured_json(text: str) -> StructuredReply:
    """Strictly parse {"verdict": ..., "answer": ..., "sources": [...]}.

    No repair is attempted: a reply that is cut off (num_predict) or malformed is reported as
    an error, never guessed. Extra keys are tolerated; missing keys and wrong types are not.
    """
    try:
        data = json.loads((text or "").strip())
    except json.JSONDecodeError as exc:
        return StructuredReply(False, error=f"invalid JSON ({exc.msg} at position {exc.pos})")
    if not isinstance(data, dict):
        return StructuredReply(False, error=f"expected a JSON object, got {type(data).__name__}")
    missing = [k for k in ("verdict", "answer", "sources") if k not in data]
    if missing:
        return StructuredReply(False, error=f"missing key(s): {', '.join(missing)}")
    verdict, answer, sources = data["verdict"], data["answer"], data["sources"]
    if verdict not in (VERDICT_ANSWER, VERDICT_INSUFFICIENT):
        return StructuredReply(False, error=f"unknown verdict {verdict!r}")
    if not isinstance(answer, str):
        return StructuredReply(False, error="\"answer\" is not a string")
    if not isinstance(sources, list):
        return StructuredReply(False, error="\"sources\" is not a list")
    numbers: list[int] = []
    ignored = 0
    for item in sources:
        if isinstance(item, int) and not isinstance(item, bool):
            if item not in numbers:
                numbers.append(item)
        else:
            ignored += 1
    return StructuredReply(True, verdict, answer.strip(), numbers, None, ignored)
