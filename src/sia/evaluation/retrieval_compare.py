"""Side-by-side comparison of the four retrieval modes on a few questions (task 3 of the mentor).

No models are loaded here: scripts/compare_retrieval.py runs the real retrievers and hands the
results to these functions. Everything below is plain logic, so it is unit-tested without Chroma,
the embedding model or the cross-encoder.

Case selection is a FIXED RULE (written before looking at any output), applied to the dev half:
  rescue       vector misses the gold chunk in its top 5, hybrid has it in its top 3;
               largest improvement first          -> "what BM25 + RRF added"
  rerank_gain  re-ranking moves the gold chunk up; largest improvement first
                                                  -> "what the cross-encoder added"
  rerank_loss  re-ranking moves the gold chunk down; largest drop first
                                                  -> "where the cross-encoder hurts"
Ties are broken by question id. A rule that finds nothing is reported as "no such case", never
replaced by a hand-picked question. A gold rank of None means "not in the top K" and counts as K+1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")
MODE_LABEL = {"vector": "Vector (baseline)", "bm25": "BM25", "hybrid": "Hybrid (BM25 + vector, RRF)",
              "hybrid_rerank": "Hybrid + cross-encoder re-ranking"}
SCORE_UNIT = {"vector": "cosine", "bm25": "BM25", "hybrid": "RRF", "hybrid_rerank": "cross-encoder"}
CATEGORIES = ("rescue", "rerank_gain", "rerank_loss")
CATEGORY_TITLE = {
    "rescue": "Hybrid rescues a question the vector search gets wrong",
    "rerank_gain": "Re-ranking moves the right passage up",
    "rerank_loss": "Re-ranking makes it worse (limitation)",
}


@dataclass
class Hit:
    rank: int
    chunk_id: str
    title: str
    location: str
    score: float
    snippet: str
    is_gold: bool = False


@dataclass
class CaseResult:
    """One question run through every mode (top-K lists)."""
    qid: str
    question: str
    doc: str | None = None                       # gold document (None for free questions)
    gold: frozenset[str] = frozenset()
    hits: dict[str, list[Hit]] = field(default_factory=dict)      # mode -> top results
    gold_rank: dict[str, int | None] = field(default_factory=dict)  # mode -> rank in top K or None
    category: str | None = None


def first_gold_rank(chunk_ids: Sequence[str], gold: frozenset[str] | set[str]) -> int | None:
    """1-based rank of the first gold chunk, None if there is none."""
    for rank, cid in enumerate(chunk_ids, start=1):
        if cid in gold:
            return rank
    return None


def _v(rank: int | None, k: int) -> int:
    return k + 1 if rank is None else rank


def select_cases(ranks: dict[str, dict[str, int | None]], k: int = 10) -> dict[str, str | None]:
    """ranks: question id -> {mode: gold rank or None}. Returns category -> question id (or None).

    The same question is never used twice; categories are filled in the order of CATEGORIES.
    """
    def score(category: str, r: dict[str, int | None]) -> int | None:
        vec, hyb, rer = (_v(r.get(m), k) for m in ("vector", "hybrid", "hybrid_rerank"))
        if category == "rescue":
            return vec - hyb if vec > 5 and hyb <= 3 else None
        if category == "rerank_gain":
            return hyb - rer if rer < hyb else None
        return rer - hyb if rer > hyb else None

    chosen: dict[str, str | None] = {}
    used: set[str] = set()
    for cat in CATEGORIES:
        best: tuple[int, str] | None = None
        for qid in sorted(ranks):
            if qid in used:
                continue
            s = score(cat, ranks[qid])
            if s is not None and (best is None or s > best[0]):
                best = (s, qid)
        chosen[cat] = best[1] if best else None
        if best:
            used.add(best[1])
    return chosen


def _rank_text(rank: int | None, k: int) -> str:
    return f">{k}" if rank is None else str(rank)


def rank_summary(case: CaseResult, k: int = 10) -> str:
    """'gold passage rank: vector >10 | BM25 3 | hybrid 2 | re-ranked 1' (empty for free questions)."""
    if not case.gold:
        return ""
    names = (("vector", "vector"), ("bm25", "BM25"), ("hybrid", "hybrid"), ("hybrid_rerank", "re-ranked"))
    return "gold passage rank: " + " | ".join(
        f"{label} {_rank_text(case.gold_rank.get(m), k)}" for m, label in names)


def render_case(case: CaseResult, top: int = 5, k: int = 10) -> str:
    title = CATEGORY_TITLE.get(case.category or "", "")
    lines = [f"### {case.qid}" + (f" - {title}" if title else ""), "",
             f"**Question:** {case.question}", ""]
    if case.doc:
        lines += [f"**Gold document:** {case.doc}", ""]
    summary = rank_summary(case, k)
    if summary:
        lines += [f"**{summary}**", ""]
    for mode in MODES:
        hits = case.hits.get(mode, [])[:top]
        lines.append(f"**{MODE_LABEL[mode]}** (score = {SCORE_UNIT[mode]}):")
        if not hits:
            lines.append("- (no results)")
        for h in hits:
            mark = " ✅ gold" if h.is_gold else ""
            lines.append(f"{h.rank}. {h.title} | {h.location}{mark} - score {h.score:.3f} "
                         f"(`{h.chunk_id}`)")
            lines.append(f"   > {h.snippet}")
        lines.append("")
    return "\n".join(lines)


def render_report(cases: Sequence[CaseResult], top: int = 5, k: int = 10, missing: Sequence[str] = (),
                  header: str = "") -> str:
    out = ["# Retrieval comparison on example questions", ""]
    if header:
        out += [header, ""]
    out += ["Generated by `scripts/compare_retrieval.py`. Retrieval only: no LLM is involved. "
            "A ✅ marks the passage that contains the evidence quote of the question "
            "(\"gold\"). Scores are only comparable inside one mode.", ""]
    for cat in missing:
        out += [f"_No case found for the rule \"{CATEGORY_TITLE[cat]}\" in the questions examined._", ""]
    for case in cases:
        out += [render_case(case, top, k)]
    return "\n".join(out).rstrip() + "\n"
