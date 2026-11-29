"""Paired comparison of two end-to-end runs of scripts/eval_baseline.py (phase 5d). No LLM needed.

Both runs answer the same questions, so differences are analysed PER QUESTION: which questions got
better ("gained") and which got worse ("lost"). With only 40 + 40 questions, a handful of flips is
well within noise; `sign_test_p` gives the exact two-sided probability of seeing a split at least
this lopsided if gains and losses were equally likely (ties are ignored).

Metric definitions follow evaluation.baseline.summarize:
* unanswerable question: "refused" = status insufficient_evidence (correct behaviour);
* answerable question:   "answered with text" = status answered and the reply has real text;
* "gold in prompt" = a chunk that contains the evidence quote was among the retrieved chunks;
* "cited gold" (among answered) = the answer cites such a chunk.
"""
from __future__ import annotations

from math import comb

from sia.answering.parse import has_answer_text

STATUS_REFUSED = "insufficient_evidence"


def sign_test_p(gained: int, lost: int) -> float:
    """Exact two-sided sign test on the questions that changed (p = 0.5 under 'no difference')."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def refused(row: dict) -> bool:
    return row["status"] == STATUS_REFUSED


def answered_with_text(row: dict) -> bool:
    return row["status"] == "answered" and has_answer_text(row.get("answer", ""))


def _total_s(row: dict) -> float | None:
    return (row.get("timings") or {}).get("total_s")


def _flips(ids: list[str], base: dict, new: dict, good) -> dict:
    """good(row) -> bool. gained = bad in base, good in new; lost = the reverse."""
    gained = [i for i in ids if not good(base[i]) and good(new[i])]
    lost = [i for i in ids if good(base[i]) and not good(new[i])]
    return {"base": sum(1 for i in ids if good(base[i])), "new": sum(1 for i in ids if good(new[i])),
            "n": len(ids), "gained": gained, "lost": lost, "p": sign_test_p(len(gained), len(lost))}


def paired_summary(base: dict[str, dict], new: dict[str, dict]) -> dict:
    """Compare two runs (id -> row) on the questions present in both."""
    ids = sorted(set(base) & set(new))
    una = [i for i in ids if not base[i]["answerable"]]
    ans = [i for i in ids if base[i]["answerable"]]
    out = {
        "n_common": len(ids), "only_in_base": sorted(set(base) - set(new)),
        "only_in_new": sorted(set(new) - set(base)),
        "unanswerable_refused": _flips(una, base, new, refused),
        "answerable_answered_with_text": _flips(ans, base, new, answered_with_text),
        "answerable_gold_in_prompt": _flips(ans, base, new, lambda r: bool(r.get("gold_in_prompt"))),
    }
    for key, rows in (("base", base), ("new", new)):
        answered = [rows[i] for i in ans if answered_with_text(rows[i])]
        cited = sum(1 for r in answered if r.get("cited_gold"))
        times = [t for t in (_total_s(rows[i]) for i in ids) if t is not None]
        out[f"{key}_cited_gold"] = {"answered": len(answered), "cited": cited,
                                    "rate": cited / len(answered) if answered else float("nan")}
        out[f"{key}_mean_total_s"] = sum(times) / len(times) if times else float("nan")
    return out


def evaluate_criteria(summary: dict, max_extra_s: float = 2.0, max_refusals_lost: int = 2) -> dict:
    """Pre-registered criteria of phase 5d (informational). Returns {id: (passed, text)}."""
    una, ans = summary["unanswerable_refused"], summary["answerable_answered_with_text"]
    gold = summary["answerable_gold_in_prompt"]
    bc, nc = summary["base_cited_gold"], summary["new_cited_gold"]
    cited_ok = nc["answered"] > 0 and (bc["answered"] == 0 or nc["rate"] >= bc["rate"])
    extra = summary["new_mean_total_s"] - summary["base_mean_total_s"]
    return {
        "E1": (una["new"] >= una["base"] - max_refusals_lost,
               f"correct refusals {una['new']}/{una['n']} vs baseline {una['base']}/{una['n']} "
               f"(at most {max_refusals_lost} fewer allowed)"),
        "E2": (len(ans["gained"]) > len(ans["lost"]),
               f"answerable answered with text {ans['new']}/{ans['n']} vs {ans['base']}/{ans['n']}: "
               f"gained {len(ans['gained'])}, lost {len(ans['lost'])} (sign test p={ans['p']:.2f})"),
        "E3": (gold["new"] >= gold["base"],
               f"gold chunk in the prompt {gold['new']}/{gold['n']} vs {gold['base']}/{gold['n']}"),
        "E4": (cited_ok,
               f"answers citing the gold chunk {nc['cited']}/{nc['answered']} ({nc['rate']:.0%}) vs "
               f"{bc['cited']}/{bc['answered']} ({bc['rate']:.0%})"
               if nc["answered"] and bc["answered"] else "no answered questions to compare"),
        "E5": (extra <= max_extra_s,
               f"mean total time {summary['new_mean_total_s']:.1f} s vs {summary['base_mean_total_s']:.1f} s "
               f"({extra:+.1f} s; at most +{max_extra_s:.0f} s allowed)"),
    }


def review_markdown(base_name: str, new_name: str, base: dict, new: dict, summary: dict) -> str:
    """Sheet for the manual check of every question whose outcome changed."""
    def block(title: str, ids: list[str], note: str) -> list[str]:
        lines = [f"## {title} ({len(ids)})", note, ""]
        for i in ids:
            b, n = base[i], new[i]
            lines += [f"### {i}  [{b.get('category') or 'answerable'}]  {b['question']}",
                      f"- {base_name}: **{b['status']}**" + (f" - {b.get('answer', '')[:300]}" if b.get("answer") else ""),
                      f"- {new_name}: **{n['status']}**" + (f" - {n.get('answer', '')[:300]}" if n.get("answer") else ""),
                      f"- gold in prompt: {b.get('gold_in_prompt')} -> {n.get('gold_in_prompt')}; "
                      f"cited gold: {b.get('cited_gold')} -> {n.get('cited_gold')}",
                      "- your verdict: ", ""]
        return lines

    una, ans = summary["unanswerable_refused"], summary["answerable_answered_with_text"]
    lines = [f"# {new_name} vs {base_name}", ""]
    lines += block("Unanswerable: now ANSWERED instead of refused (check for a wrong or invented answer)",
                   una["lost"], "A refusal was the correct behaviour here.")
    lines += block("Unanswerable: now refused instead of answered", una["gained"], "Improvement.")
    lines += block("Answerable: now answered with text", ans["gained"], "Check that the answer is correct.")
    lines += block("Answerable: no longer answered with text", ans["lost"], "Why did it stop answering?")
    return "\n".join(lines) + "\n"
