"""Task 3 comparison helpers: gold rank, deterministic case selection, report rendering."""
import importlib.util
from pathlib import Path

from _factories import make_chunk

from sia.evaluation.retrieval_compare import (CATEGORIES, MODES, CaseResult, Hit, first_gold_rank,
                                              rank_summary, render_case, render_report, select_cases)
from sia.retrieval.vector_retriever import RetrievedChunk


def r(vec, bm, hyb, rer):
    return {"vector": vec, "bm25": bm, "hybrid": hyb, "hybrid_rerank": rer}


def test_first_gold_rank():
    assert first_gold_rank(["a", "b", "c"], {"c", "b"}) == 2
    assert first_gold_rank(["a"], {"z"}) is None
    assert first_gold_rank([], {"z"}) is None


def test_select_cases_follows_the_rules():
    ranks = {
        "Q1": r(None, 2, 2, 1),   # rescue (vector >5, hybrid <=3); rerank gain 1
        "Q2": r(8, 3, 3, 3),      # rescue with a smaller improvement (8-3 = 5 vs 11-2 = 9)
        "Q3": r(2, 4, 6, 1),      # rerank gain 5
        "Q4": r(1, 1, 1, 4),      # rerank loss 3
        "Q5": r(1, 1, 1, 1),      # nothing
    }
    chosen = select_cases(ranks)
    assert chosen == {"rescue": "Q1", "rerank_gain": "Q3", "rerank_loss": "Q4"}


def test_select_cases_never_reuses_a_question_and_reports_missing():
    ranks = {"Q1": r(None, 1, 1, 3)}          # rescue AND the only rerank loss
    chosen = select_cases(ranks)
    assert chosen["rescue"] == "Q1"
    assert chosen["rerank_gain"] is None and chosen["rerank_loss"] is None


def test_select_cases_is_deterministic_on_ties():
    ranks = {"B": r(None, 1, 1, 1), "A": r(None, 1, 1, 1)}
    assert select_cases(ranks)["rescue"] == "A"          # tie -> smallest id


def test_missing_rank_counts_as_k_plus_one():
    # hybrid missed (None -> 11), re-ranking found it at 9: that is a gain of 2
    assert select_cases({"Q": r(1, 1, None, 9)})["rerank_gain"] == "Q"
    # re-ranking lost it (None) while hybrid had it at 10: a loss
    assert select_cases({"Q": r(1, 1, 10, None)})["rerank_loss"] == "Q"


def _case(gold=True):
    c = CaseResult("N61-03", "What is X?", "nist.pdf" if gold else None,
                   frozenset({"doc-p001-00"}) if gold else frozenset(), category="rerank_gain")
    for m in MODES:
        c.hits[m] = [Hit(1, "doc-p001-00", "Guide 1", "p. 1", 0.5, "some text", is_gold=gold),
                     Hit(2, "doc-p002-00", "Guide 2", "p. 2", 0.4, "other text")]
        c.gold_rank[m] = 1 if gold else None
    c.gold_rank["vector"] = None
    return c


def test_render_case_marks_gold_and_shows_ranks_and_units():
    text = render_case(_case())
    assert "✅ gold" in text
    assert "gold passage rank: vector >10 | BM25 1 | hybrid 1 | re-ranked 1" in text
    for unit in ("cosine", "BM25", "RRF", "cross-encoder"):
        assert f"score = {unit}" in text


def test_free_question_has_no_gold_line():
    c = _case(gold=False)
    assert rank_summary(c) == ""
    assert "gold" not in render_case(c).replace("Gold document", "")


def test_render_report_lists_missing_categories_without_inventing_cases():
    text = render_report([], missing=list(CATEGORIES))
    assert text.count("No case found") == 3


def test_make_case_in_the_script_uses_real_chunk_ids():
    path = Path(__file__).resolve().parents[1] / "scripts" / "compare_retrieval.py"
    spec = importlib.util.spec_from_file_location("compare_retrieval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    chunks = [make_chunk(i) for i in range(1, 4)]
    lists = {m: [RetrievedChunk(c, 1.0 - 0.1 * i, i + 1) for i, c in enumerate(chunks)] for m in MODES}
    lists["vector"] = list(reversed(lists["vector"]))
    for rank, rc in enumerate(lists["vector"], start=1):
        rc.rank = rank
    case = mod.make_case("X", "isolate hosts", lists, "guide.pdf", frozenset({chunks[0].chunk_id}), "rescue")
    assert case.gold_rank["hybrid"] == 1 and case.gold_rank["vector"] == 3
    assert [h.is_gold for h in case.hits["hybrid"]] == [True, False, False]
