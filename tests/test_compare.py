"""Paired comparison of two end-to-end runs (phase 5d)."""
import pytest

from sia.evaluation.compare import (evaluate_criteria, paired_summary, review_markdown, sign_test_p)


def row(qid, answerable, status, answer="", gold_in_prompt=None, cited_gold=None, total_s=30.0,
        category=None):
    return {"id": qid, "answerable": answerable, "status": status, "answer": answer,
            "gold_in_prompt": gold_in_prompt, "cited_gold": cited_gold, "category": category,
            "question": f"question {qid}", "timings": {"total_s": total_s}}


def una(qid, status, **kw):
    return row(qid, False, status, category="out_of_scope", **kw)


def ans(qid, status, text="a real answer [1]", **kw):
    return row(qid, True, status, answer=text if status == "answered" else "", **kw)


def test_sign_test_exact_values():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 0) == pytest.approx(2 / 32)
    assert sign_test_p(3, 3) == 1.0
    assert sign_test_p(10, 2) == pytest.approx(2 * (1 + 12 + 66) / 4096)
    assert sign_test_p(2, 10) == sign_test_p(10, 2)


def test_paired_summary_counts_gains_and_losses():
    base = {r["id"]: r for r in [
        una("U1", "insufficient_evidence"), una("U2", "insufficient_evidence"), una("U3", "answered", answer="x"),
        ans("A1", "insufficient_evidence", gold_in_prompt=False), ans("A2", "answered", gold_in_prompt=True,
                                                                         cited_gold=True),
        ans("A3", "insufficient_evidence", gold_in_prompt=True)]}
    new = {r["id"]: r for r in [
        una("U1", "insufficient_evidence"), una("U2", "answered", answer="invented"),
        una("U3", "insufficient_evidence"),
        ans("A1", "answered", gold_in_prompt=True, cited_gold=True), ans("A2", "answered", gold_in_prompt=True,
                                                                           cited_gold=False),
        ans("A3", "answered", gold_in_prompt=True, cited_gold=True)]}
    s = paired_summary(base, new)
    r = s["unanswerable_refused"]
    assert (r["base"], r["new"], r["n"], r["gained"], r["lost"]) == (2, 2, 3, ["U3"], ["U2"])
    a = s["answerable_answered_with_text"]
    assert (a["base"], a["new"], a["gained"], a["lost"]) == (1, 3, ["A1", "A3"], [])
    g = s["answerable_gold_in_prompt"]
    assert (g["base"], g["new"], g["gained"]) == (2, 3, ["A1"])
    assert s["base_cited_gold"] == {"answered": 1, "cited": 1, "rate": 1.0}
    assert s["new_cited_gold"]["answered"] == 3 and s["new_cited_gold"]["cited"] == 2


def test_an_answer_of_only_citation_markers_is_not_an_answer():
    base = {"A1": ans("A1", "insufficient_evidence")}
    new = {"A1": row("A1", True, "answered", answer="[1] [2]")}
    assert paired_summary(base, new)["answerable_answered_with_text"]["new"] == 0


def test_only_common_questions_are_compared():
    base = {"A1": ans("A1", "answered"), "A2": ans("A2", "answered")}
    new = {"A1": ans("A1", "answered"), "A9": ans("A9", "answered")}
    s = paired_summary(base, new)
    assert s["n_common"] == 1 and s["only_in_base"] == ["A2"] and s["only_in_new"] == ["A9"]


def _runs(new_refusals_lost=0, gained=3, lost=0, new_time=31.0):
    base, new = {}, {}
    for i in range(40):                                  # 40 unanswerable, all refused in base
        base[f"U{i}"] = una(f"U{i}", "insufficient_evidence")
        new[f"U{i}"] = una(f"U{i}", "answered" if i < new_refusals_lost else "insufficient_evidence",
                           answer="x" if i < new_refusals_lost else "")
    for i in range(40):                                  # 40 answerable
        b_ok = i < 21
        base[f"A{i}"] = ans(f"A{i}", "answered" if b_ok else "insufficient_evidence", gold_in_prompt=True,
                            cited_gold=True)
        n_ok = (b_ok and i >= lost) or (not b_ok and i < 21 + gained)
        new[f"A{i}"] = ans(f"A{i}", "answered" if n_ok else "insufficient_evidence", gold_in_prompt=True,
                           cited_gold=True, total_s=new_time)
    return base, new


def test_criteria_pass_on_a_clear_improvement():
    base, new = _runs(gained=4, lost=0)
    result = evaluate_criteria(paired_summary(base, new))
    assert all(ok for ok, _ in result.values()), result
    assert "gained 4, lost 0" in result["E2"][1]


def test_criteria_fail_when_refusals_drop_too_much():
    base, new = _runs(new_refusals_lost=3)
    assert evaluate_criteria(paired_summary(base, new))["E1"][0] is False
    base, new = _runs(new_refusals_lost=2)
    assert evaluate_criteria(paired_summary(base, new))["E1"][0] is True


def test_criteria_fail_without_a_net_gain_or_when_slower():
    base, new = _runs(gained=2, lost=2)
    assert evaluate_criteria(paired_summary(base, new))["E2"][0] is False
    base, new = _runs(new_time=33.5)                    # +3.5 s on the answerable half -> mean +1.75 s
    assert evaluate_criteria(paired_summary(base, new))["E5"][0] is True
    base, new = _runs(new_time=40.0)                    # +10 s on the answerable half -> mean +5 s
    assert evaluate_criteria(paired_summary(base, new))["E5"][0] is False


def test_criterion_e3_and_e4():
    base = {"A1": ans("A1", "answered", gold_in_prompt=True, cited_gold=True)}
    new = {"A1": ans("A1", "answered", gold_in_prompt=False, cited_gold=False)}
    result = evaluate_criteria(paired_summary(base, new))
    assert result["E3"][0] is False and result["E4"][0] is False
    new = {"A1": ans("A1", "insufficient_evidence", gold_in_prompt=True)}          # nothing answered in new
    assert evaluate_criteria(paired_summary(base, new))["E4"][0] is False


def test_review_sheet_lists_every_changed_question():
    base, new = _runs(new_refusals_lost=1, gained=2, lost=1)
    md = review_markdown("base", "new", base, new, paired_summary(base, new))
    assert "U0" in md and "your verdict" in md
    assert md.count("### ") == 1 + 2 + 1              # 1 newly answered unanswerable, 2 gained, 1 lost
