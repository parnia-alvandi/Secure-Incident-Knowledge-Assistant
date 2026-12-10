"""Phase 6e helpers: rows of the agent arm, pairing, the pre-registered rule H1-H4, follow-up scenarios, report.
The real AgentLoop / AgentSession / RAGPipeline run against scripted LLMs. No Ollama."""
import ast
import json
from dataclasses import replace
from pathlib import Path

from _factories import make_chunk
from sia.agent.loop import AgentLoop, EvidenceRetriever
from sia.agent.memory import SessionMemory
from sia.agent.session import AgentSession
from sia.agent.tools import TOOL_SEARCH, ToolBox, ToolLimits
from sia.answering.pipeline import RAGPipeline
from sia.evaluation import agent_e2e as e2e
from sia.evaluation.agent_e2e import (E2E_CRITERIA, build_row, compare, decision_kind, evaluate_hypotheses,
                                      format_report, make_pair, outcome_class, pair_rows, review_markdown,
                                      run_followup_scenario, summarize_followups_e2e, to_jsonable)
from sia.evaluation.baseline import summarize
from sia.llm.ollama_client import LLMResult
from sia.retrieval.vector_retriever import RetrievedChunk


# ------------------------------------------------------------------ fakes (same shape as in test_agent_session)
class MapRetriever:
    def __init__(self, mapping, default):
        self.mapping, self.default = mapping, default

    def retrieve(self, query, k=None):
        return list(self.mapping.get(query, self.default))[:k]


class DecisionLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate(self, system, user, on_token=None, history=None, *, response_schema=None, timeout_s=None):
        self.calls.append({"user": user})
        r = self.replies.pop(0)
        return LLMResult(text=json.dumps(r), prompt_tokens=10, completion_tokens=5, total_s=0.1, load_s=0.0)


class AnswerLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def generate(self, system, user, on_token=None, history=None, **kw):
        return LLMResult(text=self.replies.pop(0), prompt_tokens=800, completion_tokens=20, total_s=5.0, load_s=0.0,
                         prompt_eval_s=1.0, eval_s=4.0)


FINISH = {"thought": "enough", "action": "finish"}


def search(q):
    return {"thought": "t", "action": TOOL_SEARCH, "query": q}


def gold_chunks():
    texts = {1: "Intro text about containment.", 2: "The Incident Commander approves every downgrade. Other text.",
             3: "A Severity 1 downgrade also needs the CISO. More text.", 4: "Filler four.", 5: "Filler five.",
             6: "Filler six."}
    return {c.chunk_id: c for c in (replace(make_chunk(i, text=t), filename="syn_x.docx", page=None)
                                    for i, t in texts.items())}


def hits(chunks, ids, base=0.9):
    return [RetrievedChunk(chunks[f"doc-p{i:03d}-00"], round(base - 0.02 * k, 3), k + 1) for k, i in enumerate(ids)]


QA = {"id": "Q-A", "lang": "en", "answerable": True, "doc": "syn_x.docx", "evidence_page": None, "category": None,
      "evidence_quote": "The Incident Commander approves every downgrade.", "question": "Who approves a downgrade?",
      "answer": "The Incident Commander."}
QB = {"id": "Q-B", "lang": "en", "answerable": True, "doc": "syn_x.docx", "evidence_page": None,
      "evidence_quote": "A Severity 1 downgrade also needs the CISO.",
      "question": "Does a Severity 1 downgrade need more approval?", "answer": "Yes, the CISO."}


def shared_session_factory(decision, answers, mapping=None, default=(1, 2, 3, 4, 5)):
    chunks = gold_chunks()
    retr = MapRetriever(mapping or {}, hits(chunks, default))
    box = ToolBox(retr, chunks, ToolLimits())
    dec, ans = DecisionLLM(decision), AnswerLLM(answers)

    def make():
        evidence = EvidenceRetriever()
        return AgentSession(AgentLoop(dec, box), RAGPipeline(evidence, ans, num_ctx=4096, num_predict=300),
                            evidence, SessionMemory(3))
    return make, chunks, retr, dec


def outcome_for(decision, answers, mapping=None):
    make, chunks, retr, dec = shared_session_factory(decision, answers, mapping)
    outcome = make().ask(QA["question"])
    first = [r.chunk.chunk_id for r in retr.retrieve(QA["question"])]
    return outcome, chunks, first


def raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return True
    raise AssertionError(f"expected {exc.__name__}")


# ------------------------------------------------------------------ pre-registration lock
def test_decision_rule_is_the_one_approved_before_the_run():
    assert E2E_CRITERIA == {"H1_max_good_drop": 2, "H2_max_false_answer_rise": 2, "H3_max_unsupported_rise": 2,
                            "H4_max_noise_status_changes": 2, "n_expected": 80}


# ------------------------------------------------------------------ rows of the agent arm
def test_row_of_a_finished_turn():
    outcome, chunks, first = outcome_for([FINISH], ["The Incident Commander approves downgrades [2]."])
    row = build_row(QA, outcome, chunks_by_id=chunks, first_search_ids=first, mode="hybrid_rerank", prompt_version=1)
    assert row["status"] == "answered" and row["cited_gold"] is True and row["gold_in_prompt"] is True and row["gold_rank"] == 2
    a = row["agent"]
    assert a["evidence_same"] is True and a["stop_reason"] == "finish" and a["model_action"] == "finish"
    assert a["effective_question"] == QA["question"] and a["evidence_ids"] == first and not a["model_search_ok"]
    assert decision_kind(a) == "finish" and row["kind"] == "synthetic" and row["prompt_version"] == 1
    json.dumps(row)


def test_row_when_the_model_searched_again():
    mapping = {"downgrade approval": hits(gold_chunks(), [6, 3])}
    make, chunks, retr, dec = shared_session_factory([search("downgrade approval")], ["Approved by the Commander [1]."],
                                                     mapping=mapping)
    outcome = make().ask(QA["question"])
    row = build_row(QA, outcome, chunks_by_id=chunks, first_search_ids=[r.chunk.chunk_id for r in retr.retrieve(QA["question"])],
                    mode="m", prompt_version=1)
    a = row["agent"]
    assert a["evidence_same"] is False and a["model_search_ok"] is True and a["model_query"] == "downgrade approval"
    assert decision_kind(a) == "new_query" and a["model_action"] == TOOL_SEARCH


def test_row_when_the_model_repeated_its_search_keeps_the_plain_evidence():
    outcome, chunks, first = outcome_for([search(QA["question"])], ["The Commander [2]."])
    row = build_row(QA, outcome, chunks_by_id=chunks, first_search_ids=first, mode="m", prompt_version=1)
    assert row["agent"]["stop_reason"] == "no_progress" and row["agent"]["evidence_same"] is True
    assert decision_kind(row["agent"]) == "repeat"


def test_cited_gold_is_judged_on_the_cited_chunks_not_on_all_the_evidence():
    outcome, chunks, first = outcome_for([FINISH], ["The CISO decides [3]."])                 # gold is chunk 2, cited is chunk 3
    row = build_row(QA, outcome, chunks_by_id=chunks, first_search_ids=first, mode="m", prompt_version=1)
    assert row["gold_in_prompt"] is True and row["cited_gold"] is False


def test_a_rewritten_question_is_never_counted_as_identical_evidence():
    outcome, chunks, first = outcome_for([FINISH], ["The Incident Commander approves downgrades [2]."])
    row = build_row(QA, replace(outcome, asked_as="another question"), chunks_by_id=chunks, first_search_ids=first,
                    mode="m", prompt_version=1)
    assert row["agent"]["evidence_ids"] == first and row["agent"]["evidence_same"] is False


def test_repair_retries_are_recorded_on_the_row():
    outcome, chunks, first = outcome_for([FINISH], ["[2]", "The Incident Commander approves downgrades [2]."])
    row = build_row(QA, outcome, chunks_by_id=chunks, first_search_ids=first, mode="m", prompt_version=1)
    assert row["status"] == "answered" and row["retries"] == 1                              # the first reply had markers only


def test_unsupported_numbers_are_recorded():
    outcome, chunks, first = outcome_for([FINISH], ["It takes 72 hours [2]."])
    row = build_row(QA, outcome, chunks_by_id=chunks, first_search_ids=first, mode="m", prompt_version=1)
    assert row["unsupported_numbers"] and "72" in "".join(map(str, row["unsupported_numbers"]))


def test_agent_rows_have_every_field_of_the_baseline_row():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "scripts" / "eval_baseline.py").read_text(encoding="utf-8"))
    baseline_keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
            if "gold_in_prompt" in keys:
                baseline_keys = keys
    assert "status" in baseline_keys and "cited_gold" in baseline_keys, "could not find the baseline row in the script"
    outcome, chunks, first = outcome_for([FINISH], ["The Incident Commander approves downgrades [2]."])
    row = build_row(QA, outcome, chunks_by_id=chunks, first_search_ids=first, mode="m", prompt_version=1)
    assert baseline_keys <= set(row), baseline_keys - set(row)
    assert summarize([row])["answerable"]["cited_gold"] == 1                              # baseline.summarize works on it


# ------------------------------------------------------------------ classification and pairing
def mk(i, answerable=True, status="answered", answer="Isolate the hosts.", cited_gold=True, unsupported=(), total=30.0,
       decision_s=10.0, evidence_same=True, stop="finish", search_ok=False, retries=0, pv=1, mode="hybrid_rerank",
       effective=None):
    return {"id": i, "answerable": answerable, "status": status, "answer": answer,
            "cited_gold": cited_gold if answerable else None, "unsupported_numbers": list(unsupported),
            "timings": {"total_s": total, "total_with_agent_s": total + decision_s, "retries": retries},
            "retries": retries, "prompt_version": pv, "retrieval_mode": mode, "question": f"question {i}",
            "agent": {"stop_reason": stop, "decision_s": decision_s, "evidence_same": evidence_same,
                      "model_search_ok": search_ok, "effective_question": effective or f"question {i}"}}


def test_outcome_classes():
    assert outcome_class(mk("a")) == "good"
    assert outcome_class(mk("a", cited_gold=False)) == "wrong_source"
    assert outcome_class(mk("a", answer="[1]")) == "wrong_source"                         # only citation markers: no text
    assert outcome_class(mk("a", status="insufficient_evidence", answer="")) == "refused"
    assert outcome_class(mk("a", status="unverified")) == "refused"
    assert outcome_class(mk("u", answerable=False)) == "false_answer"
    assert outcome_class(mk("u", answerable=False, answer="[2]")) == "refused"
    assert outcome_class(mk("u", answerable=False, status="insufficient_evidence", answer="")) == "refused"


def test_pair_change_direction():
    refused = dict(status="insufficient_evidence", answer="")
    assert make_pair(mk("a", **refused), mk("a"))["change"] == "improved"
    assert make_pair(mk("a"), mk("a", **refused))["change"] == "worsened"
    assert make_pair(mk("a", cited_gold=False), mk("a", **refused))["change"] == "improved"      # wrong source < refusal
    assert make_pair(mk("a"), mk("a"))["change"] == "same"
    assert make_pair(mk("u", answerable=False, **refused), mk("u", answerable=False))["change"] == "worsened"
    p = make_pair(mk("a"), mk("a", evidence_same=False))
    assert p["evidence_same"] is False and p["plain_class"] == p["agent_class"] == "good"


def test_pair_rows_joins_on_ids_present_in_both_arms():
    plain = {i: mk(i) for i in ("a", "b", "c")}
    agent = {i: mk(i) for i in ("b", "c", "d")}
    assert [p["id"] for p in pair_rows(plain, agent)] == ["b", "c"]


# ------------------------------------------------------------------ comparison and the rule
def pairs80(plain_over=None, agent_over=None):
    """40 answerable (good in both arms) + 40 unanswerable (refused in both); overrides by id."""
    plain_over, agent_over = plain_over or {}, agent_over or {}
    plain, agent = {}, {}
    for n in range(80):
        i, ans = (f"A{n:02d}", True) if n < 40 else (f"U{n - 40:02d}", False)
        base = dict(answerable=ans) if ans else dict(answerable=False, status="insufficient_evidence", answer="")
        plain[i] = mk(i, **{**base, **plain_over.get(i, {})})
        agent[i] = mk(i, **{**base, **agent_over.get(i, {})})
    return pair_rows(plain, agent)


REFUSE = dict(status="insufficient_evidence", answer="", cited_gold=False)
CHANGED = dict(evidence_same=False, search_ok=True, stop="max_steps")


def test_compare_counts():
    over = {"A00": {**REFUSE, **CHANGED}, "A01": {**CHANGED}, "U00": {**dict(status="answered", answer="It is 5 days."),
                                                                      "unsupported": ["5"], **CHANGED}}
    c = compare(pairs80(agent_over=over))
    assert (c["n_paired"], c["n_answerable"], c["n_unanswerable"]) == (80, 40, 40)
    assert c["good"] == {"plain": 40, "agent": 39} and c["false_answers"] == {"plain": 0, "agent": 1}
    assert c["unsupported_numbers"] == {"plain": 0, "agent": 1}
    assert c["transitions"]["all"] == {"improved": 0, "worsened": 2, "same": 78}
    assert c["transitions"]["evidence_changed"] == {"improved": 0, "worsened": 2, "same": 1}
    assert c["evidence"] == {"same": 77, "changed": 3} and c["noise"]["status_changes"] == 0
    assert c["decisions"]["ans:finish"] == 38 and c["decisions"]["ans:new_query"] == 2 and c["decisions"]["unans:new_query"] == 1


def test_latency_summary_and_delta():
    c = compare(pairs80())
    assert c["latency"]["plain"] == {"n": 80, "mean": 30.0, "median": 30.0, "p90": 30.0}
    assert c["latency"]["agent"]["mean"] == 40.0 and c["latency"]["mean_delta_s"] == 10.0
    assert c["latency"]["decision_phase"]["median"] == 10.0


def verdict(**kw):
    return evaluate_hypotheses(compare(pairs80(**kw)))


def test_everything_equal_keeps_the_agent_on():
    v = verdict()
    assert v["verdict"] == "KEEP_DEFAULT_ON" and all(h["passed"] for h in v["hypotheses"]) and not v["config_mismatch"]


def test_h1_good_answers_may_drop_by_two_not_three():
    def lost(k):
        return {f"A{n:02d}": {**REFUSE, **CHANGED} for n in range(k)}
    assert verdict(agent_over=lost(2))["verdict"] == "KEEP_DEFAULT_ON"
    v = verdict(agent_over=lost(3))
    assert v["verdict"] == "DEFAULT_OFF" and not v["hypotheses"][0]["passed"]


def test_h2_false_answers_may_rise_by_two_not_three():
    def wrong(k):
        return {f"U{n:02d}": {**dict(status="answered", answer="It is so."), **CHANGED} for n in range(k)}
    assert verdict(agent_over=wrong(2))["verdict"] == "KEEP_DEFAULT_ON"
    v = verdict(agent_over=wrong(3))
    assert v["verdict"] == "DEFAULT_OFF" and not v["hypotheses"][1]["passed"]


def test_h3_unsupported_numbers_may_rise_by_two_not_three():
    def numbers(k):
        return {f"A{n:02d}": {"unsupported": ["9"], **CHANGED} for n in range(k)}
    assert verdict(agent_over=numbers(2))["verdict"] == "KEEP_DEFAULT_ON"
    v = verdict(agent_over=numbers(3))
    assert v["verdict"] == "DEFAULT_OFF" and not v["hypotheses"][2]["passed"]


def test_h4_noise_floor_makes_the_comparison_inconclusive():
    def flips(k):
        return {f"A{n:02d}": REFUSE for n in range(k)}                                    # same evidence, different status
    assert verdict(agent_over=flips(2))["verdict"] == "KEEP_DEFAULT_ON"
    v = verdict(agent_over=flips(3))
    assert v["verdict"] == "INCONCLUSIVE" and not v["hypotheses"][3]["passed"]


def test_noise_overrides_a_failed_h1_and_a_config_mismatch_overrides_everything_but_incomplete():
    flips = {f"A{n:02d}": REFUSE for n in range(5)}
    assert verdict(agent_over=flips)["verdict"] == "INCONCLUSIVE"                          # H1 fails too, but noise first
    mismatched = verdict(agent_over={"A00": {"pv": 3}})
    assert mismatched["config_mismatch"] and mismatched["verdict"] == "INCONCLUSIVE"
    assert verdict(agent_over={"A00": {"mode": "vector"}})["verdict"] == "INCONCLUSIVE"


def test_fewer_than_eighty_questions_is_incomplete():
    pairs = pairs80()[:79]
    assert evaluate_hypotheses(compare(pairs))["verdict"] == "INCOMPLETE"
    assert evaluate_hypotheses(compare([]))["verdict"] == "INCOMPLETE"                     # also does not crash


def test_wrong_source_answers_and_retries_are_reported_but_are_not_conditions():
    c = compare(pairs80(plain_over={"A00": {"retries": 1}}, agent_over={"A01": {"cited_gold": False, "retries": 1}}))
    assert c["wrong_source"] == {"plain": 0, "agent": 1} and c["retries"] == {"plain": 1, "agent": 1}
    assert c["good"] == {"plain": 40, "agent": 39}


# ------------------------------------------------------------------ follow-up scenarios
PAIR = {"id": "FU-1", "first": QA, "followup": "Does that need more approval?", "gold": QB,
        "expected_standalone": "extra approval for a Severity 1 downgrade"}


def test_follow_up_scenario_has_three_rows_and_only_one_uses_memory():
    make, chunks, retr, dec = shared_session_factory(
        [FINISH, search("Severity 1 downgrade approval"), FINISH],
        ["The Commander [2].", "The CISO also approves [1].", "Not sure [1]."],
        mapping={"Severity 1 downgrade approval": None})
    retr.mapping["Severity 1 downgrade approval"] = hits(chunks, [3, 4])
    rows = run_followup_scenario(make, PAIR, chunks)
    assert [r["id"] for r in rows] == ["FU-1:first", "FU-1:memory", "FU-1:reset"]
    first, memory, reset = rows
    assert Q_in(dec.calls[1]["user"]) and "Earlier turns" in dec.calls[1]["user"]           # the memory reached the decision
    assert "Earlier turns" not in dec.calls[2]["user"]                                        # a fresh session: nothing remembered
    assert memory["asked_as"] == "Severity 1 downgrade approval" and reset["asked_as"] == PAIR["followup"]
    assert memory["cited_gold"] is True and memory["gold_in_evidence"] is True and memory["gold_count"] == 1
    assert first["question"] == QA["question"] and first["cited_gold"] is True               # judged against ITS gold
    assert memory["expected_standalone"].startswith("extra approval") and memory["first_question"] == QA["question"]
    json.dumps(rows)


def Q_in(text):
    return QA["question"] in text


def test_follow_up_summary_counts_gain_loss_and_skips_unmeasurable_pairs():
    def row(pair, cond, good, gold_count=1):
        return {"id": f"{pair}:{cond}", "pair": pair, "condition": cond, "question": "f", "asked_as": "q",
                "status": "answered" if good else "insufficient_evidence", "answer": "Yes, the CISO." if good else "",
                "gold_count": gold_count, "cited_gold": good, "expected_standalone": "x"}
    rows = [row("P1", "memory", True), row("P1", "reset", False),                            # gain
            row("P2", "memory", False), row("P2", "reset", True),                            # loss
            row("P3", "memory", True), row("P3", "reset", True),                             # both good
            row("P4", "memory", True, 0), row("P4", "reset", True, 0),                       # no gold chunk: unmeasurable
            row("P5", "first", True),                                                        # a lone turn-1 row
            row("P6", "memory", True), row("P6", "reset", False)]                            # a second gain: gain 2, loss 1
    s = summarize_followups_e2e(rows)
    assert (s["n_pairs"], s["measurable"], s["memory_good"], s["reset_good"], s["gain"], s["loss"]) == (6, 4, 3, 2, 2, 1)
    assert [i["pair"] for i in s["items"]] == ["P1", "P2", "P3", "P6"]


# ------------------------------------------------------------------ report
def test_report_and_review_contain_the_rule_the_tables_and_the_hand_review_column():
    pairs = pairs80(agent_over={"A00": {**REFUSE, **CHANGED}, "U01": {**CHANGED, "effective": "other words"}})
    cmp = compare(pairs)
    hyp = evaluate_hypotheses(cmp)
    fu = summarize_followups_e2e([])
    text = format_report(cmp, hyp, {"measurable": 3, "memory_good": 2, "reset_good": 1, "gain": 1, "loss": 0, "items": []},
                         {"python_rss_mb": 800.0})
    for expected in ("H1 good answers", "H2 false answers", "H3 unsupported numbers", "H4 noise floor", "VERDICT: KEEP_DEFAULT_ON",
                     "changed by the agent in 2", "follow-ups: good answer with memory 2/3 vs after reset 1/3", "python_rss_mb: 800.0"):
        assert expected in text, expected
    items = [{"pair": "FU-1", "followup": "and that?", "asked_as_with_memory": "topic", "expected_standalone": "x",
              "memory": {"status": "answered", "good": True, "answer": "Yes."}, "reset": {"status": "insufficient_evidence", "good": False, "answer": ""}}]
    md = review_markdown(pairs, {"items": items}, text)
    assert "Questions where the agent changed the evidence (2)" in md and "your verdict" in md
    assert "| FU-1 | and that? | topic |" in md and "Every question that got worse (1" in md and "A00" in md
    assert fu["measurable"] == 0
    json.dumps(to_jsonable({"cmp": cmp, "hyp": hyp}))


def test_review_without_changes_or_follow_ups():
    md = review_markdown(pairs80(), None, "header")
    assert "Questions where the agent changed the evidence (0)" in md and "- none" in md


def test_shipped_followup_file_has_the_eight_pairs():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "eval" / "followups_e2e.json").read_text(encoding="utf-8"))
    pairs = data["pairs"]
    assert [p["id"] for p in pairs] == [f"FU-0{i}" for i in range(1, 9)]
    for p in pairs:
        for key in ("id", "first", "followup", "gold_from", "expected_standalone"):
            assert isinstance(p[key], str) and p[key].strip()
        assert p["first"] != p["gold_from"]
    spike = json.loads((root / "eval" / "spike_followups.json").read_text(encoding="utf-8"))["pairs"]
    assert pairs[:4] == [{k: p[k] for k in ("id", "first", "followup", "gold_from", "expected_standalone")} for p in spike]
