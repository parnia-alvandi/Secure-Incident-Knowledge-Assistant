"""Pure helpers of the agent spike (phase 6c-2): selection, rows, probes, metrics, gates, report.
No Ollama and no models: the real AgentLoop runs against a scripted LLM."""
import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path

from _factories import make_chunk, make_results
from sia.agent.loop import KIND_FORCED, KIND_MODEL, AgentLoop, AgentRun, StepRecord
from sia.agent.memory import SessionMemory
from sia.agent.tools import TOOL_READ, TOOL_SEARCH, ToolBox, ToolLimits
from sia.evaluation import agent_spike as sp
from sia.evaluation.agent_spike import (CRITERIA, S1_CRITERIA, evaluate_gates, evaluate_gates_s1,
                                        followup_exclude_ids, format_summary,
                                        load_followups, percentile, reload_probe, reload_suspected,
                                        review_markdown, row_from_run, run_followup, run_main,
                                        run_schema_probe, schema_probe_ok, seed_memory,
                                        select_spike_questions, summarize, summarize_followups)
from sia.llm.ollama_client import LLMError, LLMResult
from sia.retrieval.vector_retriever import RetrievedChunk


def raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return True
    raise AssertionError(f"expected {exc.__name__}")


# ------------------------------------------------------------------ pre-registration lock
def test_criteria_are_the_ones_approved_before_the_run():
    assert CRITERIA == {
        "G0_schema_min_valid_rate": 0.80, "G0_reload_load_s_max": 2.0,
        "G1_valid_decisions_min": 0.95, "G1_accepted_tool_calls_min": 0.85,
        "G2_answer_stops_min": 0.80, "G3_valid_ids_min": 0.90, "G3_min_id_decisions": 5,
        "G4_max_gold_lost": 1, "G5_median_s_max": 20.0, "G5_p90_s_max": 40.0,
        "G6_min_standalone_pairs": 3}


# ------------------------------------------------------------------ question selection
def dataset():
    qs = []
    for i in range(40):
        qs.append({"id": f"PUB-{i:02d}", "lang": "en", "answerable": True, "doc": f"pub_{i % 5}.pdf",
                   "evidence_quote": f"quote {i}", "question": f"public question {i}?"})
        qs.append({"id": f"SYN-{i:02d}", "lang": "en", "answerable": True, "doc": f"syn_{i % 5}.docx",
                   "evidence_quote": f"quote {i}", "question": f"synthetic question {i}?"})
    for i in range(10):
        qs.append({"id": f"NM-{i:02d}", "lang": "en", "answerable": False, "category": "near_miss",
                   "question": f"near miss {i}?"})
        qs.append({"id": f"OS-{i:02d}", "lang": "en", "answerable": False, "category": "out_of_scope",
                   "question": f"out of scope {i}?"})
    qs.append({"id": "FA-01", "lang": "fa", "answerable": True, "doc": "pub_1.pdf", "evidence_quote": "q",
               "question": "persian"})
    qs.append({"id": "NOQ-01", "lang": "en", "answerable": True, "doc": "pub_1.pdf", "evidence_quote": "",
               "question": "no quote"})
    return qs


def test_selection_counts_halves_and_categories():
    sel = select_spike_questions(dataset())
    ans = [q for q in sel if q["answerable"]]
    una = [q for q in sel if not q["answerable"]]
    assert len(sel) == 20 and len(ans) == 14 and len(una) == 6
    assert sum(1 for q in ans if q["doc"].startswith("pub_")) == 7 and sum(1 for q in ans if q["doc"].startswith("syn_")) == 7
    assert sorted(q["category"] for q in una) == ["near_miss"] * 3 + ["out_of_scope"] * 3
    assert len({q["id"] for q in sel}) == 20


def test_selection_is_english_with_evidence_only():
    ids = {q["id"] for q in select_spike_questions(dataset(), n_answerable=80, n_unanswerable=20)}
    assert "FA-01" not in ids and "NOQ-01" not in ids


def test_selection_is_deterministic_and_seed_dependent():
    a = [q["id"] for q in select_spike_questions(dataset(), seed=7)]
    assert a == [q["id"] for q in select_spike_questions(dataset(), seed=7)]
    assert a != [q["id"] for q in select_spike_questions(dataset(), seed=8)]


def test_selection_exclusions():
    first = select_spike_questions(dataset(), seed=7)
    used = {q["id"] for q in first}
    second = select_spike_questions(dataset(), exclude_ids=used, exclude_unanswerable_ids=used, seed=8)
    assert not used & {q["id"] for q in second} and len(second) == 20
    # exclude_ids concerns the answerable questions only
    una_only = select_spike_questions(dataset(), exclude_ids={q["id"] for q in dataset() if q["answerable"]})
    assert [q for q in una_only if q["answerable"]] == [] and len([q for q in una_only if not q["answerable"]]) == 6


def test_selection_with_a_small_pool_takes_what_exists():
    small = [q for q in dataset() if q["id"] in {"PUB-00", "SYN-00", "NM-00", "OS-00"}]
    assert len(select_spike_questions(small)) == 4


# ------------------------------------------------------------------ follow-up pairs
def qdict(i, answerable=True, quote="a quote"):
    return {"id": i, "lang": "en", "answerable": answerable, "doc": "syn_x.docx", "evidence_page": None,
            "evidence_quote": quote if answerable else None, "question": f"question {i}?", "answer": f"answer of {i}. More."}


def write_pairs(tmp, pairs):
    p = Path(tmp) / "f.json"
    p.write_text(json.dumps({"pairs": pairs}), encoding="utf-8")
    return p


def test_load_followups_resolves_questions():
    by_id = {i: qdict(i) for i in ("Q1", "Q2", "Q3", "Q4")}
    with tempfile.TemporaryDirectory() as d:
        pairs = load_followups(write_pairs(d, [
            {"id": "FU-1", "first": "Q1", "followup": " and that? ", "gold_from": "Q2", "expected_standalone": "x"},
            {"id": "FU-2", "first": "Q3", "followup": "why?", "gold_from": "Q4"}]), by_id)
    assert [p["id"] for p in pairs] == ["FU-1", "FU-2"]
    assert pairs[0]["first"] is by_id["Q1"] and pairs[0]["gold"] is by_id["Q2"] and pairs[0]["followup"] == "and that?"
    assert pairs[1]["expected_standalone"] == ""
    assert followup_exclude_ids(pairs) == {"Q1", "Q2", "Q3", "Q4"}


def test_load_followups_rejects_bad_files():
    by_id = {"Q1": qdict("Q1"), "Q2": qdict("Q2"), "U1": qdict("U1", answerable=False)}
    good = {"id": "FU-1", "first": "Q1", "followup": "and?", "gold_from": "Q2"}
    bad_cases = [[], [{**good, "first": "NOPE"}], [{**good, "gold_from": "U1"}], [{**good, "followup": " "}],
                 [{k: v for k, v in good.items() if k != "id"}], [good, good]]
    with tempfile.TemporaryDirectory() as d:
        for pairs in bad_cases:
            raises(ValueError, load_followups, write_pairs(d, pairs), by_id)
        p = Path(d) / "g.json"
        p.write_text("[1, 2]", encoding="utf-8")
        raises(ValueError, load_followups, p, by_id)


def test_shipped_followup_file_is_well_formed():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "eval" / "spike_followups.json").read_text(encoding="utf-8"))
    pairs = data["pairs"]
    assert len(pairs) == 4 and len({p["id"] for p in pairs}) == 4
    for p in pairs:
        for key in ("id", "first", "followup", "gold_from", "expected_standalone"):
            assert isinstance(p[key], str) and p[key].strip()
        assert p["first"] != p["gold_from"]


# ------------------------------------------------------------------ fixtures for end-to-end helpers
def chunks_for_gold():
    texts = {1: "Intro text about containment.", 2: "The Incident Commander approves every downgrade. Other text.",
             3: "A Severity 1 downgrade also needs the CISO. More text.", 4: "Filler four.", 5: "Filler five.",
             6: "Filler six."}
    return {c.chunk_id: c for c in (replace(make_chunk(i, text=t), filename="syn_x.docx", page=None)
                                    for i, t in texts.items())}


class MapRetriever:
    def __init__(self, mapping, default):
        self.mapping, self.default, self.queries = mapping, default, []

    def retrieve(self, query, k=None):
        self.queries.append(query)
        return list(self.mapping.get(query, self.default))[:k]


class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate(self, system, user, on_token=None, history=None, *, response_schema=None, timeout_s=None):
        self.calls.append({"system": system, "user": user})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return LLMResult(text=r if isinstance(r, str) else json.dumps(r), prompt_tokens=10, completion_tokens=5,
                         total_s=0.1, load_s=0.0)


def hits(chunks, ids):
    return [RetrievedChunk(chunks[i], 0.9 - 0.01 * k, k + 1) for k, i in enumerate(ids)]


def act(action, **args):
    """One decision in the compact S1 shape."""
    reply = {"thought": "t", "action": action}
    if action == TOOL_SEARCH:
        reply["query"] = args.get("query", "")
    return reply


QA = {"id": "Q-A", "lang": "en", "answerable": True, "doc": "syn_x.docx", "evidence_page": None, "category": None,
      "evidence_quote": "The Incident Commander approves every downgrade.",
      "question": "Who approves a downgrade?", "answer": "The Incident Commander. Nobody else."}
QB = {"id": "Q-B", "lang": "en", "answerable": True, "doc": "syn_x.docx", "evidence_page": None,
      "evidence_quote": "A Severity 1 downgrade also needs the CISO.",
      "question": "Does a Severity 1 downgrade need more approval?", "answer": "Yes, the CISO."}
UNA = {"id": "Q-U", "lang": "en", "answerable": False, "category": "near_miss", "doc": None,
       "question": "What is the CEO salary?"}


def make_loop(replies, mapping, default_ids):
    chunks = chunks_for_gold()
    retr = MapRetriever(mapping, hits(chunks, default_ids))
    box = ToolBox(retr, chunks, ToolLimits())
    llm = ScriptedLLM(replies)
    return AgentLoop(llm, box, max_steps=3), llm, retr, chunks


def test_seed_memory_uses_the_reference_answer_and_gold_chunks():
    chunks = chunks_for_gold()
    memory = SessionMemory()
    seed_memory(memory, {"first": QA}, chunks)
    t = memory.turns[0]
    assert (t.question, t.status) == ("Who approves a downgrade?", "answered")
    assert t.cited_chunk_ids == ("doc-p002-00",) and t.gist == "The Incident Commander."
    assert "Who approves a downgrade?" in memory.render()


def test_run_main_end_to_end():
    loop, llm, retr, chunks = make_loop([act("finish")], {}, ["doc-p002-00", "doc-p001-00"])
    row = run_main(loop, retr, chunks, QA)
    assert row["id"] == "Q-A" and row["run"] == "main" and row["answerable"] is True and row["kind"] == "synthetic"
    assert row["stop_reason"] == "finish" and row["decisions"]["valid"] == 1 and row["actions"] == ["finish"]
    assert row["gold_ids"] == ["doc-p002-00"] and row["gold_in_first"] is True and row["gold_in_evidence"] is True
    assert row["first_search_ids"] == row["evidence_ids"] == ["doc-p002-00", "doc-p001-00"]
    json.dumps(row)                                                              # JSONL-serializable


def test_run_main_unanswerable_has_no_gold_flags():
    loop, _, retr, chunks = make_loop([act("finish")], {}, ["doc-p001-00"])
    row = run_main(loop, retr, chunks, UNA)
    assert row["answerable"] is False and row["gold_ids"] == [] and row["gold_in_first"] is None
    assert row["gold_in_evidence"] is None and row["category"] == "near_miss"


def test_run_followup_uses_memory_and_reports_the_models_query():
    pair = {"id": "FU-1", "first": QA, "followup": "Does that need more approval?", "gold": QB,
            "expected_standalone": "extra approval for a Severity 1 downgrade"}
    reply = act(TOOL_SEARCH, query="additional approval Severity 1 downgrade")
    loop, llm, retr, chunks = make_loop([reply, act("finish")],
                                        {"additional approval Severity 1 downgrade": hits(chunks_for_gold(), ["doc-p003-00"])},
                                        ["doc-p004-00"])
    row = run_followup(loop, retr, chunks, pair)
    assert "Who approves a downgrade?" in llm.calls[0]["user"]                  # memory reached the model
    assert row["run"] == "followup" and row["effective_question"] == "additional approval Severity 1 downgrade"
    assert row["gold_in_evidence"] is True and row["gold_in_first"] is False       # plain retrieval of the bare follow-up misses
    assert row["gold_count"] == 1 and row["first_id"] == "Q-A" and row["gold_from"] == "Q-B"
    assert row["expected_standalone"].startswith("extra approval")


# ------------------------------------------------------------------ row_from_run
def step(i, kind, action, ok=True, llm=None, args=None, error=None, **kw):
    return StepRecord(i, kind, kw.pop("thought", ""), action, args or {}, "obs " * 600, ok, error, 0.5, llm, **kw)


def info(load=0.0, truncated=False):
    return {"total_s": 1.0, "load_s": load, "prompt_tokens": 10, "completion_tokens": 5, "truncated": truncated}


def test_row_from_run_counts_decisions_ids_and_truncates_observations():
    chunks = chunks_for_gold()
    steps = [step(1, KIND_FORCED, TOOL_SEARCH),
             step(2, KIND_MODEL, TOOL_SEARCH, llm=info(0.5), args={"query": "q"}),
             step(3, KIND_MODEL, TOOL_READ, llm=info(), args={"chunk_id": "doc-p002-00"}),
             step(4, KIND_MODEL, TOOL_READ, ok=False, llm=info(), args={"chunk_id": "made-up"}, error="unknown"),
             step(5, KIND_MODEL, "", ok=False, llm=info(truncated=True), raw="{bad"),
             step(6, KIND_MODEL, "", ok=False, llm=None, error="server down"),
             step(7, KIND_MODEL, "finish", llm=info())]
    run = AgentRun("q", "q", steps, "finish", make_results(2), 6, 5, 3.2, ["w"])
    row = row_from_run("X", "q", run, chunks_by_id=chunks, baseline_ids=["a"], gold_ids=set(), meta={"run": "main"})
    assert row["decisions"] == {"total": 5, "valid": 4, "tool": 3, "accepted": 2, "llm_errors": 1, "timeouts": 0,
                                "truncated": 1}
    assert row["actions"] == [TOOL_SEARCH, TOOL_READ, TOOL_READ, "finish"]
    assert row["id_checks"] == [{"action": TOOL_READ, "chunk_id": "doc-p002-00", "exists": True},
                                {"action": TOOL_READ, "chunk_id": "made-up", "exists": False}]
    assert row["load_s_max"] == 0.5 and row["gold_in_first"] is None and row["run"] == "main"
    assert all(len(s["observation"]) <= sp.OBSERVATION_LIMIT for s in row["steps"])
    assert row["warnings"] == ["w"] and row["evidence_ids"] == [r.chunk.chunk_id for r in make_results(2)]
    json.dumps(row)


def test_row_from_run_non_string_chunk_id_does_not_crash():
    steps = [step(1, KIND_MODEL, TOOL_READ, ok=False, llm=info(), args={"chunk_id": 5})]
    run = AgentRun("q", "q", steps, "invalid_decisions", [], 1, 1, 1.0)
    row = row_from_run("X", "q", run, chunks_by_id={}, baseline_ids=[], gold_ids=set())
    assert row["id_checks"] == [{"action": TOOL_READ, "chunk_id": "5", "exists": False}]


# ------------------------------------------------------------------ probes
def test_schema_probe_thresholds():
    assert schema_probe_ok(8, 10, 0) and schema_probe_ok(10, 10, 0)
    assert not schema_probe_ok(7, 10, 0)                                           # below 80 %
    assert not schema_probe_ok(10, 10, 1)                                          # any server error fails the probe
    assert not schema_probe_ok(0, 0, 0)


def test_run_schema_probe_counts_valid_invalid_and_errors():
    loop, llm, _, _ = make_loop(["not json", act("finish"), LLMError("grammar rejected")], {}, ["doc-p001-00"])
    res = run_schema_probe(loop, [{"question": "one?"}, {"question": "two?"}])
    # q1: bad reply + answer (2 decisions, 1 valid); q2: LLM error (0 decisions)
    assert (res["decisions"], res["valid"], res["llm_errors"]) == (2, 1, 1)
    assert res["errors"] and "grammar rejected" in res["errors"][0] and res["ok"] is False


def test_run_schema_probe_ok_case():
    loop, _, _, _ = make_loop([act("finish"), act("finish")], {}, ["doc-p001-00"])
    assert run_schema_probe(loop, [{"question": "one?"}, {"question": "two?"}])["ok"] is True


class LoadLLM:
    def __init__(self, loads):
        self.loads = list(loads)

    def generate(self, system, user, *a, **kw):
        return LLMResult(text="OK", load_s=self.loads.pop(0))


def test_reload_probe_and_its_threshold():
    ok = reload_probe(LoadLLM([5.0, 0.1]), LoadLLM([0.3]))
    assert ok == {"cold_load_s": 5.0, "answer_warm_load_s": 0.1, "decision_load_s": 0.3, "suspected": False}
    assert reload_probe(LoadLLM([5.0, 0.1]), LoadLLM([4.2]))["suspected"] is True
    assert not reload_suspected(2.0) and reload_suspected(2.01)


def test_timeouts_cut_by_the_budget_are_counted_apart_from_llm_errors():
    steps = [step(1, KIND_FORCED, TOOL_SEARCH),
             step(2, KIND_MODEL, TOOL_SEARCH, llm=info(), args={"query": "q"}),
             step(3, KIND_MODEL, "", ok=False, llm=None, error="budget", note="timeout"),
             step(4, KIND_MODEL, "", ok=False, llm=None, error="server down", note="error")]
    run = AgentRun("q", "q", steps, "time_budget", [], 3, 1, 60.0)
    row = row_from_run("X", "q", run, chunks_by_id={}, baseline_ids=[], gold_ids=set())
    assert row["decisions"]["timeouts"] == 1 and row["decisions"]["llm_errors"] == 1
    assert row["decisions"]["total"] == 1 and row["decisions"]["valid"] == 1


def test_run_schema_probe_does_not_blame_the_schema_for_budget_timeouts():
    # round 1 of the spike: 6/6 valid anyOf replies, but 2 budget timeouts made the probe fail -> flat was used by mistake
    cut = LLMError("cut by the remaining budget", kind="timeout", limit_s=60.0)
    loop, _, _, _ = make_loop([act("finish"), cut], {}, ["doc-p001-00"])
    res = run_schema_probe(loop, [{"question": "one?"}, {"question": "two?"}])
    assert (res["decisions"], res["valid"], res["llm_errors"], res["timeouts"]) == (1, 1, 0, 1) and res["ok"] is True


def test_summarize_counts_timeouts_and_reads_rows_of_round_1():
    old = mkrow(0, stop="answer")                                  # round 1 wrote "answer" and had no "timeouts" key
    old["decisions"].pop("timeouts", None)
    new = mkrow(1, stop="finish")
    new["decisions"]["timeouts"] = 2
    s = summarize([old, new])
    assert s["finish_stops"] == 2 and s["decisions"]["timeouts"] == 2


# ------------------------------------------------------------------ metrics
def test_percentile_nearest_rank():
    assert percentile([], 90) is None and percentile([5], 90) == 5
    assert percentile(list(range(1, 11)), 90) == 9 and percentile([4, 1, 3, 2], 50) == 2
    assert percentile([1, 2, 3], 100) == 3 and percentile([1, 2, 3], 0) == 1


def mkrow(i, *, answerable=True, stop="finish", total=2, valid=2, tool=1, accepted=1, id_checks=(), first=True,
          evid=True, secs=10.0, actions=("search_documents", "finish"), load=0.0, **extra):
    row = {"id": f"R{i}", "run": "main", "answerable": answerable, "stop_reason": stop, "decision_s": secs,
           "decisions": {"total": total, "valid": valid, "tool": tool, "accepted": accepted, "llm_errors": 0, "truncated": 0},
           "id_checks": list(id_checks), "actions": list(actions), "load_s_max": load,
           "gold_in_first": first if answerable else None, "gold_in_evidence": evid if answerable else None,
           "question": f"q{i}", "effective_question": f"q{i}", "model_steps": 2, "warnings": [], "steps": []}
    row.update(extra)
    return row


def good_rows(n=20):
    return [mkrow(i, answerable=i < 14) for i in range(n)]


def gate(result, prefix):
    return next(g for g in result["gates"] if g["name"].startswith(prefix))


def test_summarize_aggregates():
    rows = [mkrow(0, secs=4.0), mkrow(1, stop="max_steps", secs=8.0, total=3, valid=2, tool=2, accepted=1,
                                      id_checks=[{"action": "read_chunk", "chunk_id": "a", "exists": True},
                                                 {"action": "get_source_info", "chunk_id": "b", "exists": False}]),
            mkrow(2, answerable=False, secs=12.0, actions=("finish",), tool=0, accepted=0, total=1, valid=1),
            mkrow(3, first=True, evid=False), mkrow(4, first=False, evid=True), mkrow(5, first=False, evid=False)]
    s = summarize(rows)
    assert (s["n"], s["n_answerable"], s["n_unanswerable"]) == (6, 5, 1)
    d = s["decisions"]
    assert (d["total"], d["valid"], d["tool"], d["accepted"]) == (12, 11, 6, 5)
    assert d["valid_rate"] == 11 / 12 and d["accepted_rate"] == 5 / 6
    assert s["stops"] == {"finish": 5, "max_steps": 1} and s["finish_stops"] == 5
    assert s["ids"] == {"n": 2, "valid": 1, "rate": 0.5}
    assert s["gold"] == {"n_with_gold": 5, "kept": 2, "lost": 1, "rescued": 1, "missed_by_both": 1}
    assert s["latency"]["median_s"] == 10.0 and s["latency"]["max_s"] == 12.0
    assert s["questions_with_model_tool"] == 5 and s["actions"]["finish"] == 6


def test_summarize_empty_does_not_crash():
    s = summarize([])
    assert s["n"] == 0 and s["decisions"]["valid_rate"] is None and s["latency"]["median_s"] is None


# ------------------------------------------------------------------ gates
def test_all_good_is_go():
    r = evaluate_gates(summarize(good_rows()))
    assert r["verdict"] == "GO" and [g["role"] for g in r["gates"]].count("gate") == 4
    assert gate(r, "G3")["passed"] is None                                          # no id decisions: not measurable, not blocking


def test_g1_boundaries():
    rows = [mkrow(i, total=2, valid=2, tool=1, accepted=1) for i in range(20)]       # 40/40
    rows[0]["decisions"]["valid"] = 0                                                 # 38/40 = 95 %
    assert gate(evaluate_gates(summarize(rows)), "G1")["passed"] is True
    rows[1]["decisions"]["valid"] = 1                                                 # 37/40 = 92.5 %
    r = evaluate_gates(summarize(rows))
    assert gate(r, "G1")["passed"] is False and r["verdict"] == "NO-GO"
    acc = [mkrow(i, tool=1, accepted=1) for i in range(20)]
    for row in acc[:3]:
        row["decisions"]["accepted"] = 0                                              # 17/20 = 85 %
    assert gate(evaluate_gates(summarize(acc)), "G1")["passed"] is True
    acc[3]["decisions"]["accepted"] = 0                                               # 16/20 = 80 %
    assert gate(evaluate_gates(summarize(acc)), "G1")["passed"] is False


def test_g1_without_tool_calls_is_not_a_failure_but_without_decisions_it_is():
    rows = [mkrow(i, tool=0, accepted=0, actions=("finish",)) for i in range(20)]
    assert gate(evaluate_gates(summarize(rows)), "G1")["passed"] is True
    assert gate(evaluate_gates(summarize([mkrow(0, total=0, valid=0, tool=0, accepted=0)])), "G1")["passed"] is False


def test_g2_needs_sixteen_of_twenty():
    rows = good_rows()
    for row in rows[:4]:
        row["stop_reason"] = "max_steps"
    assert gate(evaluate_gates(summarize(rows)), "G2")["passed"] is True              # 16/20
    rows[4]["stop_reason"] = "time_budget"
    r = evaluate_gates(summarize(rows))
    assert gate(r, "G2")["passed"] is False and r["verdict"] == "NO-GO"
    assert math.ceil(CRITERIA["G2_answer_stops_min"] * 20) == 16


def test_g3_measurable_only_with_five_id_decisions():
    ok = lambda e: {"action": "read_chunk", "chunk_id": "x", "exists": e}             # noqa: E731
    four = good_rows()
    four[0]["id_checks"] = [ok(False)] * 4
    assert gate(evaluate_gates(summarize(four)), "G3")["passed"] is None
    nine_of_ten = good_rows()
    nine_of_ten[0]["id_checks"] = [ok(True)] * 9 + [ok(False)]
    assert gate(evaluate_gates(summarize(nine_of_ten)), "G3")["passed"] is True       # 90 %
    eight_of_ten = good_rows()
    eight_of_ten[0]["id_checks"] = [ok(True)] * 8 + [ok(False)] * 2
    r = evaluate_gates(summarize(eight_of_ten))
    assert gate(r, "G3")["passed"] is False and r["verdict"] == "NO-GO"


def test_g4_allows_one_lost_gold_not_two():
    rows = good_rows()
    rows[0]["gold_in_evidence"] = False
    assert gate(evaluate_gates(summarize(rows)), "G4")["passed"] is True
    rows[1]["gold_in_evidence"] = False
    r = evaluate_gates(summarize(rows))
    assert gate(r, "G4")["passed"] is False and r["verdict"] == "NO-GO"


def test_g4_without_gold_information_is_incomplete():
    rows = [mkrow(i, answerable=False) for i in range(20)]
    assert evaluate_gates(summarize(rows))["verdict"] == "INCOMPLETE"


def test_g5_and_g7_are_informational_only():
    slow = good_rows()
    for row in slow:
        row["decision_s"] = 90.0
    r = evaluate_gates(summarize(slow))
    assert gate(r, "G5")["passed"] is False and gate(r, "G5")["role"] == "info" and r["verdict"] == "GO"
    assert gate(r, "G7")["role"] == "info" and gate(r, "G7")["passed"] is None
    edge = good_rows()
    for i, row in enumerate(edge):
        row["decision_s"] = 20.0 if i < 18 else 40.0                                  # median 20, p90 20 -> met
    assert gate(evaluate_gates(summarize(edge)), "G5")["passed"] is True


def test_g5_needs_both_median_and_p90():
    tail = good_rows()
    for i, row in enumerate(tail):
        row["decision_s"] = 10.0 if i < 15 else 50.0                                  # median 10 s but p90 50 s
    assert gate(evaluate_gates(summarize(tail)), "G5")["passed"] is False


# ------------------------------------------------------------------ S1 criteria (pre-registered before the first S1 run)
def test_s1_criteria_are_the_ones_approved_before_the_run():
    assert S1_CRITERIA == {"S1_valid_decisions_min": 0.95, "S1_time_budget_stops_max": 0.10, "S1_max_gold_lost": 1,
                           "S1_median_s_max": 20.0, "S1_p90_s_max": 40.0, "S1_max_steps": 1, "S1_max_total_s": 45.0}


def s1_rows(n=20, **over):
    return [mkrow(i, answerable=i < 14, total=1, valid=1, tool=1, accepted=1, actions=("search_documents",),
                  stop="max_steps", secs=15.0, **over) for i in range(n)]


def gate1(result, prefix):
    return next(g for g in result["gates"] if g["name"].startswith(prefix))


def test_s1_all_good_is_go():
    r = evaluate_gates_s1(summarize(s1_rows()))
    assert r["verdict"] == "GO" and [g["role"] for g in r["gates"]].count("gate") == 4
    assert "S1" in r["title"] and "S1-G1" in r["note"]


def test_s1_g1_valid_decisions_boundary():
    rows = s1_rows()
    rows[0]["decisions"].update(total=20, valid=19)                                    # 18 rows of 1/1, plus 19/20 twice
    rows[1]["decisions"].update(total=20, valid=19)
    assert gate1(evaluate_gates_s1(summarize(rows)), "S1-G1")["passed"] is True        # 56/58 = 96.6 % >= 95 %
    rows[2]["decisions"].update(total=20, valid=0)
    r = evaluate_gates_s1(summarize(rows))
    assert gate1(r, "S1-G1")["passed"] is False and r["verdict"] == "NO-GO"
    assert gate1(evaluate_gates_s1(summarize([mkrow(0, total=0, valid=0, tool=0, accepted=0)])), "S1-G1")["passed"] is False


def test_s1_g2_time_budget_stops_at_most_ten_percent():
    rows = s1_rows()
    for row in rows[:2]:
        row["stop_reason"] = "time_budget"
    assert gate1(evaluate_gates_s1(summarize(rows)), "S1-G2")["passed"] is True        # 2/20 = 10 %
    rows[2]["stop_reason"] = "time_budget"
    r = evaluate_gates_s1(summarize(rows))
    assert gate1(r, "S1-G2")["passed"] is False and r["verdict"] == "NO-GO"


def test_s1_g3_gold_lost_at_most_one():
    rows = s1_rows()
    rows[0]["gold_in_evidence"] = False
    assert gate1(evaluate_gates_s1(summarize(rows)), "S1-G3")["passed"] is True
    rows[1]["gold_in_evidence"] = False
    assert gate1(evaluate_gates_s1(summarize(rows)), "S1-G3")["passed"] is False
    no_gold = [mkrow(i, answerable=False, total=1, valid=1, tool=1, accepted=1) for i in range(20)]
    assert evaluate_gates_s1(summarize(no_gold))["verdict"] == "INCOMPLETE"


def test_s1_g4_needs_both_median_and_p90_and_is_a_gate():
    rows = s1_rows()
    for i, row in enumerate(rows):
        row["decision_s"] = 20.0 if i < 18 else 40.0                                   # median 20, p90 20
    assert gate1(evaluate_gates_s1(summarize(rows)), "S1-G4")["passed"] is True
    for i, row in enumerate(rows):
        row["decision_s"] = 10.0 if i < 15 else 50.0                                   # median 10, p90 50
    r = evaluate_gates_s1(summarize(rows))
    assert gate1(r, "S1-G4")["passed"] is False and gate1(r, "S1-G4")["role"] == "gate" and r["verdict"] == "NO-GO"
    for row in rows:
        row["decision_s"] = 21.0                                                       # median 21 s
    assert gate1(evaluate_gates_s1(summarize(rows)), "S1-G4")["passed"] is False


def test_s1_info_line_and_no_data():
    rows = s1_rows()
    rows[0]["steps"] = [{"error": "finish without evidence"}]
    r = evaluate_gates_s1(summarize(rows))
    assert "'finish' before any evidence 1" in gate1(r, "S1-I1")["observed"] and gate1(r, "S1-I1")["role"] == "info"
    assert evaluate_gates_s1(summarize([]))["verdict"] == "NO-GO"
    text = format_summary(summarize(rows), r, None, None)
    assert "AGENT SPIKE S1" in text and "VERDICT: GO  (GO needs S1-G1 to S1-G4 to pass)" in text


def test_react3_report_keeps_its_own_title_and_note():
    text = format_summary(summarize(good_rows()), evaluate_gates(summarize(good_rows())), None, None)
    assert "phase 6c-2" in text and "GO needs G1-G4 to pass" in text


def test_no_data_is_no_go():
    assert evaluate_gates(summarize([]))["verdict"] == "NO-GO"


# ------------------------------------------------------------------ follow-ups and report
def fu_row(i, gold_in_evidence=True, gold_in_first=False, gold_count=1):
    return mkrow(i, run="followup", gold_count=gold_count, expected_standalone="ref", first=gold_in_first,
                 evid=gold_in_evidence, question="and that?", effective_question="the topic")


def test_summarize_followups():
    s = summarize_followups([fu_row(1), fu_row(2, gold_in_evidence=False, gold_in_first=True), fu_row(3, gold_count=0)])
    assert (s["n"], s["measurable"], s["gold_in_evidence"], s["gold_in_plain_retrieval"]) == (3, 2, 1, 1)
    assert s["items"][0]["effective_question"] == "the topic"


def test_report_texts_contain_every_gate_the_verdict_and_the_hand_review_table():
    rows = good_rows()
    summary = summarize(rows)
    gates = evaluate_gates(summary)
    fu = [fu_row(1), fu_row(2)]
    probes = {"reload": {"cold_load_s": 5.0, "answer_warm_load_s": 0.1, "decision_load_s": 0.2, "suspected": False},
              "schema": {"form_used": "anyof", "anyof": {"valid": 6, "decisions": 6, "llm_errors": 0}}}
    text = format_summary(summary, gates, summarize_followups(fu), probes)
    for name in ("G1", "G2", "G3", "G4", "G5", "G7", "G6b", "G0 schema", "G0 reload", "VERDICT: GO"):
        assert name in text
    md = review_markdown(rows[:2], fu, text)
    assert "your verdict" in md and "| the topic |" in md and "### R0" in md
    assert format_summary(summary, gates, None, None).count("VERDICT") == 1
    rows[0]["decisions"]["timeouts"] = 3
    assert "cut short by the time budget: 3" in format_summary(summarize(rows), gates, None, None)
    llm_error_step = {"i": 1, "kind": "model", "action": "", "args": {}, "ok": False, "error": "x", "thought": "",
                      "elapsed_s": 1.0, "llm": None, "raw": None, "note": "timeout", "observation": ""}
    bad_reply_step = {**llm_error_step, "i": 2, "llm": {"total_s": 1}, "raw": "{bad"}
    md2 = review_markdown([{**rows[0], "steps": [llm_error_step, bad_reply_step]}], [], text)
    assert "`(llm error)`" in md2 and "`(invalid reply)`" in md2
