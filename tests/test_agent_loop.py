"""Bounded ReAct loop, evidence merge and adapter (phase 6c). Scripted LLM, fake clock: no Ollama."""
import ast
import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from _factories import make_chunk
from sia.agent import loop as loop_module
from sia.agent.loop import (INVALID_REPLY_LABEL, KIND_FORCED, KIND_MODEL, STOP_CONTEXT, STOP_FINISH,
                            STOP_INVALID, STOP_LLM_ERROR, STOP_MAX_STEPS, STOP_NO_PROGRESS, STOP_TIME, AgentLoop,
                            EvidenceRetriever, build_decision_client, limits_from_settings,
                            merge_evidence)
from sia.agent.prompt import build_action_schema
from sia.agent.tools import TOOL_READ, TOOL_SEARCH, ToolBox, ToolLimits, ToolResult
from sia.config import load_settings
from sia.llm.ollama_client import LLMError, LLMResult
from sia.retrieval.vector_retriever import RetrievedChunk, normalize_query

QUESTION = "What is containment?"


def mk(doc, idx, text=None):
    c = make_chunk(idx, text=text)
    return replace(c, doc_id=doc, chunk_id=f"{doc}-p{idx:03d}-00", chunk_index=idx, title=f"Title {doc}")


def hits_of(chunks, base=0.9):
    return [RetrievedChunk(c, round(base - 0.01 * i, 3), i + 1) for i, c in enumerate(chunks)]


def doc_chunks():
    return [mk("A", i) for i in range(5)] + [mk("B", i) for i in range(3)]


class MapRetriever:
    """Different results per (normalized) query; records every call."""
    def __init__(self, mapping, default):
        self.mapping, self.default, self.calls = mapping, default, []

    def retrieve(self, query, k=None):
        self.calls.append((query, k))
        return list(self.mapping.get(query, self.default))[:k]

    @property
    def queries(self):
        return [q for q, _ in self.calls]


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class ScriptedLLM:
    def __init__(self, replies, clock=None, advance=0.0):
        self.replies, self.calls, self.clock, self.advance = list(replies), [], clock, advance

    def generate(self, system, user, on_token=None, history=None, *, response_schema=None, timeout_s=None):
        self.calls.append({"system": system, "user": user, "schema": response_schema, "timeout_s": timeout_s})
        if self.clock is not None:
            self.clock.now += self.advance
        assert self.replies, "unexpected extra LLM call"
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return LLMResult(text=r if isinstance(r, str) else json.dumps(r), prompt_tokens=100,
                         completion_tokens=20, total_s=0.5, load_s=0.0)


def act(action, thought="t", **args):
    """One decision in the compact S1 shape: {"thought", "action"[, "query"]}."""
    reply = {"thought": thought, "action": action}
    if action == TOOL_SEARCH:
        reply["query"] = args.get("query", "")
    return reply


def search(q):
    return act(TOOL_SEARCH, query=q)


ANSWER = act("finish", "enough")


class SpyBox(ToolBox):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.executed = []

    def execute(self, name, args):
        result = super().execute(name, args)
        self.executed.append((name, args, result))
        return result


def env(replies, mapping=None, chunks=None, clock=None, advance=0.0, **kw):
    chunks = chunks or doc_chunks()
    retr = MapRetriever(mapping or {}, hits_of(chunks[:5]))
    box = SpyBox(retr, {c.chunk_id: c for c in chunks}, ToolLimits())
    llm = ScriptedLLM(replies, clock, advance)
    kw.setdefault("max_steps", 3)           # the generic tests exercise the multi-step machinery; S1 tests pass 1
    loop = AgentLoop(llm, box, clock=clock or time.perf_counter, **kw)
    return loop, llm, retr, box


def ids(evidence):
    return [r.chunk.chunk_id for r in evidence]


# ------------------------------------------------------------------ first turn / follow-up
def test_first_turn_starts_with_a_code_search_and_no_llm_call():
    loop, llm, retr, _ = env([ANSWER])
    run = loop.run(QUESTION)
    first = run.steps[0]
    assert first.kind == KIND_FORCED and first.action == TOOL_SEARCH and first.args["query"] == QUESTION
    assert retr.queries == [normalize_query(QUESTION)] and retr.calls[0][1] == 5
    assert len(llm.calls) == 1 and "Step 1: search_documents" in llm.calls[0]["user"]
    assert run.stop_reason == STOP_FINISH and run.llm_calls == 1 and run.model_steps == 1


def test_single_step_evidence_equals_the_plain_retrieval():
    chunks = doc_chunks()
    loop, _, retr, _ = env([ANSWER])
    run = loop.run(QUESTION)
    expected = hits_of(chunks[:5])
    assert [(r.chunk.chunk_id, r.score, r.rank) for r in run.evidence] == \
           [(r.chunk.chunk_id, r.score, r.rank) for r in expected]
    assert run.effective_question == QUESTION


def test_follow_up_lets_the_model_decide_first_and_uses_its_query():
    loop, llm, retr, _ = env([search("incident notification deadline"), ANSWER])
    run = loop.run("and how long does it take?", history="HISTORY-BLOCK")
    assert run.steps[0].kind == KIND_MODEL and retr.queries == ["incident notification deadline"]
    assert "HISTORY-BLOCK" in llm.calls[0]["user"] and "No step taken yet" in llm.calls[0]["user"]
    assert run.effective_question == "incident notification deadline"
    assert run.question == "and how long does it take?" and run.stop_reason == STOP_FINISH


def test_first_turn_question_is_never_rewritten_by_the_model():
    loop, _, _, _ = env([search("something the model prefers"), ANSWER])
    run = loop.run(QUESTION)
    assert run.effective_question == QUESTION and run.question == QUESTION


def test_follow_up_effective_question_skips_a_rejected_search():
    loop, _, _, _ = env([search("   "), search("real topic"), ANSWER])
    run = loop.run("and then?", history="H")
    assert [s.ok for s in run.steps[:2]] == [False, True]
    assert run.effective_question == "real topic"


def test_follow_up_without_any_model_search_keeps_the_question():
    loop, _, _, _ = env([ANSWER, ANSWER])
    assert loop.run("and then?", history="H").effective_question == "and then?"


def test_answer_without_evidence_is_replaced_by_a_default_search():
    loop, llm, retr, _ = env([ANSWER, ANSWER])
    run = loop.run(QUESTION, history="H")
    kinds = [(s.kind, s.action, s.ok) for s in run.steps]
    assert kinds == [(KIND_MODEL, "finish", False), (KIND_FORCED, TOOL_SEARCH, True), (KIND_MODEL, "finish", True)]
    assert retr.queries == [normalize_query(QUESTION)] and run.evidence
    assert run.stop_reason == STOP_FINISH and run.llm_calls == 2
    assert "a default search" in llm.calls[1]["user"]                                # the model is told


# ------------------------------------------------------------------ hard bounds
def test_max_steps_is_a_hard_bound():
    loop, llm, retr, _ = env([search("one"), search("two"), search("three")], max_steps=3)
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_MAX_STEPS and run.model_steps == 3 and len(llm.calls) == 3
    assert retr.queries == [normalize_query(QUESTION), "one", "two", "three"]


def test_max_steps_one():
    loop, llm, _, _ = env([search("one")], max_steps=1)
    assert loop.run(QUESTION).stop_reason == STOP_MAX_STEPS and len(llm.calls) == 1


def test_repeating_the_question_as_a_search_ends_the_research():
    loop, llm, retr, _ = env([search(QUESTION), ANSWER])
    run = loop.run(QUESTION)
    bad = run.steps[1]
    assert run.stop_reason == STOP_NO_PROGRESS and len(llm.calls) == 1 and len(llm.replies) == 1
    assert bad.ok is False and bad.note == "no progress" and "repeated action" in bad.error
    assert retr.queries == [normalize_query(QUESTION)]                      # the repeat was not even executed
    assert ids(run.evidence) == ids(hits_of(doc_chunks()[:5]))              # the evidence found so far is kept


class RejectingBox(SpyBox):
    """A toolbox that refuses every model search whose query starts with 'bad' (the forced search passes)."""
    def execute(self, name, args):
        if name == TOOL_SEARCH and str(args.get("query", "")).startswith("bad"):
            return ToolResult(False, name, "ERROR (search_documents): refused", "refused")
        return super().execute(name, args)


def rejecting_env(replies, **kw):
    chunks = doc_chunks()
    retr = MapRetriever({}, hits_of(chunks[:5]))
    box = RejectingBox(retr, {c.chunk_id: c for c in chunks}, ToolLimits())
    llm = ScriptedLLM(replies)
    kw.setdefault("max_steps", 3)
    return AgentLoop(llm, box, **kw), llm


def test_two_rejected_tool_calls_in_a_row_stop_the_loop():
    loop, llm = rejecting_env([search("bad one"), search("bad two"), ANSWER])
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_INVALID and len(llm.calls) == 2 and run.evidence       # forced search kept
    assert [s.ok for s in run.steps[1:]] == [False, False]


def test_a_successful_step_resets_the_invalid_streak():
    loop, llm = rejecting_env(["not json", search("fresh"), "not json", ANSWER], max_steps=4)
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_FINISH and len(llm.calls) == 4
    loop, llm = rejecting_env([search("bad one"), search("fresh"), search("bad two"), ANSWER], max_steps=4)
    assert loop.run(QUESTION).stop_reason == STOP_FINISH                                  # rejections not in a row


def test_a_malformed_query_is_an_invalid_decision_not_a_tool_call():
    loop, llm, _, box = env([act(TOOL_SEARCH, query=5), act(TOOL_SEARCH, query="  "), ANSWER])
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_INVALID and [s.ok for s in run.steps[1:]] == [False, False]
    assert [s.action for s in run.steps[1:]] == ["", ""] and [n for n, _, _ in box.executed] == [TOOL_SEARCH]


def test_the_model_cannot_name_read_chunk_or_get_source_info():
    # S1 menu: search_documents / finish only. The tools stay in ToolBox but are not reachable from a decision.
    bad = {"thought": "t", "action": TOOL_READ, "query": ""}
    loop, llm, _, box = env([bad, {"thought": "t", "action": "get_source_info"}, ANSWER])
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_INVALID and [n for n, _, _ in box.executed] == [TOOL_SEARCH]
    assert all("action" in (s.error or "") for s in run.steps[1:])


def test_unparsable_reply_is_recorded_and_the_loop_recovers():
    loop, llm, _, _ = env(["not json at all", ANSWER])
    run = loop.run(QUESTION)
    bad = run.steps[1]
    assert bad.ok is False and bad.action == "" and bad.raw == "not json at all"
    assert INVALID_REPLY_LABEL in llm.calls[1]["user"] and "not a valid decision" in llm.calls[1]["user"]
    assert run.stop_reason == STOP_FINISH


def test_two_unparsable_replies_stop_the_loop():
    loop, llm, _, _ = env(["x", "y", ANSWER])
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_INVALID and len(llm.calls) == 2 and len(llm.replies) == 1


def test_unknown_action_is_never_executed():
    evil = {"thought": "t", "action": "run_shell", "args": {"cmd": "rm -rf /"}}
    loop, llm, _, box = env([evil, evil])
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_INVALID
    assert [name for name, _, _ in box.executed] == [TOOL_SEARCH]                  # only the forced search ran


def test_llm_error_keeps_the_evidence_and_is_reported():
    loop, _, _, _ = env([LLMError("server down")])
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_LLM_ERROR and run.evidence and run.llm_calls == 0
    assert any("server down" in w for w in run.warnings) and run.steps[-1].ok is False
    assert run.steps[-1].note == "error"


def test_a_timeout_caused_by_the_decision_budget_is_the_time_budget_not_an_llm_error():
    # round 1 of the spike: the client gave up after the REMAINING budget (22 s, 7 s...) and the loop called it llm_error
    clock = FakeClock()
    cut = LLMError("The model did not answer within 60 s", kind="timeout", limit_s=60.0)
    loop, llm, _, _ = env([cut], clock=clock, max_total_s=60.0)
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_TIME and run.llm_calls == 0 and run.evidence
    last = run.steps[-1]
    assert last.note == "timeout" and last.ok is False and "time budget" in last.observation
    assert any("time budget" in w for w in run.warnings) and not any("failed" in w for w in run.warnings)


def test_a_timeout_without_a_known_limit_is_attributed_to_the_budget_when_one_is_set():
    loop, _, _, _ = env([LLMError("slow", kind="timeout")], clock=FakeClock(), max_total_s=60.0)
    assert loop.run(QUESTION).stop_reason == STOP_TIME


def test_a_timeout_of_the_client_itself_stays_an_llm_error():
    # remaining budget 60 s, but the call was cut at 30 s by llm.timeout_s: that is a slow model, not our budget
    loop, _, _, _ = env([LLMError("slow", kind="timeout", limit_s=30.0)], clock=FakeClock(), max_total_s=60.0)
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_LLM_ERROR and run.steps[-1].note == "error"


def test_a_timeout_without_a_budget_stays_an_llm_error():
    loop, _, _, _ = env([LLMError("slow", kind="timeout", limit_s=300.0)], clock=FakeClock(), max_total_s=None)
    assert loop.run(QUESTION).stop_reason == STOP_LLM_ERROR


# ------------------------------------------------------------------ no progress (repeated search / read)
def test_a_repeated_search_ends_the_research_case_and_space_insensitive():
    loop, llm, retr, _ = env([search("Isolate the host"), search("  isolate   THE host "), ANSWER], max_steps=3)
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_NO_PROGRESS and len(llm.calls) == 2
    assert retr.queries == [normalize_query(QUESTION), "Isolate the host"]
    assert run.steps[-1].ok is False and run.steps[-1].action == TOOL_SEARCH


def test_no_progress_is_not_counted_as_the_models_own_finish():
    loop, _, _, _ = env([search(QUESTION)])
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_NO_PROGRESS and run.stop_reason != STOP_FINISH == "finish"


def test_time_budget_stops_the_loop():
    clock = FakeClock()
    loop, llm, _, _ = env([search("one"), search("two")], clock=clock, advance=58.0, max_total_s=60.0)
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_TIME and len(llm.calls) == 1
    assert llm.calls[0]["timeout_s"] == 60.0                                         # remaining budget is passed on


def test_time_budget_can_be_off():
    clock = FakeClock()
    loop, llm, _, _ = env([search("one"), ANSWER], clock=clock, advance=1000.0, max_total_s=None)
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_FINISH and llm.calls[0]["timeout_s"] is None


def test_context_budget_stops_before_calling_the_llm():
    loop, llm, _, _ = env([ANSWER])
    run = loop.run(QUESTION, history="word " * 10000)
    assert run.stop_reason == STOP_CONTEXT and llm.calls == [] and run.evidence        # default search ran
    assert any("context window" in w for w in run.warnings)


# ------------------------------------------------------------------ evidence
def test_a_second_search_is_merged_with_the_first():
    chunks = doc_chunks()
    second = hits_of([chunks[5], chunks[6], chunks[7]], base=0.5)
    loop, _, _, _ = env([search("recovery"), ANSWER], mapping={"recovery": second}, chunks=chunks)
    run = loop.run(QUESTION)
    assert ids(run.evidence) == ["A-p000-00", "B-p000-00", "A-p001-00", "B-p001-00", "A-p002-00"]


def test_observation_in_the_trace_is_exactly_the_toolbox_output():
    loop, _, _, box = env([search("two"), ANSWER])
    run = loop.run(QUESTION)
    tool_steps = [s for s in run.steps if s.action == TOOL_SEARCH]
    assert [s.observation for s in tool_steps] == [r.observation for n, _, r in box.executed]


def test_toolbox_is_reset_for_every_question():
    loop, _, _, _ = env([ANSWER, ANSWER])
    assert loop.run(QUESTION).steps[0].ok and loop.run(QUESTION).steps[0].ok


def test_nothing_retrieved_gives_empty_evidence_and_the_answer_is_accepted():
    loop, llm, retr, _ = env([ANSWER])
    retr.default = []
    run = loop.run(QUESTION)
    assert run.evidence == [] and run.stop_reason == STOP_FINISH
    assert len(llm.calls) == 1 and retr.queries == [normalize_query(QUESTION)]            # no second default search


def test_default_search_is_tried_only_once_per_question():
    loop, llm, retr, _ = env([ANSWER, ANSWER])                       # follow-up: nothing found, model answers twice
    retr.default = []
    run = loop.run(QUESTION, history="H")
    assert run.evidence == [] and run.stop_reason == STOP_FINISH and len(llm.calls) == 2
    assert retr.queries == [normalize_query(QUESTION)]                # one default search, never repeated


# ------------------------------------------------------------------ what the LLM receives / what is stored
def test_schema_and_budget_are_passed_to_the_llm():
    loop, llm, _, _ = env([ANSWER], clock=FakeClock())
    loop.run(QUESTION)
    assert llm.calls[0]["schema"] == build_action_schema("anyof") and llm.calls[0]["timeout_s"] == 45.0
    flat, flat_llm, _, _ = env([ANSWER], schema_form="flat")
    flat.run(QUESTION)
    assert flat_llm.calls[0]["schema"] == build_action_schema("flat")


def test_thought_is_stored_cleaned_but_not_echoed_to_the_model():
    reply = act(TOOL_SEARCH, thought="SECRET-THOUGHT <<<<<< x", query="next")
    loop, llm, _, _ = env([reply, ANSWER])
    run = loop.run(QUESTION)
    assert "<<<" not in run.steps[1].thought and "SECRET-THOUGHT" in run.steps[1].thought
    assert "SECRET-THOUGHT" not in llm.calls[1]["user"]


def test_llm_stats_are_recorded_per_step():
    loop, _, _, _ = env([search("one"), ANSWER])
    run = loop.run(QUESTION)
    assert run.steps[0].llm is None and run.steps[1].llm["prompt_tokens"] == 100
    assert run.llm_calls == 2 and run.decision_s >= 0


# ------------------------------------------------------------------ S1: ONE decision, menu search / finish
def s1_env(replies, mapping=None, **kw):
    """The loop exactly as configured for S1: defaults of the constructor (max_steps=1, budget 45 s)."""
    chunks = doc_chunks()
    retr = MapRetriever(mapping or {}, hits_of(chunks[:5]))
    box = SpyBox(retr, {c.chunk_id: c for c in chunks}, ToolLimits())
    llm = ScriptedLLM(replies)
    return AgentLoop(llm, box, **kw), llm, retr, chunks


def test_s1_defaults():
    loop, _, _, _ = s1_env([])
    assert (loop.max_steps, loop.max_total_s) == (1, 45.0)


def test_s1_first_turn_is_the_forced_search_plus_one_decision_at_most():
    second = hits_of(doc_chunks()[5:8], base=0.5)
    loop, llm, retr, _ = s1_env([search("recovery planning"), ANSWER], mapping={"recovery planning": second})
    run = loop.run(QUESTION)
    assert len(llm.calls) == 1 and run.model_steps == 1 and len(llm.replies) == 1          # the second reply is never used
    assert run.stop_reason == STOP_MAX_STEPS
    assert retr.queries == [normalize_query(QUESTION), "recovery planning"]
    assert ids(run.evidence) == ["A-p000-00", "B-p000-00", "A-p001-00", "B-p001-00", "A-p002-00"]   # merged, capped at 5


def test_s1_finish_after_the_forced_search_keeps_the_plain_evidence():
    loop, llm, retr, _ = s1_env([ANSWER])
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_FINISH and len(llm.calls) == 1 and retr.queries == [normalize_query(QUESTION)]
    assert ids(run.evidence) == ids(hits_of(doc_chunks()[:5])) and run.effective_question == QUESTION


def test_s1_follow_up_has_no_forced_search_and_the_decision_writes_the_query():
    loop, llm, retr, _ = s1_env([search("Severity 1 downgrade approval")])
    run = loop.run("and does that need more approval?", history="HISTORY-BLOCK")
    assert len(llm.calls) == 1 and "HISTORY-BLOCK" in llm.calls[0]["user"]
    assert retr.queries == ["Severity 1 downgrade approval"]
    assert run.effective_question == "Severity 1 downgrade approval" and run.stop_reason == STOP_MAX_STEPS
    assert run.steps[0].kind == KIND_MODEL and run.evidence


def test_s1_follow_up_finish_without_evidence_falls_back_to_the_default_search():
    loop, llm, retr, _ = s1_env([ANSWER])
    run = loop.run("and then?", history="H")
    assert [(s.kind, s.ok) for s in run.steps] == [(KIND_MODEL, False), (KIND_FORCED, True)]
    assert retr.queries == [normalize_query("and then?")] and run.evidence
    assert run.effective_question == "and then?"                                           # the model wrote no query


def test_s1_unparsable_decision_ends_with_the_forced_search_evidence():
    loop, llm, _, _ = s1_env(["not json"])
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_MAX_STEPS and len(llm.calls) == 1 and run.evidence


# ------------------------------------------------------------------ construction
def test_constructor_validation():
    chunks = doc_chunks()
    box = ToolBox(MapRetriever({}, []), {c.chunk_id: c for c in chunks})
    for kw in (dict(max_steps=0), dict(top_k=0), dict(top_k=9)):
        try:
            AgentLoop(ScriptedLLM([]), box, **kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kw}")


BASE = """
paths: {docs_dir: data/docs, vector_db_dir: vector_db, logs_dir: logs}
models: {embedding: BAAI/bge-small-en-v1.5, reranker: cross-encoder/ms-marco-MiniLM-L-6-v2}
llm: {provider: ollama, model: qwen-test, temperature: 0.0, num_ctx: 4096, num_predict: 300, keep_alive: 10m}
ingestion: {manifest_path: data/manifest.yaml, supported_extensions: [".pdf"], min_chars_per_page: 50}
logging: {level: INFO}
retrieval: {top_k: 4}
agent: {max_steps: 2, max_total_s: 30, decision_tokens: 90, search_k: 4, snippet_chars: 150, read_chars: 500, schema_form: flat}
"""


def test_wiring_from_settings():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.yaml"
        p.write_text(BASE, encoding="utf-8")
        s = load_settings(p)
    box = ToolBox(MapRetriever({}, []), {c.chunk_id: c for c in doc_chunks()}, limits_from_settings(s))
    assert (box.limits.default_k, box.limits.snippet_chars, box.limits.read_chars) == (4, 150, 500)
    loop = AgentLoop.from_settings(s, ScriptedLLM([]), box)
    assert (loop.max_steps, loop.max_total_s, loop.top_k, loop.num_ctx, loop.decision_tokens) == (2, 30, 4, 4096, 90)
    assert loop.schema == build_action_schema("flat")
    client = build_decision_client(s)
    assert client.model == "qwen-test" and client.options["num_predict"] == 90
    assert client.options["num_ctx"] == 4096 and client.keep_alive == "10m"


# ------------------------------------------------------------------ merge / adapter
def test_merge_single_list_is_unchanged():
    lst = hits_of(doc_chunks()[:5])
    out = merge_evidence([lst], 5)
    assert [(r.chunk.chunk_id, r.score, r.rank) for r in out] == [(r.chunk.chunk_id, r.score, r.rank) for r in lst]


def test_merge_round_robin_dedupes_caps_and_renumbers():
    c = doc_chunks()
    a, b = hits_of([c[0], c[1], c[2]]), hits_of([c[1], c[5], c[6]], base=0.4)
    out = merge_evidence([a, b], 10)
    assert ids(out) == [c[0].chunk_id, c[1].chunk_id, c[5].chunk_id, c[2].chunk_id, c[6].chunk_id]
    assert [r.rank for r in out] == [1, 2, 3, 4, 5]
    assert ids(merge_evidence([a, b], 3)) == [c[0].chunk_id, c[1].chunk_id, c[5].chunk_id]


def test_merge_edge_cases_and_inputs_are_not_mutated():
    assert merge_evidence([], 5) == [] and merge_evidence([[]], 5) == []
    c = doc_chunks()
    a, b = hits_of([c[0], c[1]]), hits_of([c[2]], base=0.3)
    ranks_before = [r.rank for r in a + b]
    merge_evidence([b, a], 5)
    assert [r.rank for r in a + b] == ranks_before


def test_evidence_retriever_behaves_like_a_retriever():
    res = hits_of(doc_chunks()[:5])
    er = EvidenceRetriever(res)
    assert er.retrieve("anything") == res and er.retrieve("anything") is not res
    assert er.retrieve("q", 2) == res[:2] and er.retrieve("q", 0) == []
    er.load(res[:1])
    assert er.retrieve("q") == res[:1]
    assert EvidenceRetriever().retrieve("q") == []


# ------------------------------------------------------------------ module safety
def test_loop_module_imports_and_calls_are_safe():
    tree = ast.parse(Path(loop_module.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    assert names <= {"__future__", "time", "dataclasses", "typing", "sia"}, names
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not called & {"open", "print", "eval", "exec", "compile", "__import__", "input", "getattr", "setattr"}
