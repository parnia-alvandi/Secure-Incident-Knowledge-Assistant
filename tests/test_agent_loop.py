"""Bounded ReAct loop, evidence merge and adapter (phase 6c). Scripted LLM, fake clock: no Ollama."""
import ast
import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from _factories import make_chunk
from sia.agent import loop as loop_module
from sia.agent.loop import (INVALID_REPLY_LABEL, KIND_FORCED, KIND_MODEL, STOP_ANSWER, STOP_CONTEXT,
                            STOP_INVALID, STOP_LLM_ERROR, STOP_MAX_STEPS, STOP_TIME, AgentLoop,
                            EvidenceRetriever, build_decision_client, limits_from_settings,
                            merge_evidence)
from sia.agent.prompt import build_action_schema
from sia.agent.tools import TOOL_INFO, TOOL_READ, TOOL_SEARCH, ToolBox, ToolLimits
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
    return {"thought": thought, "action": action, "args": args}


def search(q, **kw):
    return act(TOOL_SEARCH, query=q, **kw)


ANSWER = act("answer", "enough")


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
    assert run.stop_reason == STOP_ANSWER and run.llm_calls == 1 and run.model_steps == 1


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
    assert run.question == "and how long does it take?" and run.stop_reason == STOP_ANSWER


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
    assert kinds == [(KIND_MODEL, "answer", False), (KIND_FORCED, TOOL_SEARCH, True), (KIND_MODEL, "answer", True)]
    assert retr.queries == [normalize_query(QUESTION)] and run.evidence
    assert run.stop_reason == STOP_ANSWER and run.llm_calls == 2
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


def test_duplicate_query_is_rejected_and_the_model_sees_why():
    loop, llm, retr, _ = env([search(QUESTION), ANSWER])
    run = loop.run(QUESTION)
    assert run.steps[1].ok is False and "already searched" in run.steps[1].error
    assert "already searched" in llm.calls[1]["user"] and retr.queries == [normalize_query(QUESTION)]


def test_two_rejected_tool_calls_in_a_row_stop_the_loop():
    loop, llm, _, _ = env([act(TOOL_READ, chunk_id="nope"), act(TOOL_READ, chunk_id="nope2"), ANSWER])
    run = loop.run(QUESTION)
    assert run.stop_reason == STOP_INVALID and len(llm.calls) == 2 and run.evidence       # forced search kept
    assert len(llm.replies) == 1


def test_a_successful_step_resets_the_invalid_streak():
    loop, _, _, _ = env([act(TOOL_READ, chunk_id="nope"), search("fresh"), act(TOOL_READ, chunk_id="nope"), ANSWER],
                        max_steps=4)
    assert loop.run(QUESTION).stop_reason == STOP_ANSWER


def test_unparsable_reply_is_recorded_and_the_loop_recovers():
    loop, llm, _, _ = env(["not json at all", ANSWER])
    run = loop.run(QUESTION)
    bad = run.steps[1]
    assert bad.ok is False and bad.action == "" and bad.raw == "not json at all"
    assert INVALID_REPLY_LABEL in llm.calls[1]["user"] and "not a valid decision" in llm.calls[1]["user"]
    assert run.stop_reason == STOP_ANSWER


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
    assert run.stop_reason == STOP_ANSWER and llm.calls[0]["timeout_s"] is None


def test_context_budget_stops_before_calling_the_llm():
    loop, llm, _, _ = env([ANSWER])
    run = loop.run(QUESTION, history="word " * 10000)
    assert run.stop_reason == STOP_CONTEXT and llm.calls == [] and run.evidence        # default search ran
    assert any("context window" in w for w in run.warnings)


# ------------------------------------------------------------------ evidence
def test_read_chunk_adds_its_chunks_to_the_evidence_round_robin():
    chunks = doc_chunks()
    retr_default = hits_of([chunks[0], chunks[1]])
    loop, _, retr, box = env([act(TOOL_READ, chunk_id="A-p004-00", neighbors=1), ANSWER], chunks=chunks)
    retr.default = retr_default
    run = loop.run(QUESTION)
    assert ids(run.evidence) == ["A-p000-00", "A-p003-00", "A-p001-00", "A-p004-00"]
    assert [r.rank for r in run.evidence] == [1, 2, 3, 4]
    assert [r.score for r in run.evidence][1] == 0.0 and run.evidence[0].score == 0.9      # read chunks: placeholder


def test_get_source_info_adds_no_evidence():
    loop, _, _, _ = env([act(TOOL_INFO, chunk_id="A-p001-00"), ANSWER])
    run = loop.run(QUESTION)
    assert ids(run.evidence) == ids(hits_of(doc_chunks()[:5])) and run.steps[1].ok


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
    assert run.evidence == [] and run.stop_reason == STOP_ANSWER
    assert len(llm.calls) == 1 and retr.queries == [normalize_query(QUESTION)]            # no second default search


def test_default_search_is_tried_only_once_per_question():
    loop, llm, retr, _ = env([ANSWER, ANSWER])                       # follow-up: nothing found, model answers twice
    retr.default = []
    run = loop.run(QUESTION, history="H")
    assert run.evidence == [] and run.stop_reason == STOP_ANSWER and len(llm.calls) == 2
    assert retr.queries == [normalize_query(QUESTION)]                # one default search, never repeated


# ------------------------------------------------------------------ what the LLM receives / what is stored
def test_schema_and_budget_are_passed_to_the_llm():
    loop, llm, _, _ = env([ANSWER], clock=FakeClock())
    loop.run(QUESTION)
    assert llm.calls[0]["schema"] == build_action_schema("anyof") and llm.calls[0]["timeout_s"] == 60.0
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
