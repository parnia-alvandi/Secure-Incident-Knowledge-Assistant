"""AgentSession (phase 6d): the real loop, memory, tools and RAGPipeline with scripted LLMs. No Ollama."""
import json
import tempfile
from dataclasses import replace
from pathlib import Path

from _factories import make_chunk
from sia.agent.loop import AgentLoop, EvidenceRetriever, STOP_FINISH, STOP_LLM_ERROR, STOP_MAX_STEPS, STOP_TIME
from sia.agent.memory import SessionMemory
from sia.agent.session import AgentOutcome, AgentSession
from sia.agent.tools import TOOL_SEARCH, ToolBox, ToolLimits
from sia.answering.pipeline import STATUS_ANSWERED, STATUS_INSUFFICIENT, RAGPipeline
from sia.config import load_settings
from sia.llm.ollama_client import LLMError, LLMResult, OllamaClient
from sia.retrieval.vector_retriever import RetrievedChunk, normalize_query

Q1 = "How to contain hosts?"


def raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return True
    raise AssertionError(f"expected {exc.__name__}")


class MapRetriever:
    def __init__(self, mapping, default):
        self.mapping, self.default, self.calls = mapping, default, []

    def retrieve(self, query, k=None):
        self.calls.append((query, k))
        return list(self.mapping.get(query, self.default))[:k]

    @property
    def queries(self):
        return [q for q, _ in self.calls]


class DecisionLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate(self, system, user, on_token=None, history=None, *, response_schema=None, timeout_s=None):
        self.calls.append({"system": system, "user": user, "timeout_s": timeout_s})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return LLMResult(text=r if isinstance(r, str) else json.dumps(r), prompt_tokens=10, completion_tokens=5,
                         total_s=0.1, load_s=0.0)


class AnswerLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate(self, system, user, on_token=None, history=None, **kw):
        self.calls.append({"system": system, "user": user})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return LLMResult(text=r, prompt_tokens=800, completion_tokens=20, total_s=5.0, load_s=0.0,
                         prompt_eval_s=1.0, eval_s=4.0)


FINISH = {"thought": "enough", "action": "finish"}


def search(q):
    return {"thought": "t", "action": TOOL_SEARCH, "query": q}


def hits(chunks, idxs):
    return [RetrievedChunk(chunks[i - 1], round(0.9 - 0.02 * k, 3), k + 1) for k, i in enumerate(idxs)]


def build(decision, answers, mapping=None, default=(1, 2, 3, 4, 5), chunks=None, **loop_kw):
    chunks = chunks or [make_chunk(i) for i in range(1, 9)]
    retr = MapRetriever(mapping or {}, hits(chunks, default))
    box = ToolBox(retr, {c.chunk_id: c for c in chunks}, ToolLimits())
    dec, ans = DecisionLLM(decision), AnswerLLM(answers)
    evidence = EvidenceRetriever()
    pipeline = RAGPipeline(evidence, ans, num_ctx=4096, num_predict=300)
    session = AgentSession(AgentLoop(dec, box, **loop_kw), pipeline, evidence, SessionMemory(3))
    return session, dec, ans, retr, chunks


# ------------------------------------------------------------------ one turn
def test_first_turn_end_to_end():
    session, dec, ans, retr, chunks = build([FINISH], ["Hosts should be isolated [2]."])
    out = session.ask("  " + Q1 + "  ")
    assert isinstance(out, AgentOutcome) and out.result.status == STATUS_ANSWERED
    assert out.result.question == Q1 and out.asked_as == Q1                              # stripped; first turn: unchanged
    assert [s.chunk_id for s in out.result.sources] == ["doc-p002-00"]
    assert len(dec.calls) == 1 and len(ans.calls) == 1 and retr.queries == [normalize_query(Q1)]
    assert chunks[0].text in ans.calls[0]["user"]                                         # the evidence reached the answer prompt
    assert out.run.stop_reason == STOP_FINISH and f"Question: {Q1}" in ans.calls[0]["user"]


def test_memory_records_the_turn_after_the_answer():
    session, *_ = build([FINISH], ["Hosts should be isolated [2]."])
    session.ask(Q1)
    (turn,) = session.memory.turns
    assert (turn.question, turn.status, turn.cited_chunk_ids) == (Q1, STATUS_ANSWERED, ("doc-p002-00",))
    assert turn.gist == "Hosts should be isolated."


class StepClock:
    """Every reading advances 2 s, so the decision phase has a measurable duration."""
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 2.0
        return self.now


def test_timings_and_warnings_include_the_agent():
    session, *_ = build([FINISH], ["Hosts should be isolated [2]."], clock=StepClock())
    out = session.ask(Q1)
    t = out.result.timings
    assert out.run.decision_s >= 4.0                                                      # the fake clock made it non-trivial
    assert t["agent_decision_s"] == out.run.decision_s and t["agent_llm_calls"] == 1
    assert t["total_with_agent_s"] == round(t["total_s"] + out.run.decision_s, 2) > t["total_s"] + 3.9
    assert not any(w.startswith("Agent:") for w in out.result.warnings)


def test_a_search_decision_merges_evidence_and_is_visible_in_the_run():
    session, dec, ans, retr, chunks = build([search("incident recovery")], ["Recover from backups [1]."],
                                            mapping={"incident recovery": None})
    retr.mapping["incident recovery"] = hits(chunks, [6, 7])
    out = session.ask(Q1)
    assert out.run.stop_reason == STOP_MAX_STEPS and out.asked_as == Q1                   # first turn: question unchanged
    assert retr.queries == [normalize_query(Q1), "incident recovery"]
    assert len(out.run.evidence) == 5 and "doc-p006-00" in [r.chunk.chunk_id for r in out.run.evidence]


# ------------------------------------------------------------------ follow-ups and memory
def test_follow_up_uses_the_memory_and_the_models_query():
    session, dec, ans, retr, chunks = build([FINISH, search("containment duration")],
                                            ["Hosts should be isolated [2].", "It takes four hours [1]."],
                                            mapping={})
    session.ask(Q1)
    retr.mapping["containment duration"] = hits(chunks, [6, 7, 8])
    out = session.ask("and how long does it take?")
    assert "Earlier turns of this session" in dec.calls[1]["user"] and Q1 in dec.calls[1]["user"]
    assert "Hosts should be isolated." in dec.calls[1]["user"]                           # the gist of turn 1
    assert out.asked_as == "containment duration" and out.result.question == "and how long does it take?"
    assert "Question: containment duration" in ans.calls[1]["user"] and "how long does it take" not in ans.calls[1]["user"]
    assert [s.chunk_id for s in out.result.sources] == ["doc-p006-00"]
    assert [t.question for t in session.memory.turns] == [Q1, "and how long does it take?"]


def test_insufficient_answers_are_remembered_without_a_gist_or_sources():
    session, *_ = build([FINISH], ["INSUFFICIENT_EVIDENCE"])
    out = session.ask(Q1)
    assert out.result.status == STATUS_INSUFFICIENT
    (turn,) = session.memory.turns
    assert turn.status == STATUS_INSUFFICIENT and turn.gist == "" and turn.cited_chunk_ids == ()


def test_reset_forgets_the_conversation():
    session, dec, ans, retr, _ = build([FINISH, FINISH], ["Hosts should be isolated [2].", "Again [1]."])
    session.ask(Q1)
    session.reset()
    assert len(session.memory) == 0
    session.ask("a new topic?")
    assert "Earlier turns" not in dec.calls[1]["user"]                                    # no history after /reset
    assert retr.queries == [normalize_query(Q1), normalize_query("a new topic?")]         # a fresh first search


def test_the_evidence_belongs_to_one_question():
    session, dec, ans, retr, chunks = build([FINISH, search("other topic")], ["One [1].", "Two [1]."])
    session.ask(Q1)
    assert session.evidence.retrieve("anything") == []                                    # emptied after the turn
    retr.mapping["other topic"] = hits(chunks, [8])
    out = session.ask("and the other?")
    assert [r.chunk.chunk_id for r in out.run.evidence] == ["doc-p008-00"]                # nothing left over from turn 1


# ------------------------------------------------------------------ failures
def test_decision_model_error_still_answers_with_the_first_search():
    session, dec, ans, _, _ = build([LLMError("server down")], ["Hosts should be isolated [1]."])
    out = session.ask(Q1)
    assert out.run.stop_reason == STOP_LLM_ERROR and out.result.status == STATUS_ANSWERED
    assert any(w.startswith("Agent:") and "server down" in w for w in out.result.warnings)
    assert len(ans.calls) == 1


def test_decision_budget_timeout_is_reported_as_the_time_budget():
    cut = LLMError("late", kind="timeout", limit_s=45.0)
    session, *_ = build([cut], ["Hosts should be isolated [1]."])
    out = session.ask(Q1)
    assert out.run.stop_reason == STOP_TIME and out.result.status == STATUS_ANSWERED
    assert "Agent: the decision time budget ran out during a model call" in out.result.warnings


def test_an_unexpected_pipeline_error_leaves_no_half_turn():
    session, *_ = build([FINISH], [RuntimeError("boom")])
    raises(RuntimeError, session.ask, Q1)
    assert len(session.memory) == 0 and session.evidence.retrieve("x") == []


def test_empty_question_is_rejected_before_any_model_call():
    session, dec, ans, retr, _ = build([], [])
    for bad in ("", "   \n", None):
        raises(ValueError, session.ask, bad)                                              # type: ignore[arg-type]
    assert dec.calls == [] and ans.calls == [] and retr.calls == [] and len(session.memory) == 0


def test_a_memory_problem_never_costs_the_answer():
    chunks = [make_chunk(i) for i in range(1, 9)]
    chunks[1] = replace(chunks[1], chunk_id="bad id")                                     # memory accepts plain id tokens only
    session, *_ = build([FINISH], ["Hosts should be isolated [2]."], chunks=chunks)
    out = session.ask(Q1)
    assert out.result.status == STATUS_ANSWERED and out.result.answer.startswith("Hosts should")
    assert any("not stored in the session memory" in w for w in out.result.warnings)
    assert len(session.memory) == 0


# ------------------------------------------------------------------ construction and options
def test_pipeline_must_use_the_sessions_evidence_adapter():
    chunks = [make_chunk(1)]
    retr = MapRetriever({}, hits(chunks, [1]))
    box = ToolBox(retr, {c.chunk_id: c for c in chunks})
    other = RAGPipeline(retr, AnswerLLM([]), num_ctx=4096, num_predict=300)
    raises(ValueError, AgentSession, AgentLoop(DecisionLLM([]), box), other, EvidenceRetriever(), SessionMemory())


def test_set_top_k_limits_the_first_search_and_the_evidence():
    session, dec, ans, retr, _ = build([FINISH], ["Isolate [1]."])
    session.set_top_k(3)
    out = session.ask(Q1)
    assert retr.calls[0][1] == 3 and len(out.run.evidence) == 3
    for bad in (0, 9, -1, True, "5", 2.5):
        raises(ValueError, session.set_top_k, bad)


BASE = """
paths: {docs_dir: data/docs, vector_db_dir: vector_db, logs_dir: logs}
models: {embedding: BAAI/bge-small-en-v1.5, reranker: cross-encoder/ms-marco-MiniLM-L-6-v2}
llm: {provider: ollama, model: qwen-test, temperature: 0.0, num_ctx: 4096, num_predict: 300}
ingestion: {manifest_path: data/manifest.yaml, supported_extensions: [".pdf"], min_chars_per_page: 50}
logging: {level: INFO}
retrieval: {top_k: 4}
agent: {history_turns: 2, decision_tokens: 90, max_total_s: 30}
"""


def test_from_settings_wires_everything_from_the_config():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.yaml"
        p.write_text(BASE, encoding="utf-8")
        s = load_settings(p)
    chunks = {c.chunk_id: c for c in (make_chunk(i) for i in range(1, 4))}
    retr = MapRetriever({}, [])
    session = AgentSession.from_settings(s, retr, chunks, AnswerLLM([]))
    assert session.memory.max_turns == 2 and session.pipeline.retriever is session.evidence
    assert (session.loop.max_steps, session.loop.max_total_s, session.loop.top_k) == (1, 30, 4)
    assert isinstance(session.loop.llm, OllamaClient) and session.loop.llm.options["num_predict"] == 90
    own = DecisionLLM([])
    assert AgentSession.from_settings(s, retr, chunks, AnswerLLM([]), decision_llm=own).loop.llm is own
