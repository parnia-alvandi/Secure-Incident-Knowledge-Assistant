"""Readable and JSON views of a ReAct turn (phase 6d). Pure functions."""
import json

from _factories import make_chunk
from sia.agent.loop import (KIND_FORCED, KIND_MODEL, STOP_CONTEXT, STOP_FINISH, STOP_INVALID, STOP_LLM_ERROR,
                            STOP_MAX_STEPS, STOP_NO_PROGRESS, STOP_TIME, AgentRun, StepRecord)
from sia.agent.tools import CLOSE_MARK, OPEN_MARK, TOOL_SEARCH
from sia.agent.trace import (JSON_OBSERVATION_CHARS, LINE_CHARS, OBSERVATION_LINES, STOP_LABELS, format_trace,
                             summary_line, trace_to_dict)
from sia.retrieval.vector_retriever import RetrievedChunk

OBS = "search_documents: 2 result(s)\n" + OPEN_MARK + "\n[1] id=doc-p001-00 | Guide 1 | p. 1\n    snippet one\n" \
      "[2] id=doc-p002-00 | Guide 2 | p. 2\n    snippet two\n" + CLOSE_MARK
INFO = {"total_s": 11.2, "load_s": 0.0, "prompt_tokens": 1002, "completion_tokens": 41, "truncated": False}


def evidence(n=2):
    return [RetrievedChunk(make_chunk(i + 1, text="SECRET CHUNK TEXT"), 0.9 - 0.1 * i, i + 1) for i in range(n)]


def run_of(stop=STOP_FINISH, steps=None, ev=None, warnings=None, decision_s=12.3, llm_calls=1):
    steps = steps if steps is not None else [
        StepRecord(1, KIND_FORCED, "", TOOL_SEARCH, {"query": "How to contain hosts?"}, OBS, True, None, 1.4,
                   note="first search of the question (no LLM)"),
        StepRecord(2, KIND_MODEL, "Passages are about containment.", "finish", {}, "(finish chosen)", True, None,
                   10.9, INFO)]
    return AgentRun("How to contain hosts?", "How to contain hosts?", steps, stop,
                    evidence() if ev is None else ev, 1, llm_calls, decision_s, warnings or [])


# ------------------------------------------------------------------ summary line
def test_summary_line_has_the_label_time_decisions_and_passage_count():
    line = summary_line(run_of())
    assert line == ("Agent: finished (the model judged the passages enough) | decision phase 12.3s | "
                    "model decisions 1 | passages given to the answer 2")


def test_every_stop_reason_has_a_readable_label():
    for stop in (STOP_FINISH, STOP_NO_PROGRESS, STOP_MAX_STEPS, STOP_TIME, STOP_CONTEXT, STOP_INVALID, STOP_LLM_ERROR):
        assert STOP_LABELS[stop] in summary_line(run_of(stop=stop)) or stop == STOP_MAX_STEPS


def test_max_steps_is_described_by_what_the_model_did():
    searched = run_of(stop=STOP_MAX_STEPS, steps=[StepRecord(1, KIND_MODEL, "t", TOOL_SEARCH, {"query": "q"}, OBS,
                                                             True, None, 9.0, INFO)])
    assert "searched once more with the model's own query" in summary_line(searched)
    assert STOP_LABELS[STOP_MAX_STEPS] in summary_line(run_of(stop=STOP_MAX_STEPS))


def test_summary_line_without_evidence_and_with_an_unknown_stop_reason():
    line = summary_line(run_of(stop="something_new", ev=[]))
    assert "something_new" in line and "passages given" not in line


# ------------------------------------------------------------------ the full trace
def test_trace_shows_reason_act_observe_and_the_evidence():
    text = format_trace(run_of())
    for expected in ("ReAct trace", "1. [code ] search_documents", "2. [model] finish", "Reason : Passages are about containment.",
                     "Note   : first search of the question (no LLM)", "LLM    : 11.2s, prompt 1002 tok, generated 41 tok",
                     "Observe:", "[1] id=doc-p001-00 | Guide 1 | p. 1", "Stop: finished", "Passages given to the answer step:",
                     "[1] doc-p001-00 | Guide 1 | p. 1 (score 0.900)"):
        assert expected in text, expected
    assert OPEN_MARK not in text and CLOSE_MARK not in text and "SECRET CHUNK TEXT" not in text


def test_trace_shows_rejections_raw_replies_llm_errors_and_warnings():
    steps = [StepRecord(1, KIND_MODEL, "", "", {}, "ERROR", False, "the reply is not valid JSON", 3.0, INFO, raw="{bad"),
             StepRecord(2, KIND_MODEL, "", "", {}, "ERROR", False, "down", 1.0, None, note="error"),
             StepRecord(3, KIND_MODEL, "t", TOOL_SEARCH, {"query": "q"}, "ERROR", False, "repeated action (no progress)",
                        2.0, {**INFO, "truncated": True}, note="no progress")]
    text = format_trace(run_of(stop=STOP_INVALID, steps=steps, ev=[], warnings=["the decision time budget ran out"]))
    assert "(invalid reply)" in text and "(llm error)" in text and "REJECTED: down" in text
    assert "Raw    : '{bad'" in text and "(cut at the token limit)" in text
    assert "Warning: the decision time budget ran out" in text and "(none)" in text


def test_long_observations_are_shortened():
    long_obs = "\n".join(f"line {i} " + "x" * 400 for i in range(OBSERVATION_LINES + 5))
    steps = [StepRecord(1, KIND_FORCED, "", TOOL_SEARCH, {}, long_obs, True, None, 1.0)]
    text = format_trace(run_of(steps=steps))
    assert "... (5 more line(s))" in text
    shown = [ln for ln in text.splitlines() if ln.strip().startswith("line ")]
    assert len(shown) == OBSERVATION_LINES                                                    # not all 17
    assert all(len(ln) <= LINE_CHARS + 12 for ln in text.splitlines() if ln.strip().startswith("line "))


def test_trace_of_an_empty_run_does_not_crash():
    text = format_trace(run_of(steps=[], ev=[]))
    assert "ReAct trace" in text and "(none)" in text


# ------------------------------------------------------------------ json
def test_trace_to_dict_is_json_safe_and_complete():
    steps = run_of().steps + [StepRecord(3, KIND_MODEL, "t", TOOL_SEARCH, {"query": "q"}, "o" * 5000, True, None, 1.0, INFO)]
    d = trace_to_dict(run_of(steps=steps), "searched query")
    d2 = json.loads(json.dumps(d))
    assert d2["asked_as"] == "searched query" and d2["stop_reason"] == STOP_FINISH and d2["decision_s"] == 12.3
    assert [s["kind"] for s in d2["steps"]] == [KIND_FORCED, KIND_MODEL, KIND_MODEL]
    assert d2["steps"][1]["thought"] == "Passages are about containment." and d2["steps"][1]["llm"]["prompt_tokens"] == 1002
    assert len(d2["steps"][2]["observation"]) == JSON_OBSERVATION_CHARS
    assert d2["evidence"][0] == {"rank": 1, "chunk_id": "doc-p001-00", "title": "Guide 1", "location": "p. 1", "score": 0.9}
    assert "SECRET CHUNK TEXT" not in json.dumps(d)
