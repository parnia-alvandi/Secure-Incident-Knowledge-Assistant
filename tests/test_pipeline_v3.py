"""RAGPipeline with prompt version 3 (JSON reply) and the shared LLM time budget (phase 5e)."""
import json

from _factories import FakeRetriever, make_results
from sia.answering.pipeline import (INSUFFICIENT_TEXT, MIN_REPAIR_BUDGET_S, STATUS_ANSWERED,
                                    STATUS_ERROR, STATUS_INSUFFICIENT, STATUS_NO_ANSWER,
                                    STATUS_PARSE_ERROR, STATUS_UNVERIFIED, RAGPipeline)
from sia.answering.prompt import RESPONSE_SCHEMA
from sia.llm.ollama_client import LLMError, LLMResult


def J(verdict="answer", answer="Hosts should be isolated from the network.", sources=(2,)):
    return json.dumps({"verdict": verdict, "answer": answer, "sources": list(sources)})


class FakeLLM:
    """`replies`: a string or a list of replies (or LLMError instances) returned one after another."""

    def __init__(self, replies, truncated=False, call_seconds=0.0):
        self.replies = replies if isinstance(replies, list) else [replies]
        self.truncated, self.call_seconds = truncated, call_seconds
        self.calls = []

    def generate(self, system, user, on_token=None, history=None, response_schema=None, timeout_s=None):
        self.calls.append({"history": history, "schema": response_schema, "timeout_s": timeout_s})
        r = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if isinstance(r, Exception):
            raise r
        return LLMResult(r, 1500, 80, self.call_seconds, 2.0, 25.0, 6.0, self.truncated)


class Clock:
    """Replaces time.perf_counter in the pipeline so that LLM calls 'take' seconds."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _pipe(llm, **kw):
    kw.setdefault("num_ctx", 4096)
    kw.setdefault("num_predict", 300)
    kw.setdefault("prompt_version", 3)
    return RAGPipeline(FakeRetriever(make_results(5)), llm, **kw)


def test_v3_answer_uses_the_schema_and_builds_sources_from_metadata():
    llm = FakeLLM(J())
    res = _pipe(llm).ask("How to contain hosts?")
    assert res.status == STATUS_ANSWERED and res.answer.startswith("Hosts should")
    assert [s.n for s in res.sources] == [2] and res.sources[0].title == "Guide 2"
    assert llm.calls[0]["schema"] == RESPONSE_SCHEMA
    assert res.timings["verdict"] == "answer" and res.timings["retries"] == 0


def test_v3_verdict_insufficient_gives_the_fixed_text_and_no_fake_sources():
    res = _pipe(FakeLLM(J("insufficient_evidence", "", ()))).ask("What is the capital of France?")
    assert res.status == STATUS_INSUFFICIENT and res.answer == INSUFFICIENT_TEXT
    assert res.sources == [] and len(res.closest) == 3


def test_v3_insufficient_verdict_wins_even_if_answer_text_is_present():
    res = _pipe(FakeLLM(J("insufficient_evidence", "Probably Paris.", (1,)))).ask("q")
    assert res.status == STATUS_INSUFFICIENT and res.answer == INSUFFICIENT_TEXT


def test_v3_invalid_json_is_its_own_status_and_not_repaired():
    llm = FakeLLM("not json at all")
    res = _pipe(llm).ask("q")
    assert res.status == STATUS_PARSE_ERROR and "JSON parse error" in res.reason
    assert res.answer == "" and res.sources == [] and len(res.closest) == 3
    assert len(llm.calls) == 1                           # a repair could not fix cut-off text


def test_v3_truncated_json_is_a_parse_error_with_the_cut_off_warning():
    res = _pipe(FakeLLM('{"verdict": "answer", "answer": "Hosts', truncated=True)).ask("q")
    assert res.status == STATUS_PARSE_ERROR
    assert any("cut off at the generation limit" in w for w in res.warnings)


def test_v3_answer_without_any_valid_citation_is_unverified():
    res = _pipe(FakeLLM(J(sources=()))).ask("q")
    assert res.status == STATUS_UNVERIFIED and res.sources == []


def test_v3_citation_numbers_outside_the_passages_are_ignored_and_reported():
    res = _pipe(FakeLLM(J(sources=(2, 9)))).ask("q")
    assert res.status == STATUS_ANSWERED and [s.n for s in res.sources] == [2]
    assert any("[9]" in w for w in res.warnings)


def test_v3_inline_citations_in_the_answer_text_also_count():
    res = _pipe(FakeLLM(J(answer="Isolate hosts [3].", sources=()))).ask("q")
    assert res.status == STATUS_ANSWERED and [s.n for s in res.sources] == [3]


def test_v3_empty_answer_triggers_one_repair_with_the_v3_message_then_succeeds():
    llm = FakeLLM([J(answer="", sources=(1,)), J()])
    res = _pipe(llm).ask("q")
    assert res.status == STATUS_ANSWERED and res.timings["retries"] == 1 and len(llm.calls) == 2
    assert llm.calls[0]["history"] is None
    roles = [r for r, _ in llm.calls[1]["history"]]
    assert roles == ["assistant", "user"] and "JSON" in llm.calls[1]["history"][1][1]
    assert llm.calls[1]["schema"] == RESPONSE_SCHEMA


def test_v3_empty_answer_twice_gives_no_answer():
    res = _pipe(FakeLLM(J(answer="", sources=(1,))), max_retries=1).ask("q")
    assert res.status == STATUS_NO_ANSWER and res.timings["retries"] == 1


def test_versions_1_and_2_do_not_pass_a_schema():
    llm = FakeLLM("Hosts should be isolated [2].")
    res = _pipe(llm, prompt_version=1).ask("q")
    assert res.status == STATUS_ANSWERED and llm.calls[0]["schema"] is None


# ---- shared time budget ---------------------------------------------------------------------
def _with_clock(monkeypatch_target, clock, fn):
    import sia.answering.pipeline as mod
    real = mod.time.perf_counter
    mod.time.perf_counter = clock
    try:
        return fn()
    finally:
        mod.time.perf_counter = real


class SlowLLM(FakeLLM):
    def __init__(self, replies, clock, seconds_per_call):
        super().__init__(replies)
        self.clock, self.spc = clock, seconds_per_call

    def generate(self, *a, **kw):
        out = super().generate(*a, **kw)
        self.clock.now += self.spc
        return out


def test_no_budget_means_no_timeout_argument_is_passed():
    llm = FakeLLM(J())
    _pipe(llm).ask("q")
    assert llm.calls[0]["timeout_s"] is None


def test_each_call_gets_the_time_that_is_left():
    clock = Clock()
    llm = SlowLLM([J(answer="", sources=(1,)), J()], clock, seconds_per_call=40)
    res = _with_clock(None, clock, lambda: _pipe(llm, max_total_s=120).ask("q"))
    assert res.status == STATUS_ANSWERED and len(llm.calls) == 2
    assert llm.calls[0]["timeout_s"] == 120 and abs(llm.calls[1]["timeout_s"] - 80) < 1e-6


def test_repair_is_skipped_when_too_little_time_is_left():
    clock = Clock()
    llm = SlowLLM([J(answer="", sources=(1,)), J()], clock, seconds_per_call=118)
    res = _with_clock(None, clock, lambda: _pipe(llm, max_total_s=120).ask("q"))
    assert 120 - 118 < MIN_REPAIR_BUDGET_S
    assert res.status == STATUS_NO_ANSWER and len(llm.calls) == 1
    assert any("llm.max_total_s" in w for w in res.warnings)


def test_deadline_error_becomes_status_error_with_diagnostics_in_timings():
    err = LLMError("The model did not answer within 120 s (gave up after 120.4 s).", kind="timeout",
                   elapsed_s=120.4, limit_s=120.0, chunks=1, first_chunk_s=None)
    res = _pipe(FakeLLM(err), max_total_s=120).ask("q")
    assert res.status == STATUS_ERROR and "120 s" in res.reason and res.answer == ""
    t = res.timings
    assert t["llm_timed_out"] is True and t["llm_elapsed_s"] == 120.4 and t["llm_limit_s"] == 120.0
    assert t["retries"] == 0


def test_plain_llm_error_keeps_the_old_timings_shape():
    res = _pipe(FakeLLM(LLMError("Cannot reach the Ollama server."))).ask("q")
    assert res.status == STATUS_ERROR and res.timings["retries"] == 0
    assert "llm_elapsed_s" not in res.timings and "llm_timed_out" not in res.timings


def test_from_settings_passes_the_budget():
    from types import SimpleNamespace as NS
    s = NS(llm=NS(num_ctx=4096, num_predict=300, max_total_s=77.0),
           retrieval=NS(min_score=None), answering=NS(excerpt_chars=350, prompt_version=3, max_retries=1))
    p = RAGPipeline.from_settings(FakeRetriever(make_results(2)), FakeLLM(J()), s)
    assert p.max_total_s == 77.0 and p.prompt_version == 3
