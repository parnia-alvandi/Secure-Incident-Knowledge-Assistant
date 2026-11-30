"""OllamaClient: JSON schema (non-stream), per-call time limit and error diagnostics (phase 5e)."""
import time

from sia.llm.ollama_client import LLMError, OllamaClient

SCHEMA = {"type": "object"}


class Resp(dict):
    pass


class SchemaClient:
    """Fake client: stream=False returns one response, stream=True yields pieces."""

    def __init__(self, text='{"verdict":"insufficient_evidence","answer":"","sources":[]}',
                 reason="stop", delay=0.0, pieces=3, error=None):
        self.text, self.reason, self.delay, self.pieces, self.error = text, reason, delay, pieces, error
        self.kwargs = None

    def chat(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        if not kwargs["stream"]:
            return Resp(message={"content": self.text}, done=True, done_reason=self.reason,
                        prompt_eval_count=900, eval_count=20, eval_duration=2_000_000_000)
        return self._stream()

    def _stream(self):
        for i in range(self.pieces):
            time.sleep(self.delay)
            yield {"message": {"content": f"w{i} "}, "done": False}
        yield {"message": {"content": ""}, "done": True, "done_reason": "stop"}


def test_schema_call_is_not_streamed_and_passes_the_format():
    fake = SchemaClient()
    seen = []
    res = OllamaClient("m", client=fake).generate("s", "u", seen.append, response_schema=SCHEMA)
    assert fake.kwargs["stream"] is False and fake.kwargs["format"] == SCHEMA
    assert seen == []                                   # nothing is streamed
    assert res.text.startswith('{"verdict"') and res.completion_tokens == 20
    assert res.truncated is False and res.done_reason == "stop"


def test_no_schema_means_stream_and_no_format_argument():
    fake = SchemaClient()
    res = OllamaClient("m", client=fake).generate("s", "u")
    assert fake.kwargs["stream"] is True and "format" not in fake.kwargs
    assert res.text == "w0 w1 w2"


def test_truncated_schema_reply_is_flagged():
    fake = SchemaClient(text='{"verdict": "answer", "ans', reason="length")
    res = OllamaClient("m", client=fake).generate("s", "u", response_schema=SCHEMA)
    assert res.truncated is True and res.done_reason == "length"


def test_stream_stops_when_the_call_budget_is_used_up_and_says_where_the_time_went():
    fake = SchemaClient(delay=0.05, pieces=50)
    try:
        OllamaClient("m", client=fake).generate("s", "u", timeout_s=0.12)
    except LLMError as e:
        assert e.timed_out and e.chunks is not None and 1 <= e.chunks < 50
        assert 0.1 <= e.elapsed_s < 1.0 and e.first_chunk_s is not None
        assert "gave up after" in str(e) and "piece(s) received" in str(e) and "llm.max_total_s" in str(e)
        d = e.details()
        assert d["llm_timed_out"] is True and d["llm_chunks"] == e.chunks
    else:
        raise AssertionError("no deadline error")


def test_a_stream_that_finishes_in_time_is_not_cut():
    res = OllamaClient("m", client=SchemaClient(delay=0.0, pieces=3)).generate("s", "u", timeout_s=5)
    assert res.text == "w0 w1 w2"


def test_no_budget_given_means_no_wall_clock_check():
    res = OllamaClient("m", client=SchemaClient(delay=0.03, pieces=6)).generate("s", "u")
    assert res.text.count("w") == 6


def test_client_timeout_exception_reports_elapsed_and_limit():
    class ReadTimeout(Exception):           # same class name as httpx.ReadTimeout, empty message
        pass

    fake = SchemaClient(error=ReadTimeout(""))
    try:
        OllamaClient("m", client=fake).generate("s", "u", response_schema=SCHEMA, timeout_s=2)
    except LLMError as e:
        assert e.timed_out and e.limit_s == 2 and e.elapsed_s is not None
        assert "within 2 s" in str(e) and "timeout_s" in str(e)
    else:
        raise AssertionError("no LLMError")


def test_other_errors_are_not_marked_as_timeouts():
    try:
        OllamaClient("m", client=SchemaClient(error=Exception("boom"))).generate("s", "u")
    except LLMError as e:
        assert not e.timed_out and "boom" in str(e) and "llm_timed_out" not in e.details()
    else:
        raise AssertionError("no LLMError")


def test_effective_limit_never_exceeds_timeout_s_of_the_client():
    class Probe(OllamaClient):
        def _client_for(self, limit_s):
            self.seen = limit_s
            return super()._client_for(limit_s)

    p = Probe("m", timeout_s=300, client=SchemaClient())
    p.generate("s", "u", timeout_s=120)
    assert p.seen == 120
    p.generate("s", "u", timeout_s=900)
    assert p.seen == 300
    p.generate("s", "u")
    assert p.seen == 300


def test_empty_schema_reply_is_an_error():
    try:
        OllamaClient("m", client=SchemaClient(text="  ")).generate("s", "u", response_schema=SCHEMA)
    except LLMError as e:
        assert "empty" in str(e)
    else:
        raise AssertionError("empty reply accepted")
