"""parse_structured_json: strict parsing of the JSON reply of prompt version 3."""
import json

from sia.answering.parse import VERDICT_ANSWER, VERDICT_INSUFFICIENT, parse_structured_json


def _j(**kw):
    base = {"verdict": "answer", "answer": "Isolate the host [1].", "sources": [1]}
    base.update(kw)
    return json.dumps(base)


def test_valid_answer():
    r = parse_structured_json(_j())
    assert r.ok and r.verdict == VERDICT_ANSWER and r.answer == "Isolate the host [1]."
    assert r.sources == [1] and r.error is None and r.ignored_sources == 0


def test_valid_insufficient_evidence():
    r = parse_structured_json('{"verdict":"insufficient_evidence","answer":"","sources":[]}')
    assert r.ok and r.verdict == VERDICT_INSUFFICIENT and r.answer == "" and r.sources == []


def test_whitespace_and_pretty_printing_are_fine():
    r = parse_structured_json('\n  {\n  "verdict": "answer",\n  "answer": "x y",\n  "sources": [2, 3]\n}\n ')
    assert r.ok and r.sources == [2, 3]


def test_truncated_json_is_an_error_not_guessed():
    r = parse_structured_json('{\n  "verdict": "answer",\n  "answer')
    assert not r.ok and "invalid JSON" in r.error and r.answer == ""


def test_not_json_and_not_an_object():
    for raw in ("", "INSUFFICIENT_EVIDENCE", "[1, 2]", "42", '"text"'):
        r = parse_structured_json(raw)
        assert not r.ok and r.error, raw


def test_missing_keys_are_listed():
    r = parse_structured_json('{"verdict": "answer", "answer": "x"}')
    assert not r.ok and "sources" in r.error


def test_wrong_types_and_unknown_verdict():
    assert not parse_structured_json(_j(verdict="maybe")).ok
    assert not parse_structured_json(_j(answer=5)).ok
    assert not parse_structured_json(_j(sources="1, 2")).ok
    assert not parse_structured_json(_j(verdict=None)).ok


def test_non_integer_sources_are_ignored_and_counted_duplicates_removed():
    r = parse_structured_json(_j(sources=[1, "2", 2.5, True, None, 1, 3]))
    assert r.ok and r.sources == [1, 3] and r.ignored_sources == 4


def test_extra_keys_are_tolerated():
    assert parse_structured_json(_j(note="x")).ok
