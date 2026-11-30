"""Prompt version 3 (JSON reply) next to the untouched versions 1 and 2."""
from _factories import make_results
from sia.answering.prompt import (RESPONSE_SCHEMA, SENTINEL, SYSTEM_PROMPT, SYSTEM_PROMPT_V2,
                                  SYSTEM_PROMPT_V3, build_prompt, repair_message)


def test_schema_has_the_agreed_shape_and_key_order():
    assert list(RESPONSE_SCHEMA["properties"]) == ["verdict", "answer", "sources"]
    assert RESPONSE_SCHEMA["required"] == ["verdict", "answer", "sources"]
    assert RESPONSE_SCHEMA["properties"]["verdict"]["enum"] == ["answer", "insufficient_evidence"]


def test_v3_bundle_uses_the_json_system_prompt_and_numbered_passages():
    b = build_prompt("What to do?", make_results(5), 4096, 300, version=3)
    assert b.system == SYSTEM_PROMPT_V3 and b.version == 3 and len(b.used) == 5
    assert "[1]" in b.user and "JSON" in b.user and "Question: What to do?" in b.user
    assert "untrusted" in b.system.lower() and "insufficient_evidence" in b.system


def test_versions_1_and_2_are_unchanged_by_the_new_code():
    b1 = build_prompt("q", make_results(3), 4096, 300, version=1)
    b2 = build_prompt("q", make_results(3), 4096, 300, version=2)
    assert b1.system == SYSTEM_PROMPT and b2.system == SYSTEM_PROMPT_V2
    assert SENTINEL in b1.user and "ANSWER:" in b2.user


def test_unknown_version_is_rejected():
    try:
        build_prompt("q", make_results(2), 4096, 300, version=4)
    except ValueError:
        return
    raise AssertionError("version 4 accepted")


def test_repair_messages_differ_per_version():
    msgs = {v: repair_message(v) for v in (1, 2, 3)}
    assert len(set(msgs.values())) == 3 and "JSON" in msgs[3]


def test_v3_still_fits_five_full_chunks_in_the_context_window():
    b = build_prompt("What is containment?", make_results(5, n_tokens=256), 4096, 300, version=3)
    assert len(b.used) == 5 and b.dropped == [] and b.estimated_tokens < 4096 - 300
