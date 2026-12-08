"""scripts/ask.py: the answer text of a follow-up and the agent's timing (the script is loaded, not run)."""
import importlib.util
from pathlib import Path

from sia.answering.pipeline import STATUS_ANSWERED, AnswerResult


def load_ask():
    path = Path(__file__).resolve().parents[1] / "scripts" / "ask.py"
    spec = importlib.util.spec_from_file_location("ask_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def result(**timings):
    return AnswerResult("and how long?", STATUS_ANSWERED, "Four hours [1].", timings={"total_s": 30.0, "retrieval_s": 0.0, **timings})


def test_a_follow_up_shows_what_was_searched():
    ask = load_ask()
    text = ask.format_answer(result(), "containment duration")
    assert "Q: and how long?   (searched as: containment duration)" in text


def test_no_searched_as_note_when_the_question_was_not_rewritten():
    ask = load_ask()
    assert "searched as" not in ask.format_answer(result(), "and how long?")
    assert "searched as" not in ask.format_answer(result(), None)
    assert "searched as" not in ask.format_answer(result())                      # the plain pipeline path is unchanged


def test_the_agent_time_is_added_to_the_timing_line():
    ask = load_ask()
    with_agent = ask.format_answer(result(agent_decision_s=12.0, total_with_agent_s=42.0))
    assert "with agent 42.0s (decision phase 12.0s)" in with_agent
    assert "with agent" not in ask.format_answer(result())
