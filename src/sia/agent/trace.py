"""Readable and JSON views of one ReAct turn (phase 6d). Pure functions: no I/O, no models.

`summary_line` is always printed by ask.py; `format_trace` (the complete Reason -> Act -> Observe
cycle) only with --trace; `trace_to_dict` goes into --json.
"""
from __future__ import annotations

import json

from sia.agent.loop import (INVALID_REPLY_LABEL, KIND_FORCED, KIND_MODEL, STOP_CONTEXT, STOP_FINISH,
                            STOP_INVALID, STOP_LLM_ERROR, STOP_MAX_STEPS, STOP_NO_PROGRESS, STOP_TIME,
                            AgentRun)
from sia.agent.tools import CLOSE_MARK, OPEN_MARK, TOOL_SEARCH

STOP_LABELS = {
    STOP_FINISH: "finished (the model judged the passages enough)",
    STOP_NO_PROGRESS: "the model repeated a search (ignored; the first results were kept)",
    STOP_MAX_STEPS: "decision step used",
    STOP_TIME: "decision time budget reached",
    STOP_CONTEXT: "the decision prompt did not fit the context window",
    STOP_INVALID: "invalid decisions (plain retrieval used)",
    STOP_LLM_ERROR: "decision model error (plain retrieval used)",
}
OBSERVATION_LINES = 12          # lines of an observation shown by format_trace
LINE_CHARS = 160
JSON_OBSERVATION_CHARS = 1200


def _model_searches(run: AgentRun) -> int:
    return sum(1 for s in run.steps if s.kind == KIND_MODEL and s.action == TOOL_SEARCH and s.ok)


def summary_line(run: AgentRun) -> str:
    label = STOP_LABELS.get(run.stop_reason, run.stop_reason)
    if run.stop_reason == STOP_MAX_STEPS and _model_searches(run):
        label = "searched once more with the model's own query"
    parts = [f"Agent: {label}", f"decision phase {run.decision_s:.1f}s", f"model decisions {run.llm_calls}"]
    if run.evidence:
        parts.append(f"passages given to the answer {len(run.evidence)}")
    return " | ".join(parts)


def _label(step) -> str:
    if step.action:
        return step.action
    return "(llm error)" if step.kind == KIND_MODEL and step.llm is None else INVALID_REPLY_LABEL


def _observation_lines(text: str) -> list[str]:
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip() not in (OPEN_MARK, CLOSE_MARK)]
    shown = [(ln if len(ln) <= LINE_CHARS else ln[:LINE_CHARS].rstrip() + " ...") for ln in lines[:OBSERVATION_LINES]]
    if len(lines) > OBSERVATION_LINES:
        shown.append(f"... ({len(lines) - OBSERVATION_LINES} more line(s))")
    return shown


def format_trace(run: AgentRun) -> str:
    out = ["ReAct trace (the first search is made by the code; then ONE model decision: search or finish)"]
    for s in run.steps:
        who = "code " if s.kind == KIND_FORCED else "model"
        status = "ok" if s.ok else f"REJECTED: {s.error}"
        out.append(f" {s.index}. [{who}] {_label(s)} {json.dumps(s.args, ensure_ascii=False)}  -> {status}  ({s.elapsed_s:.1f}s)")
        if s.thought:
            out.append(f"      Reason : {s.thought}")
        if s.note:
            out.append(f"      Note   : {s.note}")
        if s.llm:
            out.append(f"      LLM    : {s.llm['total_s']}s, prompt {s.llm['prompt_tokens']} tok, "
                       f"generated {s.llm['completion_tokens']} tok" + (" (cut at the token limit)" if s.llm.get("truncated") else ""))
        if s.raw:
            out.append(f"      Raw    : {s.raw!r}")
        out.append("      Observe:")
        out += [f"        {ln}" for ln in _observation_lines(s.observation)]
    out.append(f"Stop: {STOP_LABELS.get(run.stop_reason, run.stop_reason)} | decision phase {run.decision_s:.1f}s | "
               f"model decisions {run.llm_calls}")
    for w in run.warnings:
        out.append(f"Warning: {w}")
    out.append("Passages given to the answer step:")
    if run.evidence:
        out += [f"  [{r.rank}] {r.chunk.chunk_id} | {r.chunk.title} | {r.chunk.location()} (score {r.score:.3f})"
                for r in run.evidence]
    else:
        out.append("  (none)")
    return "\n".join(out)


def trace_to_dict(run: AgentRun, asked_as: str) -> dict:
    """JSON-safe view of a turn (scores of the evidence included, chunk text excluded)."""
    return {
        "stop_reason": run.stop_reason, "asked_as": asked_as, "model_steps": run.model_steps,
        "llm_calls": run.llm_calls, "decision_s": run.decision_s, "warnings": list(run.warnings),
        "steps": [{"index": s.index, "kind": s.kind, "action": s.action, "args": s.args, "thought": s.thought,
                   "ok": s.ok, "error": s.error, "elapsed_s": round(s.elapsed_s, 3), "llm": s.llm,
                   "raw": s.raw, "note": s.note, "observation": s.observation[:JSON_OBSERVATION_CHARS]}
                  for s in run.steps],
        "evidence": [{"rank": r.rank, "chunk_id": r.chunk.chunk_id, "title": r.chunk.title,
                      "location": r.chunk.location(), "score": round(r.score, 4)} for r in run.evidence],
    }
