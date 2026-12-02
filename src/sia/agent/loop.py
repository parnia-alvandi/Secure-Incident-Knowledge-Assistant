"""Bounded ReAct loop and evidence adapter (phase 6c).

Flow of one question
    first turn (no history): the code runs the first search with the question itself (no LLM),
        so a single-step question gets exactly the evidence of the plain pipeline;
    then, at most `max_steps` times:  Reason + Act (one JSON decision of the LLM)
        -> ToolBox executes it -> Observe (the observation text is built by the code);
    the passages found are merged (round-robin by rank) into at most `top_k` chunks and handed
    to the unchanged RAGPipeline through `EvidenceRetriever`.

Hard bounds, each recorded as `AgentRun.stop_reason`:
    answer            the model chose "answer" (with evidence in hand)
    max_steps         `max_steps` model decisions were used
    time_budget       the decision phase ran out of `max_total_s`
    context_budget    the next decision prompt would not fit the context window
    invalid_decisions two bad decisions in a row (unparsable reply or rejected tool call)
    llm_error         the language model failed

Safety: the model can only name one of the three read-only tools of `ToolBox` (or "answer");
it cannot write an observation; an "answer" with no evidence is replaced by a default search
(once: if the code already searched the question and found nothing, "answer" is accepted and the
pipeline will report insufficient evidence); if nothing was collected at all, a default search with
the question runs before the answer.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Callable, Protocol

from sia.agent.prompt import (ACTION_ANSWER, StepView, build_action_schema, build_decision_prompt,
                              parse_action)
from sia.agent.tools import TOOL_SEARCH, ToolBox, ToolLimits
from sia.llm.ollama_client import LLMError, LLMResult, OllamaClient
from sia.processing.models import Chunk
from sia.retrieval.vector_retriever import RetrievedChunk, normalize_query

STOP_ANSWER = "answer"
STOP_MAX_STEPS = "max_steps"
STOP_TIME = "time_budget"
STOP_CONTEXT = "context_budget"
STOP_INVALID = "invalid_decisions"
STOP_LLM_ERROR = "llm_error"

KIND_FORCED = "forced"          # step run by the code (default search)
KIND_MODEL = "model"            # step decided by the model

MIN_DECISION_BUDGET_S = 5.0     # a decision needs at least this much of the time budget
MAX_INVALID_STREAK = 2
INVALID_REPLY_LABEL = "(invalid reply)"


class _DecisionLLM(Protocol):
    def generate(self, system: str, user: str, on_token=None, history=None, *,
                 response_schema: dict | None = None, timeout_s: float | None = None) -> LLMResult: ...


@dataclass
class StepRecord:
    index: int                      # 1-based position in the trace
    kind: str                       # forced | model
    thought: str
    action: str                     # "" for an unparsable reply
    args: dict
    observation: str                # exactly what the model saw (tool output built by code)
    ok: bool
    error: str | None = None
    elapsed_s: float = 0.0
    llm: dict | None = None         # total_s, load_s, prompt_tokens, completion_tokens, truncated
    raw: str | None = None          # the model's reply when it could not be parsed (truncated)
    note: str = ""                  # why a forced step ran


@dataclass
class AgentRun:
    question: str
    effective_question: str         # what the answer prompt receives (see AgentLoop.run)
    steps: list[StepRecord]
    stop_reason: str
    evidence: list[RetrievedChunk]
    model_steps: int
    llm_calls: int
    decision_s: float
    warnings: list[str] = field(default_factory=list)


class EvidenceRetriever:
    """Retriever-shaped adapter (`retrieve(query, k)`) over the evidence of the current question.
    RAGPipeline calls `retrieve(question)`; the query is ignored on purpose: the evidence was
    already collected by the agent. `load()` replaces it for the next question."""

    def __init__(self, results: list[RetrievedChunk] | None = None) -> None:
        self._results: list[RetrievedChunk] = list(results or [])

    def load(self, results: list[RetrievedChunk]) -> None:
        self._results = list(results)

    def retrieve(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        return list(self._results if k is None else self._results[:max(k, 0)])


def merge_evidence(lists: list[list[RetrievedChunk]], top_k: int) -> list[RetrievedChunk]:
    """Round-robin by rank over the lists (one per tool call, in call order), duplicates dropped,
    at most `top_k`, ranks renumbered 1..n. With ONE list the result equals that list."""
    out: list[RetrievedChunk] = []
    seen: set[str] = set()
    depth = max((len(lst) for lst in lists), default=0)
    for r in range(depth):
        for lst in lists:
            if r < len(lst) and lst[r].chunk.chunk_id not in seen:
                seen.add(lst[r].chunk.chunk_id)
                out.append(lst[r])
                if len(out) >= top_k:
                    return [replace(it, rank=i) for i, it in enumerate(out, start=1)]
    return [replace(it, rank=i) for i, it in enumerate(out, start=1)]


def _as_retrieved(chunk: Chunk) -> RetrievedChunk:
    """A chunk read with read_chunk has no retrieval score: score 0.0 is a placeholder
    (open point for phase 6d, which decides how sources without a score are displayed)."""
    return RetrievedChunk(chunk, 0.0, 0)


class AgentLoop:
    def __init__(self, llm: _DecisionLLM, toolbox: ToolBox, *, max_steps: int = 3,
                 max_total_s: float | None = 60.0, top_k: int = 5, num_ctx: int = 4096,
                 decision_tokens: int = 120, schema_form: str = "anyof",
                 clock: Callable[[], float] = time.perf_counter) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if top_k < 1 or top_k > toolbox.limits.max_k:
            raise ValueError(f"top_k must be between 1 and {toolbox.limits.max_k} (the tools' max_k)")
        self.llm = llm
        self.toolbox = toolbox
        self.limits: ToolLimits = toolbox.limits
        self.max_steps = max_steps
        self.max_total_s = max_total_s
        self.top_k = top_k
        self.num_ctx = num_ctx
        self.decision_tokens = decision_tokens
        self.schema = build_action_schema(schema_form)
        self._clock = clock

    @classmethod
    def from_settings(cls, settings, llm: _DecisionLLM, toolbox: ToolBox) -> "AgentLoop":
        a = settings.agent
        return cls(llm, toolbox, max_steps=a.max_steps, max_total_s=a.max_total_s,
                   top_k=settings.retrieval.top_k, num_ctx=settings.llm.num_ctx,
                   decision_tokens=a.decision_tokens, schema_form=a.schema_form)

    # ------------------------------------------------------------------ the loop
    def run(self, question: str, history: str = "") -> AgentRun:
        """`history` = SessionMemory.render() ('' on the first turn of a session).

        effective_question: the question as typed, except in a follow-up (non-empty history),
        where it is the first search query the MODEL wrote (a self-contained restatement)."""
        self.toolbox.reset()
        started = self._clock()
        steps: list[StepRecord] = []
        lists: list[list[RetrievedChunk]] = []
        warnings: list[str] = []
        model_steps = llm_calls = streak = 0
        stop = STOP_MAX_STEPS
        default_tried = False           # the question itself has been searched by the code

        if not history.strip():
            self._default_search(question, steps, lists, "first search of the question (no LLM)")
            default_tried = True

        while True:
            if model_steps >= self.max_steps:
                stop = STOP_MAX_STEPS
                break
            remaining = None if self.max_total_s is None else self.max_total_s - (self._clock() - started)
            if remaining is not None and remaining < MIN_DECISION_BUDGET_S:
                stop = STOP_TIME
                break
            views = [StepView(s.action or INVALID_REPLY_LABEL, s.args, s.observation) for s in steps]
            prompt = build_decision_prompt(question, history, views, model_steps, self.max_steps,
                                           self.num_ctx, self.decision_tokens, self.limits)
            if not prompt.fits:
                stop = STOP_CONTEXT
                warnings.append(f"the next decision prompt (~{prompt.estimated_tokens} tokens) does not "
                                f"fit the context window")
                break

            model_steps += 1
            t0 = self._clock()
            try:
                llm = self.llm.generate(prompt.system, prompt.user, None,
                                        response_schema=self.schema, timeout_s=remaining)
            except LLMError as exc:
                steps.append(StepRecord(len(steps) + 1, KIND_MODEL, "", "", {},
                                        f"ERROR: the language model failed: {exc}", False, str(exc),
                                        self._clock() - t0))
                warnings.append(f"the language model failed during the decision phase: {exc}")
                stop = STOP_LLM_ERROR
                break
            llm_calls += 1
            info = {"total_s": round(llm.total_s, 2), "load_s": round(llm.load_s, 2),
                    "prompt_tokens": llm.prompt_tokens, "completion_tokens": llm.completion_tokens,
                    "truncated": llm.truncated}
            parsed = parse_action(llm.text)

            if not parsed.ok:                                           # unparsable decision
                streak += 1
                steps.append(StepRecord(
                    len(steps) + 1, KIND_MODEL, parsed.thought, "", {},
                    f"ERROR: your reply was not a valid decision ({parsed.error}). "
                    f"Reply with the JSON object.", False, parsed.error, self._clock() - t0, info,
                    raw=(llm.text or "")[:300]))
                if streak >= MAX_INVALID_STREAK:
                    stop = STOP_INVALID
                    break
                continue

            if parsed.action == ACTION_ANSWER:
                if not lists and not default_tried:                     # "answer" without evidence
                    steps.append(StepRecord(
                        len(steps) + 1, KIND_MODEL, parsed.thought, ACTION_ANSWER, {},
                        "ERROR (answer): no passages were collected yet; a default search with the "
                        "question was run for you.", False, "answer without evidence",
                        self._clock() - t0, info))
                    self._default_search(question, steps, lists, "the model answered before any evidence")
                    default_tried = True
                    streak = 0
                    continue
                steps.append(StepRecord(len(steps) + 1, KIND_MODEL, parsed.thought, ACTION_ANSWER, {},
                                        "(answer chosen)", True, None, self._clock() - t0, info))
                stop = STOP_ANSWER
                break

            result = self.toolbox.execute(parsed.action, parsed.args)   # Act -> Observe
            steps.append(StepRecord(len(steps) + 1, KIND_MODEL, parsed.thought, parsed.action,
                                    dict(parsed.args), result.observation, result.ok, result.error,
                                    self._clock() - t0, info))
            if result.ok:
                streak = 0
                if result.hits:
                    lists.append(list(result.hits))
                elif result.chunks:
                    lists.append([_as_retrieved(c) for c in result.chunks])
            else:
                streak += 1
                if streak >= MAX_INVALID_STREAK:
                    stop = STOP_INVALID
                    break

        if not lists and not default_tried:
            self._default_search(question, steps, lists, "nothing was collected by the agent")

        return AgentRun(question=question, effective_question=self._effective_question(question, history, steps),
                        steps=steps, stop_reason=stop, evidence=merge_evidence(lists, self.top_k),
                        model_steps=model_steps, llm_calls=llm_calls,
                        decision_s=round(self._clock() - started, 3), warnings=warnings)

    # ------------------------------------------------------------------ helpers
    def _default_search(self, question: str, steps: list[StepRecord], lists: list[list[RetrievedChunk]],
                        note: str) -> None:
        t0 = self._clock()
        result = self.toolbox.execute(TOOL_SEARCH, {"query": question[:1000], "k": self.top_k})
        steps.append(StepRecord(len(steps) + 1, KIND_FORCED, "", TOOL_SEARCH, {"query": question[:1000]},
                                result.observation, result.ok, result.error, self._clock() - t0, note=note))
        if result.ok and result.hits:
            lists.append(list(result.hits))

    @staticmethod
    def _effective_question(question: str, history: str, steps: list[StepRecord]) -> str:
        if not history.strip():
            return question
        for st in steps:
            if st.kind == KIND_MODEL and st.action == TOOL_SEARCH and st.ok:
                try:
                    return normalize_query(str(st.args.get("query", "")))
                except ValueError:
                    break
        return question


def limits_from_settings(settings) -> ToolLimits:
    a = settings.agent
    return ToolLimits(default_k=a.search_k, snippet_chars=a.snippet_chars, read_chars=a.read_chars)


def build_decision_client(settings) -> OllamaClient:
    """Second client for the decision calls: same model and num_ctx as the answer client, so the
    model stays loaded; only num_predict is smaller (agent.decision_tokens)."""
    llm = settings.llm
    return OllamaClient(llm.model, llm.temperature, llm.num_ctx, settings.agent.decision_tokens,
                        llm.keep_alive, llm.timeout_s)
