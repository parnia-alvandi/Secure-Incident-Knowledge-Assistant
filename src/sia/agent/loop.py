"""Bounded ReAct loop and evidence adapter (S1: one decision, menu = search / finish).

Flow of one question
    first turn (no history): the code runs the first search with the question itself (no LLM),
        so a single-step question gets exactly the evidence of the plain pipeline;
    then, at most `max_steps` times (S1 default: ONCE):  Reason + Act (one compact JSON decision of
        the LLM: search_documents with a query, or finish) -> ToolBox executes it -> Observe (the
        observation text is built by the code);
    the passages found are merged (round-robin by rank) into at most `top_k` chunks and handed
    to the unchanged RAGPipeline through `EvidenceRetriever`.
    In a follow-up (history given) there is no first search: the model's decision writes the
    self-contained query.

Hard bounds, each recorded as `AgentRun.stop_reason`:
    finish            the model chose "finish" (stop researching) with evidence in hand
    no_progress       the model repeated a search: the research is ended (NOT a model "finish")
    max_steps         `max_steps` model decisions were used (with S1's max_steps=1 this is the normal end)
    time_budget       the decision phase ran out of `max_total_s` (also when it cut a model call short)
    context_budget    the next decision prompt would not fit the context window
    invalid_decisions two bad decisions in a row (unparsable reply or rejected tool call)
    llm_error         the language model failed (a real error, not the time budget)

Safety: the model can only name `search_documents` (a read-only tool of `ToolBox`) or "finish";
it cannot write an observation; a "finish" with no evidence is replaced by a default search
(once: if the code already searched the question and found nothing, "finish" is accepted and the
pipeline will report insufficient evidence); if nothing was collected at all, a default search with
the question runs before the answer.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Callable, Protocol

from sia.agent.prompt import (ACTION_FINISH, StepView, build_action_schema, build_decision_prompt,
                              parse_action)
from sia.agent.tools import TOOL_SEARCH, ToolBox, ToolLimits
from sia.llm.ollama_client import LLMError, LLMResult, OllamaClient
from sia.retrieval.vector_retriever import RetrievedChunk, normalize_query

STOP_FINISH = "finish"
STOP_NO_PROGRESS = "no_progress"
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


class AgentLoop:
    def __init__(self, llm: _DecisionLLM, toolbox: ToolBox, *, max_steps: int = 1,
                 max_total_s: float | None = 45.0, top_k: int = 5, num_ctx: int = 4096,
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
        seen: set[tuple] = set()        # searches and reads done so far: a repeat means no progress

        if not history.strip():
            self._default_search(question, steps, lists, "first search of the question (no LLM)", seen)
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
                                           self.num_ctx, self.decision_tokens)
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
                # A timeout that our own remaining budget caused is the time budget, not a model failure.
                budget_cut = (exc.timed_out and remaining is not None
                              and (exc.limit_s is None or exc.limit_s >= remaining - 0.01))
                if budget_cut:
                    steps.append(StepRecord(len(steps) + 1, KIND_MODEL, "", "", {},
                                            "ERROR: the decision time budget ran out during this call.",
                                            False, str(exc), self._clock() - t0, note="timeout"))
                    warnings.append("the decision time budget ran out during a model call")
                    stop = STOP_TIME
                else:
                    steps.append(StepRecord(len(steps) + 1, KIND_MODEL, "", "", {},
                                            f"ERROR: the language model failed: {exc}", False, str(exc),
                                            self._clock() - t0, note="error"))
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

            if parsed.action == ACTION_FINISH:
                if not lists and not default_tried:                     # "finish" without evidence
                    steps.append(StepRecord(
                        len(steps) + 1, KIND_MODEL, parsed.thought, ACTION_FINISH, {},
                        "ERROR (finish): no passages were collected yet; a default search with the "
                        "question was run for you.", False, "finish without evidence",
                        self._clock() - t0, info))
                    self._default_search(question, steps, lists, "the model finished before any evidence", seen)
                    default_tried = True
                    streak = 0
                    continue
                steps.append(StepRecord(len(steps) + 1, KIND_MODEL, parsed.thought, ACTION_FINISH, {},
                                        "(finish chosen)", True, None, self._clock() - t0, info))
                stop = STOP_FINISH
                break

            key = self._repeat_key(parsed.action, parsed.args)
            if key is not None and key in seen:                         # the same search / read again
                steps.append(StepRecord(
                    len(steps) + 1, KIND_MODEL, parsed.thought, parsed.action, dict(parsed.args),
                    "ERROR: this search or read was already done; the research is ended.", False,
                    "repeated action (no progress)", self._clock() - t0, info, note="no progress"))
                stop = STOP_NO_PROGRESS
                break
            if key is not None:
                seen.add(key)
            result = self.toolbox.execute(parsed.action, parsed.args)   # Act -> Observe
            steps.append(StepRecord(len(steps) + 1, KIND_MODEL, parsed.thought, parsed.action,
                                    dict(parsed.args), result.observation, result.ok, result.error,
                                    self._clock() - t0, info))
            if result.ok:
                streak = 0
                if result.hits:
                    lists.append(list(result.hits))
            else:
                streak += 1
                if streak >= MAX_INVALID_STREAK:
                    stop = STOP_INVALID
                    break

        if not lists and not default_tried:
            self._default_search(question, steps, lists, "nothing was collected by the agent", seen)

        return AgentRun(question=question, effective_question=self._effective_question(question, history, steps),
                        steps=steps, stop_reason=stop, evidence=merge_evidence(lists, self.top_k),
                        model_steps=model_steps, llm_calls=llm_calls,
                        decision_s=round(self._clock() - started, 3), warnings=warnings)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _repeat_key(action: str, args: dict) -> tuple | None:
        """Identity of a search for the no-progress rule (None when the query is malformed: the
        toolbox rejects those). Same query = same normalized text, case-insensitive."""
        try:
            if action == TOOL_SEARCH:
                query = args.get("query")
                return ("search", normalize_query(query).casefold()) if isinstance(query, str) else None
        except ValueError:                                  # empty query
            return None
        return None

    def _default_search(self, question: str, steps: list[StepRecord], lists: list[list[RetrievedChunk]],
                        note: str, seen: set[tuple]) -> None:
        key = self._repeat_key(TOOL_SEARCH, {"query": question})
        if key is not None:
            seen.add(key)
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
