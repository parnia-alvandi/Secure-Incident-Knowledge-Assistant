"""One conversation of the bounded ReAct agent (phase 6d).

AgentSession owns everything that lives across the turns of a conversation and wires the parts
that were built and tested separately:

    question -> memory.render() -> AgentLoop.run (first search by the code, then ONE model decision:
    search_documents with a self-contained query, or finish) -> evidence
    -> EvidenceRetriever -> the UNCHANGED RAGPipeline (prompt v1, citations, evidence gate)
    -> AnswerResult -> memory.add(...)

Rules kept here
* `result.question` is what the user typed. What the answer step was asked is `asked_as`: the same
  text on the first turn, the model's own self-contained query in a follow-up.
* The evidence belongs to ONE question: the adapter is emptied after every turn, also on errors.
* The memory is updated only after a finished answer. A memory problem never costs the answer:
  it becomes a warning.
* Nothing is written to disk or to a log (see memory.py).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from sia.agent.loop import (AgentLoop, AgentRun, EvidenceRetriever, build_decision_client,
                            limits_from_settings)
from sia.agent.memory import SessionMemory
from sia.agent.tools import ToolBox
from sia.answering.pipeline import AnswerResult, RAGPipeline
from sia.processing.models import Chunk


@dataclass
class AgentOutcome:
    result: AnswerResult        # result.question = what the user typed
    run: AgentRun               # the full ReAct trace of this turn
    asked_as: str               # what the answer step was asked (see AgentLoop.run: effective_question)


class AgentSession:
    def __init__(self, loop: AgentLoop, pipeline: RAGPipeline, evidence: EvidenceRetriever,
                 memory: SessionMemory) -> None:
        if pipeline.retriever is not evidence:
            raise ValueError("the pipeline must be built on this session's EvidenceRetriever")
        self.loop, self.pipeline, self.evidence, self.memory = loop, pipeline, evidence, memory

    @classmethod
    def from_settings(cls, settings, retriever, chunks_by_id: Mapping[str, Chunk], answer_llm,
                      decision_llm=None) -> "AgentSession":
        """`retriever`: the real retrieval stack (the first search and the model's searches use it).
        `answer_llm`: the client of the answer step. `decision_llm`: default = a second client of the
        same model with a small num_predict (agent.decision_tokens)."""
        evidence = EvidenceRetriever()
        pipeline = RAGPipeline.from_settings(evidence, answer_llm, settings)
        toolbox = ToolBox(retriever, chunks_by_id, limits_from_settings(settings))
        loop = AgentLoop.from_settings(settings, decision_llm or build_decision_client(settings), toolbox)
        return cls(loop, pipeline, evidence, SessionMemory(settings.agent.history_turns))

    def reset(self) -> None:
        """Forget the conversation (the /reset command)."""
        self.memory.clear()

    def set_top_k(self, k: int) -> None:
        """How many passages the answer step receives (the --k option). The agent's first search asks the
        retrieval stack for exactly this many, so it must be within the tools' limit."""
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= self.loop.limits.max_k:
            raise ValueError(f"--k must be between 1 and {self.loop.limits.max_k} when the agent is on")
        self.loop.top_k = k

    def ask(self, question: str) -> AgentOutcome:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("the question is empty")
        q = question.strip()

        run = self.loop.run(q, self.memory.render())
        self.evidence.load(run.evidence)
        try:
            result = self.pipeline.ask(run.effective_question)
        finally:
            self.evidence.load([])                              # the evidence belongs to one question

        timings = {**result.timings, "agent_decision_s": run.decision_s, "agent_llm_calls": run.llm_calls,
                   "total_with_agent_s": round(result.timings.get("total_s", 0.0) + run.decision_s, 2)}
        warnings = list(result.warnings) + [f"Agent: {w}" for w in run.warnings]
        result = replace(result, question=q, warnings=warnings, timings=timings)

        try:
            self.memory.add(q, result.status, [s.chunk_id for s in result.sources], result.answer)
        except (TypeError, ValueError) as exc:                  # never lose a finished answer to the memory
            result.warnings.append(f"Agent: this turn was not stored in the session memory ({exc})")
        return AgentOutcome(result, run, run.effective_question)
