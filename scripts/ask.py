"""Ask the local knowledge base (RAG with a bounded ReAct agent: first search -> ONE model decision ->
evidence gate -> local LLM -> sources).

Examples (PowerShell, project root):
  python scripts/ask.py --question "What are the four phases of incident response?"
  python scripts/ask.py --question "..." --trace         # also show the Reason -> Act -> Observe cycle
  python scripts/ask.py --question "..." --json          # machine-readable result (with an "agent" block)
  python scripts/ask.py --question "..." --no-agent      # the plain RAG pipeline, without the agent
  python scripts/ask.py --question "..." --no-llm        # retrieval only (no Ollama needed)
  python scripts/ask.py                                  # interactive: follow-ups use the conversation memory;
                                                         # '/reset' clears it; empty line or 'exit' quits
The agent adds one short model decision per question (about 8-17 s on this CPU); the whole answer takes
roughly 40-60 seconds. The conversation memory lives in RAM only and is never written to disk.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sia.agent.session import AgentSession                                               # noqa: E402
from sia.agent.trace import format_trace, summary_line, trace_to_dict                    # noqa: E402
from sia.answering.pipeline import (STATUS_ANSWERED, STATUS_ERROR, STATUS_INSUFFICIENT,  # noqa: E402
                                    STATUS_UNVERIFIED, AnswerResult, RAGPipeline)
from sia.config import load_settings                                                     # noqa: E402
from sia.llm.ollama_client import OllamaClient                                           # noqa: E402
from sia.config import RETRIEVAL_MODES                                                   # noqa: E402
from sia.retrieval.factory import build_retrieval                                        # noqa: E402
from sia.retrieval.reranker import RerankerUnavailableError                              # noqa: E402
from sia.retrieval.vector_retriever import IndexNotReadyError, RetrievedChunk            # noqa: E402
from sia.runtime import apply_offline_mode, quiet_noisy_loggers                          # noqa: E402

STATUS_LABEL = {STATUS_ANSWERED: "ANSWERED", STATUS_INSUFFICIENT: "INSUFFICIENT EVIDENCE",
                STATUS_UNVERIFIED: "UNVERIFIED (no valid citation)", STATUS_ERROR: "ERROR",
                "no_answer": "NO ANSWER (the model returned no text)",
                "parse_error": "PARSE ERROR (the model's JSON reply could not be read)"}


def origin(r: RetrievedChunk) -> dict:
    """Where each stage ranked a result (only the stages that exist in the active mode)."""
    keys = {"vector_rank": "vector", "bm25_rank": "bm25", "hybrid_rank": "hybrid"}
    return {label: getattr(r, attr) for attr, label in keys.items() if getattr(r, attr, None) is not None}


def format_results(results: list[RetrievedChunk], excerpt_chars: int) -> str:
    lines = []
    for r in results:
        c = r.chunk
        text = " ".join(c.text.split())
        excerpt = text if len(text) <= excerpt_chars else text[:excerpt_chars].rstrip() + " ..."
        found = origin(r)
        where = ("  [" + ", ".join(f"{k} #{v}" for k, v in found.items()) + "]") if found else ""
        lines.append(f"[{r.rank}] score={r.score:.3f}{where}  {c.title}\n"
                     f"    {c.filename} | {c.location()}  (chunk {c.chunk_id})\n"
                     f"    \"{excerpt}\"")
    return "\n".join(lines)


def _refs(title: str, refs) -> list[str]:
    if not refs:
        return []
    out = [f"{title}:"]
    for ref in refs:
        tag = f"[{ref.n}] " if ref.n else "- "
        out.append(f"  {tag}{ref.title}\n      {ref.filename} | {ref.location}  (score {ref.score:.3f})\n"
                   f"      \"{ref.excerpt}\"")
    return out


def format_answer(res: AnswerResult, asked_as: str | None = None) -> str:
    t = res.timings
    q_line = f"\nQ: {res.question}"
    if asked_as and asked_as != res.question:            # a follow-up: show what was actually searched
        q_line += f"   (searched as: {asked_as})"
    lines = [q_line, f"Status: {STATUS_LABEL.get(res.status, res.status)}"]
    if res.answer:
        lines.append(f"Answer: {res.answer}")
    if res.reason:
        lines.append(f"Reason: {res.reason}")
    for w in res.warnings:
        lines.append(f"Warning: {w}")
    lines += _refs("Sources (cited)", res.sources)
    lines += _refs("Closest passages (not cited, shown for transparency)", res.closest)
    if res.others:
        lines.append("Also retrieved, not cited by the answer:")
        for ref in res.others:
            lines.append(f"  [{ref.n}] {ref.title[:70]} | {ref.filename} | {ref.location}  (score {ref.score:.3f})")
    parts = [f"retrieval {t.get('retrieval_s', 0):.2f}s"]
    if "llm_total_s" in t:
        parts.append(f"LLM {t['llm_total_s']:.1f}s (load {t['llm_load_s']:.1f}s; prompt "
                     f"{t['prompt_tokens']} tok @ {t.get('prompt_tokens_per_s')} tok/s; generated "
                     f"{t['completion_tokens']} tok @ {t.get('gen_tokens_per_s')} tok/s)")
    if t.get("retries"):
        parts.append(f"repair retries {t['retries']}")
    parts.append(f"total {t.get('total_s', 0):.1f}s | best score {t.get('best_score')}")
    if "agent_decision_s" in t:
        parts.append(f"with agent {t['total_with_agent_s']:.1f}s (decision phase {t['agent_decision_s']:.1f}s)")
    lines.append("Timing: " + " | ".join(parts))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--index-dir", type=Path, default=None)
    ap.add_argument("--question", "-q", default=None)
    ap.add_argument("--k", type=int, default=None, help="passages to retrieve (default: retrieval.top_k)")
    ap.add_argument("--mode", choices=RETRIEVAL_MODES, default=None,
                    help="retrieval mode (default: retrieval.mode from config.yaml)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--no-llm", action="store_true", help="retrieval only; Ollama is not used")
    ap.add_argument("--no-agent", action="store_true",
                    help="the plain RAG pipeline: no decision step, no conversation memory")
    ap.add_argument("--trace", action="store_true", help="show the agent's Reason -> Act -> Observe cycle")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    s = load_settings(args.config)
    apply_offline_mode(s.embedding.offline)
    logging.basicConfig(level=logging.WARNING)
    quiet_noisy_loggers()
    try:
        stack = build_retrieval(s, args.index_dir or s.paths.vector_db_dir, args.mode)
        if args.k:
            stack.set_top_k(args.k)
        load_s = stack.warmup()
    except (IndexNotReadyError, RerankerUnavailableError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2
    retriever = stack.retriever
    if not args.json:
        print(f"(retrieval mode: {stack.mode}; score = {stack.score_unit}; models ready in {load_s:.1f}s)")

    pipeline = None
    session: AgentSession | None = None
    if not args.no_llm:
        llm = OllamaClient.from_settings(s)
        problem = llm.check()
        if problem:
            print(f"ERROR: {problem}\n(use --no-llm for retrieval only)")
            return 3
        if args.no_agent:
            pipeline = RAGPipeline.from_settings(retriever, llm, s)
        else:
            session = AgentSession.from_settings(s, retriever, stack.chunks_by_id, llm)
            pipeline = session.pipeline
            if args.k:
                try:
                    session.set_top_k(args.k)
                except ValueError as exc:
                    print(f"ERROR: {exc}")
                    return 2
    if args.trace and session is None and not args.json:
        print("(--trace has no effect with --no-agent or --no-llm)")

    def handle(question: str) -> None:
        if pipeline is None:
            t0 = time.perf_counter()
            results = retriever.retrieve(question)
            dt = time.perf_counter() - t0
            if args.json:
                print(json.dumps({"question": question, "retrieval_seconds": round(dt, 3),
                                  "mode": stack.mode, "score_unit": stack.score_unit,
                                  "results": [{"rank": r.rank, "score": round(r.score, 4), **origin(r),
                                               "chunk_id": r.chunk.chunk_id, "title": r.chunk.title,
                                               "filename": r.chunk.filename,
                                               "location": r.chunk.location(), "text": r.chunk.text}
                                              for r in results]}, ensure_ascii=False, indent=2))
            else:
                print(f"\nQ: {question}   (retrieval {dt * 1000:.0f} ms)")
                print(format_results(results, s.answering.excerpt_chars))
            return
        if session is not None:
            if not args.json:
                print("\n(agent: first search, one decision, then the answer; about 40-60 seconds on CPU...)")
            outcome = session.ask(question)
            if args.json:
                print(json.dumps({**outcome.result.to_dict(), "agent": trace_to_dict(outcome.run, outcome.asked_as)},
                                 ensure_ascii=False, indent=2))
            else:
                if args.trace:
                    print("\n" + format_trace(outcome.run))
                print(format_answer(outcome.result, outcome.asked_as))
                print(summary_line(outcome.run))
            return
        if not args.json:
            print("\n(generating on CPU; this takes about 30-45 seconds...)")
        res = pipeline.ask(question)
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2) if args.json
              else format_answer(res))

    if args.question:
        handle(args.question)
        return 0
    print("Ask a question (empty line or 'exit' to quit"
          + ("; '/reset' clears the conversation memory)." if session is not None else ")."))
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        if q.lower() == "/reset":
            if session is not None:
                session.reset()
            print("(conversation memory cleared)" if session is not None
                  else "(no conversation memory without the agent)")
            continue
        handle(q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
