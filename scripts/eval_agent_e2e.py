"""End-to-end evaluation of the agent (phase 6e): the plain pipeline vs the agent (S1) on the same questions.

The PLAIN arm is the existing, unchanged scripts/eval_baseline.py, run first with the current config:

  python scripts/eval_baseline.py --name e2e_plain                       # 80 questions, about 45 minutes

Then the AGENT arm (this script; resumable: every question is appended to a JSONL file) and the follow-up
scenarios (8 pairs, each asked with the conversation memory and after /reset):

  python scripts/eval_agent_e2e.py                                       # both phases
  python scripts/eval_agent_e2e.py --phase questions                     # only the 80 questions (about 70 minutes)
  python scripts/eval_agent_e2e.py --phase followups                     # only the 8 scenarios (about 20 minutes)
  python scripts/eval_agent_e2e.py --limit 3                             # quick smoke run
  python scripts/eval_agent_e2e.py --report-only                         # rebuild the report from the JSONL files

Do not repeat a question back to back: Ollama reuses its cache for an identical prompt and the time is not
representative. The decision rule (H1-H4) is fixed in src/sia/evaluation/agent_e2e.py (E2E_CRITERIA) and was
approved before any result existed. Needs Ollama running. The agent must be configured as S1 (checked).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sia.agent.session import AgentSession                                                      # noqa: E402
from sia.config import load_settings                                                            # noqa: E402
from sia.evaluation.agent_e2e import (build_row, compare, evaluate_hypotheses, format_report,   # noqa: E402
                                      pair_rows, review_markdown, run_followup_scenario,
                                      summarize_followups_e2e)
from sia.evaluation.agent_spike import S1_CRITERIA, load_followups                              # noqa: E402
from sia.evaluation.baseline import format_summary, load_done, select_questions, summarize      # noqa: E402
from sia.evaluation.dataset import load_questions                                               # noqa: E402
from sia.llm.ollama_client import OllamaClient                                                  # noqa: E402
from sia.retrieval.factory import build_retrieval                                               # noqa: E402
from sia.retrieval.reranker import RerankerUnavailableError                                     # noqa: E402
from sia.retrieval.vector_retriever import IndexNotReadyError                                   # noqa: E402
from sia.runtime import apply_offline_mode, quiet_noisy_loggers                                 # noqa: E402


def memory_info() -> dict:
    """Resident memory (MB) of this process and of all processes whose name starts with 'ollama'."""
    try:
        import psutil
        own = round(psutil.Process().memory_info().rss / 1e6, 1)
        oll = 0.0
        for p in psutil.process_iter(["name", "memory_info"]):
            if (p.info.get("name") or "").lower().startswith("ollama") and p.info.get("memory_info"):
                oll += p.info["memory_info"].rss
        return {"python_rss_mb": own, "ollama_rss_mb": round(oll / 1e6, 1)}
    except Exception:                                   # psutil missing or access denied: the figure is optional
        return {}


def read_jsonl_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_reports(selected: list[dict], plain: dict, agent: dict, fu_rows: list[dict], out_dir: Path,
                  name: str, setup: dict) -> None:
    order = [q["id"] for q in selected]
    plain_rows = [plain[i] for i in order if i in plain]
    agent_rows = [agent[i] for i in order if i in agent]
    pairs = pair_rows({r["id"]: r for r in plain_rows}, {r["id"]: r for r in agent_rows})
    cmp = compare(pairs)
    hyp = evaluate_hypotheses(cmp)
    fsum = summarize_followups_e2e(fu_rows) if fu_rows else None
    text = format_report(cmp, hyp, fsum, setup)
    arms = ""
    if plain_rows:
        arms += "\n--- plain arm (eval_baseline) ---\n" + format_summary(summarize(plain_rows))
    if agent_rows:
        arms += "\n--- agent arm ---\n" + format_summary(summarize(agent_rows))
    (out_dir / f"{name}_summary.json").write_text(
        json.dumps({"setup": setup, "comparison": cmp, "hypotheses": hyp, "followups": fsum,
                    "plain": summarize(plain_rows) if plain_rows else None,
                    "agent": summarize(agent_rows) if agent_rows else None}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{name}_review.md").write_text(review_markdown(pairs, fsum, text + "\n" + arms), encoding="utf-8")
    print("\n" + text)
    print(f"\nFiles: {out_dir / (name + '_summary.json')}, {out_dir / (name + '_review.md')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--index-dir", type=Path, default=None)
    ap.add_argument("--questions-dir", type=Path, default=ROOT / "eval" / "questions")
    ap.add_argument("--followups", type=Path, default=ROOT / "eval" / "followups_e2e.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "eval" / "results")
    ap.add_argument("--name", default="e2e_agent", help="result file prefix of the agent arm")
    ap.add_argument("--plain-name", default="e2e_plain", help="result file prefix of the plain arm (eval_baseline.py --name)")
    ap.add_argument("--n-answerable", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="only the first N selected questions")
    ap.add_argument("--phase", choices=("questions", "followups", "both"), default="both")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / f"{args.name}.jsonl"
    fu_jsonl = args.out_dir / f"{args.name}_followups.jsonl"
    selected = select_questions(load_questions(args.questions_dir), args.n_answerable, args.seed)
    if args.limit:
        selected = selected[: args.limit]
    plain = load_done(args.out_dir / f"{args.plain_name}.jsonl")
    if not plain:
        print(f"NOTE: no plain-arm results ({args.plain_name}.jsonl): run scripts/eval_baseline.py --name {args.plain_name} first.")
    agent = load_done(jsonl)

    if args.report_only:
        if not agent and not read_jsonl_rows(fu_jsonl):
            print("No results yet.")
            return 1
        write_reports(selected, plain, agent, read_jsonl_rows(fu_jsonl), args.out_dir, args.name, {"report_only": True})
        return 0

    # ---------------------------------------------------------------- setup
    s = load_settings(args.config)
    a = s.agent
    if a.max_steps != S1_CRITERIA["S1_max_steps"] or a.max_total_s != S1_CRITERIA["S1_max_total_s"]:
        print(f"ERROR: the agent must be configured as S1 (agent.max_steps=1, agent.max_total_s=45); "
              f"config.yaml has max_steps={a.max_steps}, max_total_s={a.max_total_s}.")
        return 2
    apply_offline_mode(s.embedding.offline)
    logging.basicConfig(level=logging.WARNING)
    quiet_noisy_loggers()
    try:
        stack = build_retrieval(s, args.index_dir or s.paths.vector_db_dir)
        stack.warmup()
    except (IndexNotReadyError, RerankerUnavailableError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2
    retriever, chunks_by_id = stack.retriever, stack.chunks_by_id
    llm = OllamaClient.from_settings(s)
    problem = llm.check()
    if problem:
        print(f"ERROR: {problem}")
        return 3

    def make_session() -> AgentSession:
        return AgentSession.from_settings(s, retriever, chunks_by_id, llm)

    session = make_session()
    mode, pv = stack.mode, session.pipeline.prompt_version
    earlier = {(r.get("retrieval_mode"), r.get("prompt_version")) for r in agent.values()}
    if earlier and earlier != {(mode, pv)}:
        print(f"ERROR: {jsonl.name} already holds rows made with {sorted(map(str, earlier))}, this run uses {(mode, pv)}. Use another --name.")
        return 2
    print(f"Agent arm: {len(selected)} questions (seed {args.seed}), retrieval mode={mode}, prompt v{pv}; "
          f"{len(agent)} rows already done; plain arm rows available: {len(plain)}")

    # ---------------------------------------------------------------- phase 1: the questions
    errors_in_a_row = 0
    if args.phase in ("questions", "both"):
        todo = [q for q in selected if q["id"] not in agent]
        print(f"{len(todo)} questions to do (about 55 s each on this CPU)")
        try:
            for i, q in enumerate(todo, start=1):
                session.reset()                                           # every question starts with an empty memory
                first_search_ids = [r.chunk.chunk_id for r in retriever.retrieve(q["question"])]
                outcome = session.ask(q["question"])
                row = build_row(q, outcome, chunks_by_id=chunks_by_id, first_search_ids=first_search_ids,
                                mode=mode, prompt_version=pv)
                with jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                agent[q["id"]] = row
                t = row["timings"]
                print(f"[{i}/{len(todo)}] {q['id']:9s} {row['status']:22s} {t.get('total_with_agent_s', 0):5.1f}s "
                      f"agent={row['agent']['stop_reason']:10s} evidence_same={row['agent']['evidence_same']!s:5s} "
                      f"{q['question'][:48]!r}")
                errors_in_a_row = errors_in_a_row + 1 if row["status"] == "error" else 0
                if errors_in_a_row >= 3:
                    print(f"\nStopping: 3 errors in a row ({row['reason']}). Fix the problem and re-run to resume.")
                    break
        except KeyboardInterrupt:
            print("\nInterrupted: results so far are saved; re-run to continue.")

    # ---------------------------------------------------------------- phase 2: the follow-up scenarios
    fu_done = load_done(fu_jsonl)
    if args.phase in ("followups", "both") and errors_in_a_row < 3:
        by_id = {q["id"]: q for q in load_questions(args.questions_dir)}
        pairs = load_followups(args.followups, by_id)
        todo_pairs = [p for p in pairs if not all(f"{p['id']}:{c}" in fu_done for c in ("first", "memory", "reset"))]
        print(f"\n{len(todo_pairs)} follow-up scenarios to do (3 answers each: turn 1, follow-up with memory, follow-up after reset)")
        try:
            for i, p in enumerate(todo_pairs, start=1):
                rows = run_followup_scenario(make_session, p, chunks_by_id)
                with fu_jsonl.open("a", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        fu_done[r["id"]] = r
                m, r0 = rows[1], rows[2]
                print(f"[{i}/{len(todo_pairs)}] {p['id']}  memory: {m['status']:20s} gold cited={m['cited_gold']}  | "
                      f"reset: {r0['status']:20s} gold cited={r0['cited_gold']}  | searched as {m['asked_as'][:50]!r}")
        except KeyboardInterrupt:
            print("\nInterrupted: finished scenarios are saved; re-run to continue.")

    write_reports(selected, plain, agent, list(fu_done.values()), args.out_dir, args.name,
                  {"profile": "s1", "model": s.llm.model, "retrieval_mode": mode, "prompt_version": pv,
                   "agent": vars(a), **memory_info()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
