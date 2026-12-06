"""Agent spike: the DECISION phase of the bounded ReAct agent with the real LLM.
Resumable: every question is appended to a JSONL file, so Ctrl+C is safe and re-running continues.

  python scripts/spike_agent.py                       # S1: probes + 20 questions (seed 9) + 4 follow-ups
  python scripts/spike_agent.py --limit 3             # quick smoke run
  python scripts/spike_agent.py --report-only         # rebuild summary and review sheet from the JSONL
  python scripts/spike_agent.py --profile react3 --report-only --name spike_agent_r2
                                                      # re-read the round 1-2 results with their own criteria

Profiles (criteria fixed in src/sia/evaluation/agent_spike.py before any result existed):
  s1      ONE model decision (search_documents / finish), compact JSON. Criteria S1_CRITERIA. Needs
          agent.max_steps: 1 and agent.max_total_s: 45 in config.yaml (checked: the criteria were
          registered for exactly that configuration).
  react3  the free 3-step loop of rounds 1-2 (criteria CRITERIA). Only for reading old results.
The final answer is NOT generated here (phase 6e). Needs Ollama running.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sia.agent.loop import AgentLoop, STOP_LLM_ERROR, limits_from_settings, build_decision_client   # noqa: E402
from sia.agent.tools import ToolBox                                                                   # noqa: E402
from sia.config import load_settings                                                                  # noqa: E402
from sia.evaluation.agent_spike import (S1_CRITERIA, SCHEMA_PROBE_QUESTIONS, evaluate_gates,         # noqa: E402
                                        evaluate_gates_s1, followup_exclude_ids,
                                        format_summary, load_followups, reload_probe, review_markdown,
                                        run_followup, run_main, run_schema_probe, select_spike_questions,
                                        summarize, summarize_followups)
from sia.evaluation.baseline import load_done, select_questions                                       # noqa: E402
from sia.evaluation.dataset import load_questions                                                     # noqa: E402
from sia.llm.ollama_client import LLMError, OllamaClient                                              # noqa: E402
from sia.retrieval.factory import build_retrieval                                                     # noqa: E402
from sia.retrieval.reranker import RerankerUnavailableError                                           # noqa: E402
from sia.retrieval.vector_retriever import IndexNotReadyError                                         # noqa: E402
from sia.runtime import apply_offline_mode, quiet_noisy_loggers                                       # noqa: E402


def python_rss_mb() -> float | None:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1e6, 1)
    except Exception:                                   # psutil missing: the figure is optional
        return None


def write_reports(rows: list[dict], probes: dict, out_dir: Path, name: str, setup: dict,
                  profile: str = "s1") -> None:
    main = [r for r in rows if r.get("run") == "main"]
    follow = [r for r in rows if r.get("run") == "followup"]
    summary = summarize(main)
    gates = evaluate_gates_s1(summary) if profile == "s1" else evaluate_gates(summary)
    fsum = summarize_followups(follow) if follow else None
    text = format_summary(summary, gates, fsum, probes)
    rss = setup.get("python_rss_mb")
    if rss is not None:
        text += f"\n[info] Python process memory at the end: {rss} MB (Ollama's own memory is not included)"
    (out_dir / f"{name}_summary.json").write_text(
        json.dumps({"setup": setup, "summary": summary, "gates": gates, "followups": fsum, "probes": probes},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{name}_review.md").write_text(review_markdown(main, follow, text), encoding="utf-8")
    print("\n" + text)
    print(f"\nFiles: {out_dir / (name + '_summary.json')}, {out_dir / (name + '_review.md')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--index-dir", type=Path, default=None)
    ap.add_argument("--questions-dir", type=Path, default=ROOT / "eval" / "questions")
    ap.add_argument("--followups", type=Path, default=ROOT / "eval" / "spike_followups.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "eval" / "results")
    ap.add_argument("--profile", choices=("s1", "react3"), default="s1")
    ap.add_argument("--name", default=None, help="default: spike_s1 (profile s1) or spike_agent (react3)")
    ap.add_argument("--seed", type=int, default=None, help="default: 9 (s1) or 7 (react3)")
    ap.add_argument("--n-answerable", type=int, default=14)
    ap.add_argument("--n-unanswerable", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="only the first N selected questions")
    ap.add_argument("--exclude-from", nargs="*", default=None, metavar="NAME",
                    help="earlier spike result names whose questions must not be used again "
                         "(default for s1: spike_agent spike_agent_r2)")
    ap.add_argument("--schema-form", choices=("auto", "anyof", "flat"), default="auto",
                    help="auto: probe anyOf on 3 questions and fall back to flat if the server cannot apply it")
    ap.add_argument("--skip-probes", action="store_true", help="skip the G0 reload probe (and the schema probe in auto mode)")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.name is None:
        args.name = "spike_s1" if args.profile == "s1" else "spike_agent"
    if args.seed is None:
        args.seed = 9 if args.profile == "s1" else 7
    if args.exclude_from is None:
        args.exclude_from = ["spike_agent", "spike_agent_r2"] if args.profile == "s1" else []
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.out_dir / f"{args.name}.jsonl"
    probes_path = args.out_dir / f"{args.name}_probes.json"
    probes = json.loads(probes_path.read_text(encoding="utf-8")) if probes_path.is_file() else {}
    done = load_done(jsonl)

    if args.report_only:
        if not done:
            print("No results yet.")
            return 1
        write_reports(list(done.values()), probes, args.out_dir, args.name, {"report_only": True}, args.profile)
        return 0

    # ---------------------------------------------------------------- setup
    s = load_settings(args.config)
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
    decision = build_decision_client(s)
    toolbox = ToolBox(retriever, chunks_by_id, limits_from_settings(s))
    a = s.agent
    if args.profile == "s1" and (a.max_steps != S1_CRITERIA["S1_max_steps"]
                                 or a.max_total_s != S1_CRITERIA["S1_max_total_s"]):
        print(f"ERROR: profile s1 was registered for agent.max_steps={int(S1_CRITERIA['S1_max_steps'])} and "
              f"agent.max_total_s={S1_CRITERIA['S1_max_total_s']:.0f}; config.yaml has max_steps={a.max_steps}, "
              f"max_total_s={a.max_total_s}. Set them in the agent: section (see config.yaml of phase6c4.zip).")
        return 2

    def make_loop(form: str) -> AgentLoop:
        return AgentLoop(decision, toolbox, max_steps=a.max_steps, max_total_s=a.max_total_s,
                         top_k=s.retrieval.top_k, num_ctx=s.llm.num_ctx, decision_tokens=a.decision_tokens,
                         schema_form=form)

    # ---------------------------------------------------------------- questions
    all_q = load_questions(args.questions_dir)
    by_id = {q["id"]: q for q in all_q}
    pairs = load_followups(args.followups, by_id) if args.followups.is_file() else []
    if not pairs:
        print(f"WARNING: no follow-up pairs ({args.followups}); G6 cannot be judged.")
    prior: set[str] = set()
    for other in args.exclude_from:
        prior |= set(load_done(args.out_dir / f"{other}.jsonl"))
    e2e_ids = {q["id"] for q in select_questions(all_q, 40, 42)}              # the 80-question e2e set
    selected = select_spike_questions(
        all_q, exclude_ids=e2e_ids | followup_exclude_ids(pairs) | prior, exclude_unanswerable_ids=prior,
        n_answerable=args.n_answerable, n_unanswerable=args.n_unanswerable, seed=args.seed)
    if args.limit:
        selected = selected[: args.limit]
    print(f"Selected {len(selected)} questions (seed {args.seed}; the 6 unanswerable ones come from the e2e set: "
          f"known leakage) + {len(pairs)} follow-up pairs; {len(done)} rows already done")

    # ---------------------------------------------------------------- probes (G0)
    try:
        if not args.skip_probes and "reload" not in probes:
            print("G0 reload probe ...")
            probes["reload"] = reload_probe(llm, decision)
            print(f"  {probes['reload']}")
        form = args.schema_form
        if form == "auto":
            if "schema" in probes:
                form = probes["schema"]["form_used"]
            elif args.skip_probes:
                form = "anyof"
            else:
                print(f"G0 schema probe (anyOf) on {SCHEMA_PROBE_QUESTIONS} questions ...")
                res = run_schema_probe(make_loop("anyof"), selected[:SCHEMA_PROBE_QUESTIONS])
                form = "anyof" if res["ok"] else "flat"
                probes["schema"] = {"form_requested": "auto", "anyof": res, "form_used": form}
                print(f"  anyOf: valid {res['valid']}/{res['decisions']}, errors {res['llm_errors']} {res['errors']}, "
                      f"budget timeouts {res['timeouts']} -> using '{form}'")
                if form == "flat":
                    flat = run_schema_probe(make_loop("flat"), selected[:SCHEMA_PROBE_QUESTIONS])
                    probes["schema"]["flat"] = flat
                    print(f"  flat: valid {flat['valid']}/{flat['decisions']}, errors {flat['llm_errors']} {flat['errors']}, "
                          f"budget timeouts {flat['timeouts']}")
        else:
            probes.setdefault("schema", {"form_requested": form, "form_used": form})
        probes_path.write_text(json.dumps(probes, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.skip_probes:
            decision.generate("You are a test.", "Reply with the single word OK.")     # load the model; not measured
    except LLMError as exc:
        print(f"ERROR: the language model failed during the probes: {exc}")
        return 3

    earlier = {r.get("schema_form") for r in done.values()}
    if earlier and earlier != {form}:
        print(f"ERROR: {jsonl.name} already holds rows made with schema form {sorted(map(str, earlier))}, "
              f"this run uses '{form}'. Use another --name.")
        return 2
    loop = make_loop(form)
    print(f"Decision phase: schema form '{form}', max_steps={a.max_steps}, max_total_s={a.max_total_s}, "
          f"decision_tokens={a.decision_tokens}; results -> {jsonl.name}")

    # ---------------------------------------------------------------- main run
    jobs = [("main", q["id"], q) for q in selected] + [("followup", p["id"], p) for p in pairs]
    todo = [j for j in jobs if j[1] not in done]
    llm_errors_in_a_row = 0
    try:
        for i, (kind, row_id, item) in enumerate(todo, start=1):
            row = (run_main(loop, retriever, chunks_by_id, item) if kind == "main"
                   else run_followup(loop, retriever, chunks_by_id, item))
            row["schema_form"] = form
            with jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[row_id] = row
            print(f"[{i}/{len(todo)}] {row_id:9s} {row['stop_reason']:18s} {row['decision_s']:5.1f}s "
                  f"steps={row['model_steps']} actions={row['actions']}  {row['question'][:50]!r}")
            llm_errors_in_a_row = llm_errors_in_a_row + 1 if row["stop_reason"] == STOP_LLM_ERROR else 0
            if llm_errors_in_a_row >= 3:
                print("\nStopping: 3 language-model errors in a row. Fix the problem and re-run to resume.")
                break
    except KeyboardInterrupt:
        print("\nInterrupted: results so far are saved; re-run to continue.")

    rows = [done[j[1]] for j in jobs if j[1] in done]
    write_reports(rows, probes, args.out_dir, args.name,
                  {"profile": args.profile, "schema_form": form, "seed": args.seed, "model": s.llm.model,
                   "agent": vars(a), "retrieval_mode": stack.mode, "python_rss_mb": python_rss_mb()},
                  args.profile)
    return 0


if __name__ == "__main__":
    sys.exit(main())
