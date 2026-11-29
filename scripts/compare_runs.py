"""Paired comparison of two end-to-end runs (phase 5d). Reads JSONL files; no Ollama, no models.

  python scripts/compare_runs.py --base baseline_eval_v1r --new e2e_hybrid_rerank
  python scripts/compare_runs.py --base baseline_eval_v1r --new e2e_hybrid_rerank --control e2e_vector_rerun

--control is a SECOND run of the baseline retrieval mode. Comparing it with --base shows how much the
results move from one run to the next even though nothing changed (LLM noise): flips of that size
between --base and --new are not evidence of an effect.

Writes <out-dir>/<new>_vs_<base>.md: every question whose outcome changed, for your manual review.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sia.evaluation.baseline import load_done                                    # noqa: E402
from sia.evaluation.compare import (evaluate_criteria, paired_summary,           # noqa: E402
                                    review_markdown)


def show_flips(label: str, d: dict) -> None:
    print(f"  {label:34s} baseline {d['base']:3d}/{d['n']} -> new {d['new']:3d}/{d['n']} | "
          f"gained {len(d['gained']):2d}, lost {len(d['lost']):2d} (sign test p={d['p']:.2f})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="run name, e.g. baseline_eval_v1r")
    ap.add_argument("--new", required=True, help="run name of the run to judge")
    ap.add_argument("--control", default=None, help="a repeat of the base configuration (noise floor)")
    ap.add_argument("--dir", type=Path, default=ROOT / "eval" / "results")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    def load(name: str) -> dict:
        path = args.dir / f"{name}.jsonl"
        rows = load_done(path)
        if not rows:
            raise SystemExit(f"ERROR: no results in {path}")
        return rows

    base, new = load(args.base), load(args.new)
    summary = paired_summary(base, new)
    modes = {name: sorted({r.get("retrieval_mode", "vector") for r in rows.values()})
             for name, rows in ((args.base, base), (args.new, new))}
    print(f"Base: {args.base} (retrieval mode {modes[args.base]}) | New: {args.new} "
          f"(retrieval mode {modes[args.new]})")
    print(f"Questions in both runs: {summary['n_common']}"
          + (f" | only in base: {len(summary['only_in_base'])}" if summary["only_in_base"] else "")
          + (f" | only in new: {len(summary['only_in_new'])}" if summary["only_in_new"] else ""))
    if summary["only_in_base"] or summary["only_in_new"]:
        print("  WARNING: the runs do not cover the same questions; only the common ones are compared.")

    print("\nPAIRED CHANGES (gained = worse in base, better in new)")
    show_flips("unanswerable correctly refused", summary["unanswerable_refused"])
    show_flips("answerable answered with text", summary["answerable_answered_with_text"])
    show_flips("answerable: gold chunk in prompt", summary["answerable_gold_in_prompt"])
    for key in ("base", "new"):
        c = summary[f"{key}_cited_gold"]
        print(f"  {key + ' answers citing gold':34s} {c['cited']}/{c['answered']}"
              + (f" ({c['rate']:.0%})" if c["answered"] else "")
              + f" | mean total time {summary[f'{key}_mean_total_s']:.1f} s")

    if args.control:
        ctrl = load(args.control)
        noise = paired_summary(base, ctrl)
        print(f"\nNOISE FLOOR: {args.base} vs {args.control} (same configuration, run twice)")
        show_flips("unanswerable correctly refused", noise["unanswerable_refused"])
        show_flips("answerable answered with text", noise["answerable_answered_with_text"])
        show_flips("answerable: gold chunk in prompt", noise["answerable_gold_in_prompt"])
        print("  Flips of this size between identical configurations are noise, not an effect.")

    print("\nPRE-REGISTERED CRITERIA, phase 5d (informational)")
    for key, (passed, text) in evaluate_criteria(summary).items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {key} {text}")

    out_dir = args.out_dir or args.dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.new}_vs_{args.base}.md"
    out.write_text(review_markdown(args.base, args.new, base, new, summary), encoding="utf-8")
    print(f"\nReview sheet (every question whose outcome changed): {out}")
    print("Answer correctness is judged by you, as in phase 4; no automatic score replaces it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
