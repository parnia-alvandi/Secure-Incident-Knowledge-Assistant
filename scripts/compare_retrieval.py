"""Compare the four retrieval modes side by side on example questions (retrieval only, no LLM).

  python scripts/compare_retrieval.py                          # 3 questions chosen by a fixed rule
  python scripts/compare_retrieval.py --ids N61-03 DDO-08      # evaluation questions by id
  python scripts/compare_retrieval.py -q "How should a web server be isolated?" -q "..."
  python scripts/compare_retrieval.py --top 5 --out docs/retrieval_cases.md

For every question it prints and saves the top results of: vector, BM25, hybrid (RRF) and hybrid +
cross-encoder re-ranking. For evaluation questions the passage that holds the evidence quote is
marked with a check mark and its rank in each mode is shown.

Without --ids / -q the script picks 3 questions from the DEV half of the evaluation set with a rule
that is fixed in sia/evaluation/retrieval_compare.py (hybrid rescue, re-ranking gain, re-ranking
loss); it needs about 2-3 minutes because it runs every dev question through all four modes.
Needs the index (scripts/build_index.py) and the cached models; Ollama is NOT needed.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sia.answering.excerpts import best_excerpt                               # noqa: E402
from sia.config import load_settings                                          # noqa: E402
from sia.evaluation.dataset import load_questions                             # noqa: E402
from sia.evaluation.retrieval_compare import (CATEGORIES, MODES, CaseResult, Hit,   # noqa: E402
                                              first_gold_rank, render_report, select_cases)
from sia.evaluation.retrieval_eval import build_items, split_indices          # noqa: E402
from sia.retrieval.factory import build_retrieval                             # noqa: E402
from sia.retrieval.reranker import RerankerUnavailableError                   # noqa: E402
from sia.retrieval.vector_retriever import IndexNotReadyError                 # noqa: E402
from sia.runtime import apply_offline_mode, quiet_noisy_loggers               # noqa: E402

K = 10                  # depth used for gold ranks
SNIPPET_CHARS = 220


def run_all(question: str, vector, bm25, hybrid, rerank) -> dict[str, list]:
    """The same question through the four modes; every list is the top K."""
    return {"vector": vector.retrieve(question, k=K), "bm25": bm25.retrieve(question, k=K),
            "hybrid": hybrid.retrieve(question, k=K), "hybrid_rerank": rerank.retrieve(question, k=K)}


def make_case(qid: str, question: str, results: dict[str, list], doc: str | None = None,
              gold: frozenset[str] = frozenset(), category: str | None = None) -> CaseResult:
    case = CaseResult(qid, question, doc, gold, category=category)
    for mode in MODES:
        res = results[mode]
        case.gold_rank[mode] = first_gold_rank([r.chunk.chunk_id for r in res], gold) if gold else None
        case.hits[mode] = [Hit(r.rank, r.chunk.chunk_id, r.chunk.title, r.chunk.location(), r.score,
                               best_excerpt(r.chunk.text, question, SNIPPET_CHARS),
                               r.chunk.chunk_id in gold) for r in res]
    return case


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--index-dir", type=Path, default=None)
    ap.add_argument("--questions-dir", type=Path, default=ROOT / "eval" / "questions")
    ap.add_argument("--ids", nargs="+", default=None, help="evaluation question ids (e.g. N61-03)")
    ap.add_argument("--question", "-q", action="append", default=None, help="free question (repeatable)")
    ap.add_argument("--top", type=int, default=5, help="results shown per mode")
    ap.add_argument("--seed", type=int, default=0, help="dev/test split seed (as in eval_retrieval.py)")
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "retrieval_cases.md")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    s = load_settings(args.config)
    apply_offline_mode(s.embedding.offline and not args.allow_download)
    logging.basicConfig(level=logging.WARNING)
    quiet_noisy_loggers()
    index_dir = args.index_dir or s.paths.vector_db_dir
    if not index_dir.is_absolute():
        index_dir = ROOT / index_dir
    try:
        stack = build_retrieval(s, index_dir, "hybrid_rerank")   # one embedding model, one cross-encoder
        load_s = stack.warmup()
    except (IndexNotReadyError, RerankerUnavailableError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2
    rerank = stack.retriever
    hybrid = rerank.base
    vector, bm25 = hybrid.vector, hybrid.bm25
    print(f"Models ready in {load_s:.1f}s. Depth K={K}; shown per mode: {args.top}.")

    cases: list[CaseResult] = []
    missing: list[str] = []
    header = ""
    if args.question:
        for n, q in enumerate(args.question, start=1):
            cases.append(make_case(f"Q{n}", q, run_all(q, vector, bm25, hybrid, rerank)))
        header = "Free questions: there is no gold passage, so judge the lists by reading them."
    else:
        items, _ = build_items(load_questions(args.questions_dir), stack.chunks_by_id)
        if not items:
            print("ERROR: no evaluable questions (check --questions-dir)")
            return 2
        by_id = {it.id: it for it in items}
        results: dict[str, dict[str, list]] = {}
        if args.ids:
            unknown = [i for i in args.ids if i not in by_id]
            if unknown:
                print(f"ERROR: unknown or not evaluable question id(s): {unknown}")
                return 2
            for qid in args.ids:
                results[qid] = run_all(by_id[qid].question, vector, bm25, hybrid, rerank)
            chosen = {qid: None for qid in args.ids}
            header = "Questions chosen by id."
        else:
            dev_idx, _test = split_indices(items, args.seed)
            print(f"Running {len(dev_idx)} dev questions through all four modes (about 2-3 min)...")
            ranks: dict[str, dict[str, int | None]] = {}
            for n, i in enumerate(dev_idx, start=1):
                it = items[i]
                results[it.id] = run_all(it.question, vector, bm25, hybrid, rerank)
                ranks[it.id] = {m: first_gold_rank([r.chunk.chunk_id for r in results[it.id][m]], it.gold)
                                for m in MODES}
                if n % 25 == 0:
                    print(f"  {n}/{len(dev_idx)}")
            picked = select_cases(ranks, K)
            missing = [c for c in CATEGORIES if picked[c] is None]
            chosen = {qid: cat for cat, qid in picked.items() if qid}
            header = (f"Cases chosen by a fixed rule from the dev half ({len(dev_idx)} questions, "
                      f"split seed {args.seed}); see `sia/evaluation/retrieval_compare.py`.")
        for qid, cat in chosen.items():
            it = by_id[qid]
            cases.append(make_case(qid, it.question, results[qid], it.doc, it.gold, cat))

    report = render_report(cases, args.top, K, missing, header)
    print("\n" + report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"Saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
