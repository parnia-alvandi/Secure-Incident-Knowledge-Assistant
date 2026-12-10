"""Run the Task 4 test set through the real assistant (scripts/ask.py) and write a review file.

Each question is asked in a fresh process:  python scripts/ask.py --question "..." --json
(so every question starts with an empty session memory, like the evaluation of phase 6e).

The script only RECORDS what the assistant returned. It computes two mechanical checks
(status, and whether the expected document is among the returned sources;
this includes passages that were retrieved but not cited, so it is a retrieval check, not a citation check); the correctness of the answer
TEXT is judged by hand in the "your verdict" column. No score is invented.

Usage (from the project root, venv active, Ollama running):
    python scripts/run_task4_tests.py                 # agent on (default of ask.py)
    python scripts/run_task4_tests.py --no-agent      # plain phase-5 pipeline, for comparison
    python scripts/run_task4_tests.py --limit 2       # quick check

Resumable: answers already in the .jsonl are not asked again (delete the file to start over).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TEST_SET = ROOT / "eval" / "task4_test_set.json"
RESULTS = ROOT / "eval" / "results"
PER_QUESTION_TIMEOUT_S = 600


def find_key(obj: Any, key: str) -> Any:
    """First value of `key` anywhere in a nested JSON object (top level first)."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = find_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_key(value, key)
            if found is not None:
                return found
    return None


def collect_sources(obj: Any) -> list[dict]:
    """All dicts that look like a source entry (they carry a 'filename')."""
    out: list[dict] = []
    if isinstance(obj, dict):
        if "filename" in obj:
            out.append(obj)
        else:
            for value in obj.values():
                out.extend(collect_sources(value))
    elif isinstance(obj, list):
        for value in obj:
            out.extend(collect_sources(value))
    return out


def parse_json_output(stdout: str) -> dict | None:
    """ask.py --json prints one JSON object; tolerate extra lines around it."""
    text = stdout.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return None
    return None


def ask(question: str, no_agent: bool) -> dict:
    cmd = [sys.executable, str(ROOT / "scripts" / "ask.py"), "--question", question, "--json"]
    if no_agent:
        cmd.append("--no-agent")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    started = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=PER_QUESTION_TIMEOUT_S, env=env)
    except subprocess.TimeoutExpired:
        return {"run_error": f"timeout after {PER_QUESTION_TIMEOUT_S} s",
                "wall_s": round(time.perf_counter() - started, 1)}
    wall = round(time.perf_counter() - started, 1)
    data = parse_json_output(proc.stdout)
    if proc.returncode != 0 or data is None:
        return {"run_error": f"exit code {proc.returncode}; JSON parsed: {data is not None}",
                "stderr_tail": proc.stderr[-1500:], "stdout_tail": proc.stdout[-1500:], "wall_s": wall}
    return {"raw": data, "wall_s": wall}


def summarize(item: dict, result: dict) -> dict:
    row = {"id": item["id"], "answerable": item["answerable"], "question": item["question"],
           "expected": item["expected"], "gold_doc": item["gold_doc"], "wall_s": result.get("wall_s")}
    if "run_error" in result:
        row.update(status="run_error", answer="", sources=[], cites_gold_doc=False,
                   agent_stop=None, error=result["run_error"],
                   stderr_tail=result.get("stderr_tail", ""))
        return row
    raw = result["raw"]
    sources = collect_sources(raw)
    files = [s.get("filename") for s in sources]
    row.update(
        status=str(find_key(raw, "status") or "unknown").strip().lower().replace(" ", "_"),
        answer=str(find_key(raw, "answer") or ""),
        sources=[{"title": s.get("title"), "filename": s.get("filename"),
                  "location": s.get("location"), "excerpt": s.get("excerpt")} for s in sources],
        cites_gold_doc=bool(item["gold_doc"]) and item["gold_doc"] in files,
        agent_stop=find_key(raw, "stop_reason"),
        raw=raw,
    )
    return row


def md_cell(text: Any, limit: int = 220) -> str:
    s = " ".join(str(text or "").split()).replace("|", "\\|")
    return s if len(s) <= limit else s[:limit] + " ..."


def write_review(rows: list[dict], path: Path, arm: str) -> None:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if r["status"] == "answered"]
    lines = [
        f"# Task 4 test set: review ({arm})", "",
        "Mechanical checks only; the answer text is judged by hand in the last column.", "",
        f"- answerable questions: {len(ans)}; status answered: {len(answered)}; "
        f"answered AND the expected document is among the returned sources (cited or only retrieved): "
        f"{sum(r['cites_gold_doc'] for r in answered)}",
        f"- unanswerable questions: {len(unans)}; refused (insufficient_evidence): "
        f"{sum(r['status'] == 'insufficient_evidence' for r in unans)}; "
        f"answered anyway: {sum(r['status'] == 'answered' for r in unans)}",
        f"- run errors: {sum(r['status'] == 'run_error' for r in rows)}",
        f"- wall time per question (incl. model loading of a fresh process): "
        f"mean {sum(r['wall_s'] or 0 for r in rows) / max(len(rows), 1):.1f} s", "",
        "| id | question | expected | status | answer | first source | expected doc in sources | your verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        first = r["sources"][0] if r["sources"] else {}
        src = f"{first.get('title') or ''} ({first.get('location') or ''})" if first else ""
        lines.append(f"| {r['id']} | {md_cell(r['question'], 120)} | {md_cell(r['expected'], 100)} | "
                     f"{r['status']} | {md_cell(r['answer'])} | {md_cell(src, 120)} | "
                     f"{'yes' if r['cites_gold_doc'] else 'no'} | |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-agent", action="store_true", help="use the plain pipeline")
    parser.add_argument("--limit", type=int, default=None, help="ask only the first N questions")
    args = parser.parse_args()

    arm = "plain" if args.no_agent else "agent"
    items = json.loads(TEST_SET.read_text(encoding="utf-8"))["questions"]
    if args.limit:
        items = items[:args.limit]
    RESULTS.mkdir(parents=True, exist_ok=True)
    jsonl = RESULTS / f"task4_test_set_{arm}.jsonl"
    done: dict[str, dict] = {}
    if jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["status"] != "run_error":
                    done[row["id"]] = row

    todo = [it for it in items if it["id"] not in done]
    print(f"Task 4 test set ({arm}): {len(items)} questions, {len(todo)} to ask")
    for n, item in enumerate(todo, 1):
        row = summarize(item, ask(item["question"], args.no_agent))
        done[item["id"]] = row
        with jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        extra = f"  ERROR: {row.get('error')}" if row["status"] == "run_error" else ""
        print(f"[{n}/{len(todo)}] {item['id']:6} {row['status']:22} {row['wall_s']:6.1f}s "
              f"expected_doc_in_sources={row['cites_gold_doc']}{extra}")

    rows = [done[it["id"]] for it in items if it["id"] in done]
    review = RESULTS / f"task4_test_set_{arm}_review.md"
    write_review(rows, review, arm)
    print(f"\nReview: {review}\nRaw:    {jsonl}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
