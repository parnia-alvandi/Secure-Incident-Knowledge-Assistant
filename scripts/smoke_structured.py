"""Phase 5e smoke test: does the installed Ollama support what the 5e design needs?

Run from the project root (Ollama must be running and the model pulled):

    python scripts/smoke_structured.py

Mechanical checks (pass criteria fixed before running):
  A  `format=<JSON schema>` is accepted; output is valid JSON with the 3 keys and a valid verdict.
  B  In the raw text, "verdict" comes before "answer" and "sources".
  C  With a tiny num_predict the reply is cut: done_reason == "length" and the JSON is invalid.
  D  Non-stream call with timeout=2 s raises within 2 + 3 s (the timeout bounds the whole call).
Informational (no pass/fail, n=2): verdicts for one answerable and one unanswerable question.

Nothing here touches the index, the retriever or the project's answering code.
The report is written to eval/results/smoke_structured.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from importlib import metadata
from pathlib import Path

# Make `src/` importable without installing the package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sia.config import load_settings  # noqa: E402

# Draft of the schema planned for prompt_version 3 (will move to answering/prompt.py later).
SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["answer", "insufficient_evidence"]},
        "answer": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["verdict", "answer", "sources"],
}

SYSTEM = (
    "You answer questions using ONLY the numbered passages. Reply as JSON with keys "
    "verdict, answer, sources. Use verdict 'answer' only if the passages state the answer; "
    "then write the answer and list the passage numbers you used in sources. "
    "Otherwise use verdict 'insufficient_evidence', answer '' and sources []."
)

PASSAGES = (
    "[1] Administrators should not trust file timestamps on a suspicious system, "
    "because attackers may alter them (timestomping).\n"
    "[2] Web shells are often small scripts placed in web-accessible directories."
)

CASES = [
    ("answerable", "What caution is given about timestamps on suspicious systems?"),
    ("unanswerable", "What is the recommended password rotation interval for service accounts?"),
]


def server_version(host: str | None) -> str:
    base = host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
    if not base.startswith("http"):
        base = "http://" + base
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/api/version", timeout=5) as r:
            return json.loads(r.read().decode("utf-8")).get("version", "unknown")
    except Exception as exc:  # noqa: BLE001
        return f"unknown ({type(exc).__name__})"


def get(obj, key, default=None):
    try:
        return obj[key]
    except (KeyError, TypeError, IndexError):
        return getattr(obj, key, default)


def chat(client, model: str, user: str, *, num_ctx: int, num_predict: int,
         schema: dict | None = SCHEMA, system: str = SYSTEM):
    """One non-stream call. Returns (text, done_reason, elapsed_s)."""
    kwargs = {}
    if schema is not None:
        kwargs["format"] = schema
    t0 = time.perf_counter()
    resp = client.chat(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        stream=False,
        options={"temperature": 0.0, "num_ctx": num_ctx, "num_predict": num_predict, "seed": 0},
        keep_alive="30m",
        **kwargs,
    )
    elapsed = time.perf_counter() - t0
    text = (get(get(resp, "message", {}), "content", "") or "").strip()
    return text, get(resp, "done_reason"), elapsed


def validate(text: str) -> tuple[bool, str]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc}"
    if not isinstance(data, dict) or set(data) != {"verdict", "answer", "sources"}:
        return False, f"unexpected keys: {list(data) if isinstance(data, dict) else type(data)}"
    if data["verdict"] not in ("answer", "insufficient_evidence"):
        return False, f"bad verdict: {data['verdict']!r}"
    if not isinstance(data["answer"], str) or not isinstance(data["sources"], list):
        return False, "wrong value types"
    return True, "ok"


def key_order_ok(text: str) -> bool:
    i, j, k = (text.find(f'"{key}"') for key in ("verdict", "answer", "sources"))
    return 0 <= i < j < k


def main() -> int:
    settings = load_settings()
    model, num_ctx = settings.llm.model, settings.llm.num_ctx
    report: dict = {"model": model, "checks": {}, "info": []}

    import httpx
    import ollama

    pkg = metadata.version("ollama")
    srv = server_version(None)
    print(f"ollama python package: {pkg} | server: {srv} | model: {model}")
    report.update({"ollama_package": pkg, "ollama_server": srv})

    client = ollama.Client(timeout=settings.llm.timeout_s)

    # A + B: structured output, answerable case, full budget
    user = f"Passages:\n{PASSAGES}\n\nQuestion: {CASES[0][1]}"
    try:
        text, reason, dt = chat(client, model, user, num_ctx=num_ctx, num_predict=settings.llm.num_predict)
    except TypeError as exc:      # very old python package: no `format` parameter
        print(f"A  FAIL  chat() does not accept format=<schema>: {exc}")
        report["checks"]["A"] = {"pass": False, "detail": str(exc)}
        return _finish(report, 1)
    except Exception as exc:      # noqa: BLE001
        print(f"A  FAIL  {type(exc).__name__}: {exc}")
        report["checks"]["A"] = {"pass": False, "detail": f"{type(exc).__name__}: {exc}"}
        return _finish(report, 1)
    ok_a, why = validate(text)
    print(f"A  {'PASS' if ok_a else 'FAIL'}  {why}  ({dt:.1f}s)  raw={text[:160]!r}")
    report["checks"]["A"] = {"pass": ok_a, "detail": why, "raw": text, "seconds": round(dt, 2)}
    ok_b = key_order_ok(text)
    print(f"B  {'PASS' if ok_b else 'FAIL'}  verdict before answer before sources")
    report["checks"]["B"] = {"pass": ok_b}

    # E: informational, both cases
    for label, question in CASES:
        user = f"Passages:\n{PASSAGES}\n\nQuestion: {question}"
        try:
            text, reason, dt = chat(client, model, user, num_ctx=num_ctx,
                                    num_predict=settings.llm.num_predict)
            ok, why = validate(text)
            verdict = json.loads(text).get("verdict") if ok else None
            print(f"E  {label:12s} verdict={verdict} valid={ok} ({dt:.1f}s)  raw={text[:140]!r}")
            report["info"].append({"case": label, "verdict": verdict, "valid": ok,
                                   "raw": text, "seconds": round(dt, 2)})
        except Exception as exc:  # noqa: BLE001
            print(f"E  {label:12s} error {type(exc).__name__}: {exc}")
            report["info"].append({"case": label, "error": f"{type(exc).__name__}: {exc}"})

    # C: truncation detectable
    try:
        text, reason, dt = chat(client, model, f"Passages:\n{PASSAGES}\n\nQuestion: {CASES[0][1]}",
                                num_ctx=num_ctx, num_predict=12)
        valid, why = validate(text)
        ok_c = (reason == "length") and not valid
        print(f"C  {'PASS' if ok_c else 'FAIL'}  done_reason={reason!r} json_valid={valid} raw={text!r}")
        report["checks"]["C"] = {"pass": ok_c, "done_reason": reason, "json_valid": valid, "raw": text}
    except Exception as exc:  # noqa: BLE001
        print(f"C  FAIL  {type(exc).__name__}: {exc}")
        report["checks"]["C"] = {"pass": False, "detail": f"{type(exc).__name__}: {exc}"}

    # D: does timeout bound a whole non-stream call? (long free-text generation, no schema)
    short = ollama.Client(timeout=2.0)
    t0 = time.perf_counter()
    raised = None
    try:
        chat(short, model, "Write a detailed 600-word essay about ransomware incident response.",
             num_ctx=num_ctx, num_predict=500, schema=None, system="You are a helpful writer.")
    except (httpx.TimeoutException, Exception) as exc:  # noqa: BLE001
        raised = type(exc).__name__
    dt = time.perf_counter() - t0
    ok_d = raised is not None and dt <= 5.0
    print(f"D  {'PASS' if ok_d else 'FAIL'}  raised={raised} after {dt:.1f}s (limit 5.0s)")
    report["checks"]["D"] = {"pass": ok_d, "raised": raised, "seconds": round(dt, 2)}
    time.sleep(1)

    failed = [k for k, v in report["checks"].items() if not v["pass"]]
    print("\nRESULT:", "ALL MECHANICAL CHECKS PASS" if not failed else f"FAILED: {failed}")
    return _finish(report, 0 if not failed else 1)


def _finish(report: dict, code: int) -> int:
    out = ROOT / "eval" / "results" / "smoke_structured.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"report: {out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
