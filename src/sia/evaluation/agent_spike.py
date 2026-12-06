"""Phase 6c-2: the agent spike. Pure helpers (no Ollama, no models); scripts/spike_agent.py runs them.

The spike measures the DECISION phase of the bounded ReAct agent with the real LLM: are the
decisions valid, does the loop stop by itself, are chunk ids copied correctly, is the evidence of
the plain pipeline kept, how long does it take. The final answer is not generated here (that is
phase 6e).

The criteria below were fixed and approved BEFORE any result was seen. They must not be changed
after seeing a run (tests/test_agent_spike.py locks the values). Roles:
    gate  G1-G4  decide GO / NO-GO
    info  G5-G7  reported and discussed, never silently turned into a pass or a fail

Rounds 1 and 2 (free 3-step loop, four tools) ended NO-GO. S1 (ONE model decision, menu =
search_documents / finish, compact JSON) has its own criteria, S1_CRITERIA, fixed and approved before
its first run, from the speed MEASURED in round 2 (~0.3 s per generated token). The round 1-2
criteria stay as they are (`--profile react3`), so those results can still be reproduced.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from sia.agent.loop import KIND_FORCED, KIND_MODEL, STOP_FINISH, AgentLoop, AgentRun
from sia.agent.memory import MAX_CITED_IDS, SessionMemory
from sia.agent.tools import TOOL_INFO, TOOL_NAMES, TOOL_READ
from sia.answering.pipeline import STATUS_ANSWERED
from sia.evaluation.baseline import doc_kind_of, gold_chunk_ids

CRITERIA: dict[str, float] = {
    "G0_schema_min_valid_rate": 0.80,       # anyOf probe: share of parsable decisions on the probe questions
    "G0_reload_load_s_max": 2.0,            # decision call after the answer client: load_s above this = reload suspected
    "G1_valid_decisions_min": 0.95,
    "G1_accepted_tool_calls_min": 0.85,
    "G2_answer_stops_min": 0.80,
    "G3_valid_ids_min": 0.90,
    "G3_min_id_decisions": 5,               # fewer read_chunk / get_source_info decisions: "not measurable"
    "G4_max_gold_lost": 1,
    "G5_median_s_max": 20.0,
    "G5_p90_s_max": 40.0,
    "G6_min_standalone_pairs": 3,           # of 4, judged by a human from the review file
}
LEGACY_FINISH_STOP = "answer"               # name of the model's stop in round 1 (before "answer" became "finish")
S1_CRITERIA: dict[str, float] = {
    "S1_valid_decisions_min": 0.95,         # S1-G1: share of parsable decisions
    "S1_time_budget_stops_max": 0.10,       # S1-G2: share of questions whose decision phase hit the budget
    "S1_max_gold_lost": 1,                  # S1-G3: gold in the plain first search but not in the merged evidence
    "S1_median_s_max": 20.0,                # S1-G4: decision phase (forced search + one decision)
    "S1_p90_s_max": 40.0,
    "S1_max_steps": 1,                      # the configuration these criteria were registered for
    "S1_max_total_s": 45.0,
}
OBSERVATION_LIMIT = 1200                    # characters of each observation kept in a row
SCHEMA_PROBE_QUESTIONS = 3


# --------------------------------------------------------------------------- question selection
def _by_id(items: list[dict]) -> list[dict]:
    return sorted(items, key=lambda q: q["id"])


def select_spike_questions(questions: list[dict], *, exclude_ids: set[str] | frozenset[str] = frozenset(),
                           exclude_unanswerable_ids: set[str] | frozenset[str] = frozenset(),
                           n_answerable: int = 14, n_unanswerable: int = 6, seed: int = 7) -> list[dict]:
    """English questions only. Answerable ones (with an evidence quote) exclude `exclude_ids`, half
    from public documents and half from synthetic ones. Unanswerable ones exclude
    `exclude_unanswerable_ids` and are stratified by category. Deterministic for a given seed."""
    en = [q for q in questions if q.get("lang") == "en"]
    ans = [q for q in en if q.get("answerable") and q.get("evidence_quote") and q["id"] not in exclude_ids]
    una = [q for q in en if not q.get("answerable") and q["id"] not in exclude_unanswerable_ids]
    rng = random.Random(seed)
    pub = _by_id([q for q in ans if doc_kind_of(q.get("doc")) == "public"])
    syn = _by_id([q for q in ans if doc_kind_of(q.get("doc")) == "synthetic"])
    n_pub = n_answerable // 2
    picked = rng.sample(pub, min(n_pub, len(pub))) + rng.sample(syn, min(n_answerable - n_pub, len(syn)))
    cats = sorted({q.get("category") or "?" for q in una})
    for i, cat in enumerate(cats):
        quota = n_unanswerable // len(cats) + (1 if i < n_unanswerable % len(cats) else 0)
        pool = _by_id([q for q in una if (q.get("category") or "?") == cat])
        picked += rng.sample(pool, min(quota, len(pool)))
    rng.shuffle(picked)
    return picked


def load_followups(path: Path | str, questions_by_id: dict[str, dict]) -> list[dict]:
    """eval/spike_followups.json -> pairs with the dataset questions resolved by id."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    pairs = data.get("pairs") if isinstance(data, dict) else None
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("follow-up file: expected an object with a non-empty 'pairs' list")
    out: list[dict] = []
    seen: set[str] = set()
    for p in pairs:
        for key in ("id", "first", "followup", "gold_from"):
            if not isinstance(p.get(key), str) or not p[key].strip():
                raise ValueError(f"follow-up pair without a text '{key}': {p!r}")
        if p["id"] in seen:
            raise ValueError(f"duplicate follow-up pair id {p['id']}")
        seen.add(p["id"])
        resolved = {}
        for key in ("first", "gold_from"):
            q = questions_by_id.get(p[key])
            if q is None:
                raise ValueError(f"follow-up pair {p['id']}: unknown question id {p[key]}")
            if not q.get("answerable") or not q.get("evidence_quote"):
                raise ValueError(f"follow-up pair {p['id']}: {p[key]} is not an answerable question with evidence")
            resolved[key] = q
        out.append({"id": p["id"], "first": resolved["first"], "followup": p["followup"].strip(),
                    "gold": resolved["gold_from"], "expected_standalone": str(p.get("expected_standalone", ""))})
    return out


def followup_exclude_ids(pairs: list[dict]) -> set[str]:
    return {p["first"]["id"] for p in pairs} | {p["gold"]["id"] for p in pairs}


def seed_memory(memory: SessionMemory, pair: dict, chunks_by_id: dict) -> None:
    """Turn 1 of a follow-up scenario. The final answer is not run in the spike, so the turn is
    recorded with the dataset's REFERENCE answer and the gold chunks of the first question."""
    first = pair["first"]
    cited = sorted(gold_chunk_ids(first, chunks_by_id))[:MAX_CITED_IDS]
    memory.add(first["question"], STATUS_ANSWERED, cited, first.get("answer", ""))


# --------------------------------------------------------------------------- rows
def row_from_run(row_id: str, question_text: str, run: AgentRun, *, chunks_by_id: dict,
                 baseline_ids: list[str], gold_ids: set[str], meta: dict | None = None) -> dict:
    """One JSON-serializable row for the JSONL file (everything the summary and review need)."""
    llm_steps = [s for s in run.steps if s.kind == KIND_MODEL and s.llm is not None]
    valid = [s for s in llm_steps if s.action != ""]
    tools = [s for s in valid if s.action in TOOL_NAMES]
    id_checks = []
    for s in tools:
        if s.action in (TOOL_READ, TOOL_INFO):
            cid = s.args.get("chunk_id")
            id_checks.append({"action": s.action, "chunk_id": cid if isinstance(cid, str) else repr(cid),
                              "exists": isinstance(cid, str) and cid.strip() in chunks_by_id})
    evidence_ids = [r.chunk.chunk_id for r in run.evidence]
    row = {
        "id": row_id, "question": question_text, "effective_question": run.effective_question,
        "stop_reason": run.stop_reason, "model_steps": run.model_steps, "llm_calls": run.llm_calls,
        "decision_s": run.decision_s,
        "decisions": {"total": len(llm_steps), "valid": len(valid), "tool": len(tools),
                      "accepted": sum(1 for s in tools if s.ok),
                      "llm_errors": sum(1 for s in run.steps if s.kind == KIND_MODEL and s.llm is None
                                        and s.note != "timeout"),
                      "timeouts": sum(1 for s in run.steps if s.kind == KIND_MODEL and s.llm is None
                                      and s.note == "timeout"),
                      "truncated": sum(1 for s in llm_steps if s.llm.get("truncated"))},
        "actions": [s.action for s in valid], "id_checks": id_checks,
        "load_s_max": max((s.llm.get("load_s", 0.0) for s in llm_steps), default=0.0),
        "first_search_ids": list(baseline_ids), "evidence_ids": evidence_ids, "gold_ids": sorted(gold_ids),
        "gold_in_first": bool(gold_ids & set(baseline_ids)) if gold_ids else None,
        "gold_in_evidence": bool(gold_ids & set(evidence_ids)) if gold_ids else None,
        "warnings": list(run.warnings),
        "steps": [{"i": s.index, "kind": s.kind, "action": s.action, "args": s.args, "ok": s.ok,
                   "error": s.error, "thought": s.thought, "elapsed_s": round(s.elapsed_s, 3), "llm": s.llm,
                   "raw": s.raw, "note": s.note, "observation": s.observation[:OBSERVATION_LIMIT]}
                  for s in run.steps],
    }
    row.update(meta or {})
    return row


def run_main(loop: AgentLoop, retriever: Any, chunks_by_id: dict, q: dict) -> dict:
    run = loop.run(q["question"])
    baseline = [r.chunk.chunk_id for r in retriever.retrieve(q["question"])]       # what the plain pipeline retrieves
    return row_from_run(q["id"], q["question"], run, chunks_by_id=chunks_by_id, baseline_ids=baseline,
                        gold_ids=gold_chunk_ids(q, chunks_by_id),
                        meta={"run": "main", "answerable": bool(q.get("answerable")),
                              "category": q.get("category"), "kind": doc_kind_of(q.get("doc"))})


def run_followup(loop: AgentLoop, retriever: Any, chunks_by_id: dict, pair: dict) -> dict:
    memory = SessionMemory()
    seed_memory(memory, pair, chunks_by_id)
    run = loop.run(pair["followup"], history=memory.render())
    baseline = [r.chunk.chunk_id for r in retriever.retrieve(pair["followup"])]     # plain retrieval of the bare follow-up
    gold = gold_chunk_ids(pair["gold"], chunks_by_id)
    return row_from_run(pair["id"], pair["followup"], run, chunks_by_id=chunks_by_id, baseline_ids=baseline,
                        gold_ids=gold,
                        meta={"run": "followup", "answerable": True, "first_id": pair["first"]["id"],
                              "gold_from": pair["gold"]["id"], "gold_count": len(gold),
                              "expected_standalone": pair["expected_standalone"],
                              "first_question": pair["first"]["question"]})


# --------------------------------------------------------------------------- probes
def schema_probe_ok(valid: int, total: int, llm_errors: int) -> bool:
    """G0: the action schema is accepted by the server and the replies parse."""
    return total > 0 and llm_errors == 0 and valid / total >= CRITERIA["G0_schema_min_valid_rate"]


def run_schema_probe(loop: AgentLoop, questions: list[dict]) -> dict:
    total = valid = errors = timeouts = 0
    messages: list[str] = []
    for q in questions:
        run = loop.run(q["question"])
        for s in run.steps:
            if s.kind != KIND_MODEL:
                continue
            if s.llm is None and s.note == "timeout":
                timeouts += 1                                   # cut by the decision time budget: not a schema problem
            elif s.llm is None:
                errors += 1
                if s.error and s.error[:200] not in messages:
                    messages.append(s.error[:200])
            else:
                total += 1
                valid += 1 if s.action != "" else 0
    return {"decisions": total, "valid": valid, "llm_errors": errors, "timeouts": timeouts, "errors": messages,
            "ok": schema_probe_ok(valid, total, errors)}


def reload_suspected(load_s: float) -> bool:
    return load_s > CRITERIA["G0_reload_load_s_max"]


def reload_probe(answer_llm: Any, decision_llm: Any) -> dict:
    """Same model, same num_ctx, different num_predict: does the decision call reload the model?"""
    system, user = "You are a test.", "Reply with the single word OK."
    cold = answer_llm.generate(system, user)
    warm = answer_llm.generate(system, user)
    decision = decision_llm.generate(system, user)
    return {"cold_load_s": round(cold.load_s, 2), "answer_warm_load_s": round(warm.load_s, 2),
            "decision_load_s": round(decision.load_s, 2), "suspected": reload_suspected(decision.load_s)}


# --------------------------------------------------------------------------- metrics
def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0..100); None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(math.ceil(p / 100 * len(ordered)) - 1, 0)]


def _rate(n: int, d: int) -> float | None:
    return n / d if d else None


def summarize(rows: list[dict]) -> dict:
    """Metrics over the MAIN rows."""
    dec = {k: sum(r["decisions"].get(k, 0) for r in rows)        # rows of round 1 have no "timeouts"
           for k in ("total", "valid", "tool", "accepted", "llm_errors", "timeouts", "truncated")}
    stops = Counter(r["stop_reason"] for r in rows)
    id_checks = [c for r in rows for c in r["id_checks"]]
    ans = [r for r in rows if r.get("answerable") and r.get("gold_in_first") is not None]
    times = [r["decision_s"] for r in rows]
    return {
        "n": len(rows), "n_answerable": sum(1 for r in rows if r.get("answerable")),
        "n_unanswerable": sum(1 for r in rows if not r.get("answerable")),
        "decisions": {**dec, "valid_rate": _rate(dec["valid"], dec["total"]),
                      "accepted_rate": _rate(dec["accepted"], dec["tool"])},
        "stops": dict(stops), "finish_stops": stops.get(STOP_FINISH, 0) + stops.get(LEGACY_FINISH_STOP, 0),
        "ids": {"n": len(id_checks), "valid": sum(1 for c in id_checks if c["exists"]),
                "rate": _rate(sum(1 for c in id_checks if c["exists"]), len(id_checks))},
        "gold": {"n_with_gold": len(ans),
                 "kept": sum(1 for r in ans if r["gold_in_first"] and r["gold_in_evidence"]),
                 "lost": sum(1 for r in ans if r["gold_in_first"] and not r["gold_in_evidence"]),
                 "rescued": sum(1 for r in ans if not r["gold_in_first"] and r["gold_in_evidence"]),
                 "missed_by_both": sum(1 for r in ans if not r["gold_in_first"] and not r["gold_in_evidence"])},
        "latency": {"median_s": statistics.median(times) if times else None, "p90_s": percentile(times, 90),
                    "max_s": max(times) if times else None},
        "actions": dict(Counter(a for r in rows for a in r["actions"])),
        "questions_with_model_tool": sum(1 for r in rows if any(a in TOOL_NAMES for a in r["actions"])),
        "load_s_max": max((r["load_s_max"] for r in rows), default=0.0),
        "finish_without_evidence": sum(
            1 for r in rows if any((st.get("error") or "").endswith("without evidence") for st in r["steps"])),
    }


def summarize_followups(rows: list[dict]) -> dict:
    items = []
    for r in rows:
        items.append({"id": r["id"], "followup": r["question"], "effective_question": r["effective_question"],
                      "expected_standalone": r.get("expected_standalone", ""), "gold_count": r.get("gold_count", 0),
                      "gold_in_first": r.get("gold_in_first"), "gold_in_evidence": r.get("gold_in_evidence"),
                      "stop_reason": r["stop_reason"], "actions": r["actions"]})
    measurable = [i for i in items if i["gold_count"] > 0]
    return {"n": len(items), "measurable": len(measurable),
            "gold_in_evidence": sum(1 for i in measurable if i["gold_in_evidence"]),
            "gold_in_plain_retrieval": sum(1 for i in measurable if i["gold_in_first"]),
            "items": items}


def _gate(name: str, role: str, passed: bool | None, observed: str, required: str) -> dict:
    return {"name": name, "role": role, "passed": passed, "observed": observed, "required": required}


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def evaluate_gates(summary: dict, criteria: dict[str, float] = CRITERIA) -> dict:
    """Apply the pre-registered criteria. verdict: GO | NO-GO | INCOMPLETE (a gate has no data)."""
    d, ids, gold, lat = summary["decisions"], summary["ids"], summary["gold"], summary["latency"]
    n = summary["n"]
    gates: list[dict] = []

    g1 = (d["total"] > 0 and d["valid_rate"] >= criteria["G1_valid_decisions_min"]
          and (d["tool"] == 0 or d["accepted_rate"] >= criteria["G1_accepted_tool_calls_min"]))
    gates.append(_gate("G1 valid decisions", "gate", g1,
                       f"valid {d['valid']}/{d['total']} ({_pct(d['valid_rate'])}), tool calls accepted "
                       f"{d['accepted']}/{d['tool']} ({_pct(d['accepted_rate'])})",
                       f">= {criteria['G1_valid_decisions_min']:.0%} valid and >= {criteria['G1_accepted_tool_calls_min']:.0%} accepted"))

    need = math.ceil(criteria["G2_answer_stops_min"] * n)
    gates.append(_gate("G2 model stops by itself", "gate", (n > 0 and summary["finish_stops"] >= need),
                       f"{summary['finish_stops']}/{n} questions ended with the model's own 'finish'; stops {summary['stops']}",
                       f">= {need}/{n} ({criteria['G2_answer_stops_min']:.0%})"))

    if ids["n"] < criteria["G3_min_id_decisions"]:
        g3 = None
    else:
        g3 = ids["rate"] >= criteria["G3_valid_ids_min"]
    gates.append(_gate("G3 chunk-id fidelity", "gate", g3,
                       f"{ids['valid']}/{ids['n']} ids exist" + ("" if g3 is not None else " (not measurable: too few read_chunk / get_source_info decisions)"),
                       f">= {criteria['G3_valid_ids_min']:.0%} of at least {int(criteria['G3_min_id_decisions'])} ids"))

    g4 = None if gold["n_with_gold"] == 0 else gold["lost"] <= criteria["G4_max_gold_lost"]
    gates.append(_gate("G4 no loss of evidence", "gate", g4,
                       f"gold lost {gold['lost']}, kept {gold['kept']}, rescued {gold['rescued']}, missed by both "
                       f"{gold['missed_by_both']} (answerable questions with gold: {gold['n_with_gold']})",
                       f"lost <= {int(criteria['G4_max_gold_lost'])}"))

    med, p90 = lat["median_s"], lat["p90_s"]
    g5 = None if med is None else (med <= criteria["G5_median_s_max"] and p90 <= criteria["G5_p90_s_max"])
    gates.append(_gate("G5 decision-phase time", "info", g5,
                       "n/a" if med is None else f"median {med:.1f} s, p90 {p90:.1f} s, max {lat['max_s']:.1f} s",
                       f"median <= {criteria['G5_median_s_max']:.0f} s, p90 <= {criteria['G5_p90_s_max']:.0f} s"))
    gates.append(_gate("G7 usefulness", "info", None,
                       f"rescued {gold['rescued']} / lost {gold['lost']}; questions with >= 1 model tool call "
                       f"{summary['questions_with_model_tool']}/{n}; actions {summary['actions']}", "reported only"))

    blocking = [g for g in gates if g["role"] == "gate"]
    if any(g["passed"] is False for g in blocking):
        verdict = "NO-GO"
    elif any(g["passed"] is None and not g["name"].startswith("G3") for g in blocking):
        verdict = "INCOMPLETE"
    else:
        verdict = "GO"
    return {"gates": gates, "verdict": verdict}


def evaluate_gates_s1(summary: dict, criteria: dict[str, float] = S1_CRITERIA) -> dict:
    """The S1 criteria. verdict: GO | NO-GO | INCOMPLETE (a gate has no data)."""
    d, gold, lat, n = summary["decisions"], summary["gold"], summary["latency"], summary["n"]
    gates: list[dict] = []
    g1 = d["total"] > 0 and d["valid_rate"] >= criteria["S1_valid_decisions_min"]
    gates.append(_gate("S1-G1 valid decisions", "gate", g1, f"valid {d['valid']}/{d['total']} ({_pct(d['valid_rate'])})",
                       f">= {criteria['S1_valid_decisions_min']:.0%}"))
    cut = summary["stops"].get("time_budget", 0)
    g2 = n > 0 and cut <= criteria["S1_time_budget_stops_max"] * n + 1e-9
    gates.append(_gate("S1-G2 decision budget", "gate", g2,
                       f"{cut}/{n} questions ended by the time budget (decision calls cut short: {d.get('timeouts', 0)})",
                       f"<= {criteria['S1_time_budget_stops_max']:.0%} of questions"))
    g3 = None if gold["n_with_gold"] == 0 else gold["lost"] <= criteria["S1_max_gold_lost"]
    gates.append(_gate("S1-G3 no loss of evidence", "gate", g3,
                       f"gold lost {gold['lost']}, kept {gold['kept']}, rescued {gold['rescued']}, missed by both "
                       f"{gold['missed_by_both']} (answerable questions with gold: {gold['n_with_gold']})",
                       f"lost <= {int(criteria['S1_max_gold_lost'])}"))
    med, p90 = lat["median_s"], lat["p90_s"]
    g4 = None if med is None else (med <= criteria["S1_median_s_max"] and p90 <= criteria["S1_p90_s_max"])
    gates.append(_gate("S1-G4 decision-phase time", "gate", g4,
                       "n/a" if med is None else f"median {med:.1f} s, p90 {p90:.1f} s, max {lat['max_s']:.1f} s",
                       f"median <= {criteria['S1_median_s_max']:.0f} s and p90 <= {criteria['S1_p90_s_max']:.0f} s"))
    gates.append(_gate("S1-I1 behaviour", "info", None,
                       f"actions {summary['actions']}; questions where the model searched again "
                       f"{summary['questions_with_model_tool']}/{n}; 'finish' before any evidence {summary['finish_without_evidence']}; "
                       f"stops {summary['stops']}", "reported only"))
    blocking = [g for g in gates if g["role"] == "gate"]
    verdict = ("NO-GO" if any(g["passed"] is False for g in blocking)
               else "INCOMPLETE" if any(g["passed"] is None for g in blocking) else "GO")
    return {"gates": gates, "verdict": verdict,
            "title": "AGENT SPIKE S1 (one decision, menu search/finish) - decision phase only, criteria fixed before the run",
            "note": "GO needs S1-G1 to S1-G4 to pass"}


# --------------------------------------------------------------------------- report
def format_summary(summary: dict, gates: dict, followups: dict | None, probes: dict | None) -> str:
    out = [gates.get("title", "AGENT SPIKE (phase 6c-2) - decision phase only, criteria fixed before the run"), ""]
    if probes:
        r, s = probes.get("reload"), probes.get("schema")
        if s:
            out.append(f"G0 schema: form used = {s.get('form_used')}"
                       + (f" (anyOf probe: valid {s['anyof']['valid']}/{s['anyof']['decisions']}, "
                          f"errors {s['anyof']['llm_errors']}, budget timeouts {s['anyof'].get('timeouts', 0)})"
                          if s.get("anyof") else ""))
        if r:
            out.append(f"G0 reload probe: cold load {r['cold_load_s']} s, answer warm {r['answer_warm_load_s']} s, "
                       f"decision call {r['decision_load_s']} s -> reload suspected: {r['suspected']}")
        out.append("")
    out.append(f"{summary['n']} questions ({summary['n_answerable']} answerable, {summary['n_unanswerable']} unanswerable)")
    for g in gates["gates"]:
        mark = {True: "PASS", False: "FAIL", None: "n/a "}[g["passed"]]
        out.append(f"[{mark}] {g['name']} ({g['role']}): {g['observed']}  | required: {g['required']}")
    if summary["decisions"].get("timeouts"):
        out.append(f"[info] decision calls cut short by the time budget: {summary['decisions']['timeouts']} "
                   f"(counted as time_budget stops, not as model errors)")
    if followups:
        out.append(f"[info] G6b follow-ups: gold in the merged evidence {followups['gold_in_evidence']}/{followups['measurable']} "
                   f"(plain retrieval of the bare follow-up: {followups['gold_in_plain_retrieval']}/{followups['measurable']}); "
                   f"G6 (standalone query, needs >= {int(CRITERIA['G6_min_standalone_pairs'])} of {followups['n']}) "
                   f"is judged by hand in the review file")
    out += ["", f"VERDICT: {gates['verdict']}  ({gates.get('note', 'GO needs G1-G4 to pass; G3 may be not measurable')})"]
    return "\n".join(out)


def review_markdown(rows: list[dict], followup_rows: list[dict], header: str) -> str:
    md = ["# Agent spike review", "", "```", header, "```", ""]
    if followup_rows:
        md += ["## G6: follow-ups (judge by hand)", "",
               "| pair | follow-up | query the model wrote (effective question) | reference standalone | gold in evidence | your verdict (standalone? yes/no) |",
               "|---|---|---|---|---|---|"]
        for r in followup_rows:
            md.append(f"| {r['id']} | {r['question']} | {r['effective_question']} | {r.get('expected_standalone', '')} | "
                      f"{r.get('gold_in_evidence')} | |")
        md.append("")
    md.append("## Traces")
    for r in rows + followup_rows:
        d = r["decisions"]
        md += ["", f"### {r['id']}: {r['question']}",
               f"stop: **{r['stop_reason']}**, model steps {r['model_steps']}, decision phase {r['decision_s']} s, "
               f"valid {d['valid']}/{d['total']}, gold first/evidence: {r.get('gold_in_first')}/{r.get('gold_in_evidence')}"]
        for s in r["steps"]:
            who = "code" if s["kind"] == KIND_FORCED else "model"
            label = s["action"] or ("(llm error)" if s["llm"] is None else "(invalid reply)")
            md.append(f"- step {s['i']} [{who}] `{label}` {json.dumps(s['args'], ensure_ascii=False)}"
                      f" -> {'ok' if s['ok'] else 'REJECTED: ' + str(s['error'])}"
                      + (f" | thought: {s['thought']}" if s["thought"] else "")
                      + (f" | raw: {s['raw']!r}" if s["raw"] else "") + (f" | {s['note']}" if s["note"] else ""))
        if r["warnings"]:
            md.append(f"- warnings: {r['warnings']}")
    return "\n".join(md) + "\n"
