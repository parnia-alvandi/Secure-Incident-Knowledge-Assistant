"""Phase 6e: end-to-end comparison of the plain pipeline and the agent (S1) on the same questions.

Pure functions (no Ollama, no models); scripts/eval_agent_e2e.py runs the agent arm and the follow-up
scenarios and calls these. The plain arm is the existing scripts/eval_baseline.py, unchanged.

What is measured (all automatic; nothing here judges an answer text, a human does that in the review file):
  * per question: status, "good" (answered with real text AND cites the gold passage), false answers on
    unanswerable questions, numbers that are not in the cited passages, latency;
  * per pair of arms: improved / worsened / unchanged, and whether the agent changed the evidence at all;
  * the NOISE FLOOR: questions whose evidence is identical in both arms must give the same status;
    any difference there is nondeterminism of the model, not an effect of the agent.

The decision rule below was approved BEFORE any result existed (tests lock the numbers):
  H1  good answers on the answerable questions:  agent >= plain - 2
  H2  false answers on the unanswerable ones:    agent <= plain + 2
  H3  answered with numbers absent from the cited passages (all questions): agent <= plain + 2
  H4  noise floor: status differences among questions with identical evidence <= 2
  KEEP_DEFAULT_ON if H1-H3 hold and H4 holds; DEFAULT_OFF if H1-H3 fail with H4 holding;
  INCONCLUSIVE if H4 fails or the arms ran with different configs; INCOMPLETE if fewer than 80 questions
  are present in both arms. Latency is reported, never a pass/fail condition.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from typing import Any, Callable

from sia.agent.loop import KIND_MODEL, STOP_FINISH, STOP_NO_PROGRESS
from sia.agent.session import AgentSession
from sia.agent.tools import TOOL_SEARCH
from sia.answering.parse import has_answer_text
from sia.answering.pipeline import STATUS_ANSWERED
from sia.evaluation.agent_spike import percentile
from sia.evaluation.baseline import doc_kind_of, gold_chunk_ids, unsupported_numbers

E2E_CRITERIA: dict[str, int] = {
    "H1_max_good_drop": 2,
    "H2_max_false_answer_rise": 2,
    "H3_max_unsupported_rise": 2,
    "H4_max_noise_status_changes": 2,
    "n_expected": 80,
}
SCORE = {"good": 2, "refused": 1, "wrong_source": 0, "false_answer": 0}


# --------------------------------------------------------------------------- one row of the agent arm
def _first_llm_step(run):
    return next((s for s in run.steps if s.kind == KIND_MODEL and s.llm is not None), None)


def decision_kind(agent: dict) -> str:
    """What the model's decision amounted to: finish | repeat (no_progress) | new_query | other."""
    if agent["stop_reason"] == STOP_FINISH:
        return "finish"
    if agent["stop_reason"] == STOP_NO_PROGRESS:
        return "repeat"
    return "new_query" if agent["model_search_ok"] else "other"


def build_row(q: dict, outcome, *, chunks_by_id: dict, first_search_ids: list[str], mode: str,
              prompt_version: int) -> dict:
    """The same fields as the row of scripts/eval_baseline.py (so baseline.summarize works on both arms),
    plus an `agent` block. `gold_in_prompt` / `gold_rank` refer to the evidence GIVEN TO THE ANSWER STEP."""
    res, run = outcome.result, outcome.run
    evidence_ids = [r.chunk.chunk_id for r in run.evidence]
    gold = gold_chunk_ids(q, chunks_by_id)
    cited_ids = {s.chunk_id for s in res.sources}
    shown_ids = cited_ids | {o.chunk_id for o in res.others} | {c.chunk_id for c in res.closest}
    cited_text = [chunks_by_id[c].text for c in cited_ids if c in chunks_by_id]
    step = _first_llm_step(run)
    model_search_ok = any(s.kind == KIND_MODEL and s.action == TOOL_SEARCH and s.ok for s in run.steps)
    return {
        "id": q["id"], "answerable": bool(q.get("answerable")), "category": q.get("category"),
        "kind": doc_kind_of(q.get("doc")), "question": q["question"], "gold_answer": q.get("answer"),
        "gold_doc": q.get("doc"), "gold_page": q.get("evidence_page"),
        "retrieval_mode": mode, "status": res.status, "answer": res.answer, "reason": res.reason,
        "warnings": res.warnings, "prompt_version": prompt_version,
        "retries": res.timings.get("retries", 0),
        "gold_in_prompt": bool(gold & set(evidence_ids)) if gold else None,
        "gold_rank": next((i for i, c in enumerate(evidence_ids, start=1) if c in gold), None),
        "cited_gold": bool(gold & cited_ids) if gold else None,
        "unsupported_numbers": unsupported_numbers(res.answer, cited_text) if cited_text else [],
        "sources": [{"n": x.n, "chunk_id": x.chunk_id, "title": x.title, "filename": x.filename,
                     "location": x.location, "excerpt": x.excerpt} for x in res.sources],
        "shown_chunk_ids": sorted(shown_ids), "timings": res.timings,
        "agent": {
            "stop_reason": run.stop_reason, "decision_s": run.decision_s, "llm_calls": run.llm_calls,
            "effective_question": outcome.asked_as, "first_search_ids": list(first_search_ids),
            "evidence_ids": evidence_ids,
            "evidence_same": evidence_ids == list(first_search_ids) and outcome.asked_as == q["question"],
            "model_action": step.action if step else None,
            "model_query": step.args.get("query") if step and step.args else None,
            "model_search_ok": model_search_ok, "thought": step.thought if step else "",
            "warnings": list(run.warnings),
        },
    }


# --------------------------------------------------------------------------- classification and pairing
def outcome_class(row: dict) -> str:
    """good | wrong_source | refused (answerable) ; false_answer | refused (unanswerable)."""
    answered = row["status"] == STATUS_ANSWERED
    if row["answerable"]:
        if not answered:
            return "refused"
        return "good" if has_answer_text(row.get("answer", "")) and row.get("cited_gold") else "wrong_source"
    return "false_answer" if answered and has_answer_text(row.get("answer", "")) else "refused"


def make_pair(plain: dict, agent: dict) -> dict:
    pc, ac = outcome_class(plain), outcome_class(agent)
    change = "improved" if SCORE[ac] > SCORE[pc] else "worsened" if SCORE[ac] < SCORE[pc] else "same"
    return {"id": agent["id"], "answerable": agent["answerable"], "plain": plain, "agent": agent,
            "plain_class": pc, "agent_class": ac, "change": change,
            "evidence_same": bool(agent["agent"]["evidence_same"])}


def pair_rows(plain_rows: dict[str, dict], agent_rows: dict[str, dict]) -> list[dict]:
    return [make_pair(plain_rows[i], r) for i, r in agent_rows.items() if i in plain_rows]


def _unsupported(rows: list[dict]) -> int:
    return sum(1 for r in rows if r["status"] == STATUS_ANSWERED and r.get("unsupported_numbers"))


def _stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None}
    return {"n": len(values), "mean": round(statistics.mean(values), 1), "median": round(statistics.median(values), 1),
            "p90": round(percentile(values, 90), 1)}


def compare(pairs: list[dict]) -> dict:
    ans = [p for p in pairs if p["answerable"]]
    una = [p for p in pairs if not p["answerable"]]
    same = [p for p in pairs if p["evidence_same"]]
    changed = [p for p in pairs if not p["evidence_same"]]
    plain_rows, agent_rows = [p["plain"] for p in pairs], [p["agent"] for p in pairs]

    def transitions(ps: list[dict]) -> dict:
        c = Counter(p["change"] for p in ps)
        return {"improved": c.get("improved", 0), "worsened": c.get("worsened", 0), "same": c.get("same", 0)}

    kinds = Counter()
    for p in pairs:
        kinds[(("ans" if p["answerable"] else "unans"), decision_kind(p["agent"]["agent"]))] += 1
    plain_t = [p["plain"]["timings"].get("total_s") for p in pairs if p["plain"].get("timings", {}).get("total_s") is not None]
    agent_t = [p["agent"]["timings"].get("total_with_agent_s") for p in pairs
               if p["agent"].get("timings", {}).get("total_with_agent_s") is not None]
    decision_t = [p["agent"]["agent"]["decision_s"] for p in pairs]
    lat_plain, lat_agent = _stats(plain_t), _stats(agent_t)
    return {
        "n_paired": len(pairs), "n_answerable": len(ans), "n_unanswerable": len(una),
        "good": {"plain": sum(1 for p in ans if p["plain_class"] == "good"),
                 "agent": sum(1 for p in ans if p["agent_class"] == "good")},
        "wrong_source": {"plain": sum(1 for p in ans if p["plain_class"] == "wrong_source"),
                         "agent": sum(1 for p in ans if p["agent_class"] == "wrong_source")},
        "false_answers": {"plain": sum(1 for p in una if p["plain_class"] == "false_answer"),
                          "agent": sum(1 for p in una if p["agent_class"] == "false_answer")},
        "unsupported_numbers": {"plain": _unsupported(plain_rows), "agent": _unsupported(agent_rows)},
        "transitions": {"all": transitions(pairs), "answerable": transitions(ans), "unanswerable": transitions(una),
                        "evidence_changed": transitions(changed), "evidence_same": transitions(same)},
        "evidence": {"same": len(same), "changed": len(changed)},
        "noise": {"n": len(same), "status_changes": sum(1 for p in same if p["plain"]["status"] != p["agent"]["status"]),
                  "answer_text_changes": sum(1 for p in same if p["plain"].get("answer") != p["agent"].get("answer"))},
        "decisions": {f"{g}:{k}": v for (g, k), v in sorted(kinds.items())},
        "stops": dict(Counter(p["agent"]["agent"]["stop_reason"] for p in pairs)),
        "latency": {"plain": lat_plain, "agent": lat_agent, "decision_phase": _stats(decision_t),
                    "mean_delta_s": None if lat_plain["mean"] is None or lat_agent["mean"] is None
                    else round(lat_agent["mean"] - lat_plain["mean"], 1)},
        "config": {"prompt_version": {"plain": sorted({str(r.get("prompt_version")) for r in plain_rows}),
                                      "agent": sorted({str(r.get("prompt_version")) for r in agent_rows})},
                   "retrieval_mode": {"plain": sorted({str(r.get("retrieval_mode")) for r in plain_rows}),
                                      "agent": sorted({str(r.get("retrieval_mode")) for r in agent_rows})}},
        "retries": {"plain": sum(1 for r in plain_rows if r.get("retries")), "agent": sum(1 for r in agent_rows if r.get("retries"))},
    }


def _h(name: str, passed: bool, observed: str, required: str) -> dict:
    return {"name": name, "passed": passed, "observed": observed, "required": required}


def evaluate_hypotheses(cmp: dict, criteria: dict[str, int] = E2E_CRITERIA) -> dict:
    g, f, u, noise = cmp["good"], cmp["false_answers"], cmp["unsupported_numbers"], cmp["noise"]
    hs = [
        _h("H1 good answers (answerable)", g["agent"] >= g["plain"] - criteria["H1_max_good_drop"],
           f"plain {g['plain']}, agent {g['agent']} of {cmp['n_answerable']}", f"agent >= plain - {criteria['H1_max_good_drop']}"),
        _h("H2 false answers (unanswerable)", f["agent"] <= f["plain"] + criteria["H2_max_false_answer_rise"],
           f"plain {f['plain']}, agent {f['agent']} of {cmp['n_unanswerable']}", f"agent <= plain + {criteria['H2_max_false_answer_rise']}"),
        _h("H3 unsupported numbers", u["agent"] <= u["plain"] + criteria["H3_max_unsupported_rise"],
           f"plain {u['plain']}, agent {u['agent']}", f"agent <= plain + {criteria['H3_max_unsupported_rise']}"),
        _h("H4 noise floor", noise["status_changes"] <= criteria["H4_max_noise_status_changes"],
           f"{noise['status_changes']} status change(s) among {noise['n']} questions with identical evidence "
           f"({noise['answer_text_changes']} answer-text change(s))", f"<= {criteria['H4_max_noise_status_changes']}"),
    ]
    cfg = cmp["config"]
    mismatch = (cfg["prompt_version"]["plain"] != cfg["prompt_version"]["agent"]
                or cfg["retrieval_mode"]["plain"] != cfg["retrieval_mode"]["agent"])
    if cmp["n_paired"] < criteria["n_expected"]:
        verdict = "INCOMPLETE"
    elif mismatch or not hs[3]["passed"]:
        verdict = "INCONCLUSIVE"
    elif all(h["passed"] for h in hs[:3]):
        verdict = "KEEP_DEFAULT_ON"
    else:
        verdict = "DEFAULT_OFF"
    return {"hypotheses": hs, "verdict": verdict, "config_mismatch": mismatch}


# --------------------------------------------------------------------------- follow-up scenarios
def build_followup_row(pair: dict, condition: str, outcome, chunks_by_id: dict, gold_question: dict, text: str) -> dict:
    res, run = outcome.result, outcome.run
    gold = gold_chunk_ids(gold_question, chunks_by_id)
    cited = {s.chunk_id for s in res.sources}
    evidence = [r.chunk.chunk_id for r in run.evidence]
    return {
        "id": f"{pair['id']}:{condition}", "run": "followup", "pair": pair["id"], "condition": condition,
        "question": text, "asked_as": outcome.asked_as, "status": res.status, "answer": res.answer,
        "reason": res.reason, "warnings": res.warnings, "gold_count": len(gold),
        "cited_gold": bool(gold & cited) if gold else None, "gold_in_evidence": bool(gold & set(evidence)) if gold else None,
        "sources": sorted(cited), "stop_reason": run.stop_reason, "decision_s": run.decision_s, "timings": res.timings,
        "expected_standalone": pair.get("expected_standalone", ""), "first_question": pair["first"]["question"],
    }


def run_followup_scenario(make_session: Callable[[], AgentSession], pair: dict, chunks_by_id: dict) -> list[dict]:
    """Three rows: 'first' (turn 1), 'memory' (the follow-up after turn 1, in the same session) and 'reset'
    (the same follow-up in a fresh session, which is what /reset gives: the memory is the only state)."""
    session = make_session()
    first = session.ask(pair["first"]["question"])
    memory = session.ask(pair["followup"])
    reset = make_session().ask(pair["followup"])
    return [build_followup_row(pair, "first", first, chunks_by_id, pair["first"], pair["first"]["question"]),
            build_followup_row(pair, "memory", memory, chunks_by_id, pair["gold"], pair["followup"]),
            build_followup_row(pair, "reset", reset, chunks_by_id, pair["gold"], pair["followup"])]


def followup_good(row: dict) -> bool:
    return row["status"] == STATUS_ANSWERED and has_answer_text(row.get("answer", "")) and bool(row.get("cited_gold"))


def summarize_followups_e2e(rows: list[dict]) -> dict:
    by_pair: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_pair.setdefault(r["pair"], {})[r["condition"]] = r
    pairs = {p: c for p, c in by_pair.items() if "memory" in c and "reset" in c and c["memory"]["gold_count"] > 0}
    items = [{"pair": p, "followup": c["memory"]["question"], "asked_as_with_memory": c["memory"]["asked_as"],
              "expected_standalone": c["memory"]["expected_standalone"],
              "memory": {"status": c["memory"]["status"], "good": followup_good(c["memory"]), "answer": c["memory"]["answer"]},
              "reset": {"status": c["reset"]["status"], "good": followup_good(c["reset"]), "answer": c["reset"]["answer"]}}
             for p, c in sorted(pairs.items())]
    return {"n_pairs": len(by_pair), "measurable": len(items),
            "memory_good": sum(1 for i in items if i["memory"]["good"]),
            "reset_good": sum(1 for i in items if i["reset"]["good"]),
            "gain": sum(1 for i in items if i["memory"]["good"] and not i["reset"]["good"]),
            "loss": sum(1 for i in items if i["reset"]["good"] and not i["memory"]["good"]),
            "items": items}


# --------------------------------------------------------------------------- report
def format_report(cmp: dict, hyp: dict, followups: dict | None, setup: dict | None = None) -> str:
    out = ["END-TO-END COMPARISON (phase 6e): plain pipeline vs agent S1 on the same questions",
           "criteria and decision rule fixed before the run", ""]
    out.append(f"{cmp['n_paired']} questions in both arms ({cmp['n_answerable']} answerable, {cmp['n_unanswerable']} unanswerable)")
    for h in hyp["hypotheses"]:
        out.append(f"[{'PASS' if h['passed'] else 'FAIL'}] {h['name']}: {h['observed']}  | required: {h['required']}")
    if hyp["config_mismatch"]:
        out.append(f"[FAIL] same configuration in both arms: {cmp['config']}")
    t, e = cmp["transitions"], cmp["evidence"]
    out.append(f"[info] evidence: identical in {e['same']}, changed by the agent in {e['changed']} question(s)")
    out.append(f"[info] outcome vs plain, all: {t['all']}; where the agent changed the evidence: {t['evidence_changed']}; "
               f"identical evidence (noise): {t['evidence_same']}")
    out.append(f"[info] decisions (group:kind): {cmp['decisions']}; stops {cmp['stops']}")
    lat = cmp["latency"]
    out.append(f"[info] total time per question: plain mean {lat['plain']['mean']} s (median {lat['plain']['median']}, "
               f"p90 {lat['plain']['p90']}); agent mean {lat['agent']['mean']} s (median {lat['agent']['median']}, "
               f"p90 {lat['agent']['p90']}); delta {lat['mean_delta_s']} s; decision phase median {lat['decision_phase']['median']} s")
    out.append(f"[info] repair retries: plain {cmp['retries']['plain']}, agent {cmp['retries']['agent']}; "
               f"wrong-source answers (answerable): plain {cmp['wrong_source']['plain']}, agent {cmp['wrong_source']['agent']}")
    if followups:
        out.append(f"[info] follow-ups: good answer with memory {followups['memory_good']}/{followups['measurable']} "
                   f"vs after reset {followups['reset_good']}/{followups['measurable']} "
                   f"(gain {followups['gain']}, loss {followups['loss']}); answer texts are judged by hand in the review file")
    for k, v in (setup or {}).items():
        out.append(f"[info] {k}: {v}")
    out += ["", f"VERDICT: {hyp['verdict']}  (KEEP_DEFAULT_ON needs H1-H3 and H4; INCONCLUSIVE if H4 fails or the arms differ)"]
    return "\n".join(out)


def _short(text: str | None, n: int = 160) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[:n].rstrip() + " ..."


def review_markdown(pairs: list[dict], followups: dict | None, header: str) -> str:
    md = ["# Agent end-to-end review", "", "```", header, "```", ""]
    changed = [p for p in pairs if not p["evidence_same"]]
    md += [f"## Questions where the agent changed the evidence ({len(changed)})", "",
           "| id | group | decision | query the model wrote | plain -> agent | plain answer | agent answer |", "|---|---|---|---|---|---|---|"]
    for p in changed:
        a = p["agent"]["agent"]
        md.append(f"| {p['id']} | {'answerable' if p['answerable'] else 'unanswerable'} | {decision_kind(a)} | "
                  f"{_short(a['effective_question'], 70)} | {p['plain_class']} -> {p['agent_class']} ({p['change']}) | "
                  f"{_short(p['plain'].get('answer'))} | {_short(p['agent'].get('answer'))} |".replace("\n", " "))
    worse = [p for p in pairs if p["change"] == "worsened"]
    md += ["", f"## Every question that got worse ({len(worse)}; evidence identical = noise)", ""]
    md += [f"- **{p['id']}** {p['plain_class']} -> {p['agent_class']}; evidence {'identical' if p['evidence_same'] else 'changed'}; "
           f"Q: {_short(p['agent']['question'], 100)}" for p in worse] or ["- none"]
    if followups:
        md += ["", "## Follow-ups: with memory vs after /reset (judge the answers by hand)", "",
               "| pair | follow-up | searched as (memory) | with memory | after reset | your verdict (memory answer correct? yes/no) |",
               "|---|---|---|---|---|---|"]
        for i in followups["items"]:
            md.append(f"| {i['pair']} | {i['followup']} | {i['asked_as_with_memory']} | {i['memory']['status']} / "
                      f"{'good' if i['memory']['good'] else 'not good'}: {_short(i['memory']['answer'], 110)} | "
                      f"{i['reset']['status']} / {'good' if i['reset']['good'] else 'not good'}: {_short(i['reset']['answer'], 110)} | |"
                      .replace("\n", " "))
    return "\n".join(md) + "\n"


def to_jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, ensure_ascii=False, default=str))
