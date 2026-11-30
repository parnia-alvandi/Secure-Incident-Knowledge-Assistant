# Phase 5e: structured output (prompt v3) and LLM time budget

Status: **prompt v3 evaluated and rejected; the time budget and the error diagnostics are kept.**
Default stays `answering.prompt_version: 1`.

## What was built

| Part | Where | Kept? |
|---|---|---|
| Wall-clock budget for all LLM calls of one question (`llm.max_total_s`, default 120 s, `null` = off); each call receives the time that is left; a repair attempt is skipped when less than 5 s remain | `pipeline.py`, `ollama_client.py`, `config.py` | yes |
| `LLMError` carries elapsed time, limit, pieces received, time to first piece | `ollama_client.py` | yes |
| Prompt version 3: JSON reply `{verdict, answer, sources}` via Ollama structured output (not streamed), strict parser, status `parse_error` | `prompt.py`, `parse.py`, `pipeline.py` | code kept, **not the default** |

Why a budget: in the phase-5d run one question (`WEB-04`) took 836.5 s although `llm.timeout_s` was 300.
The httpx timeout limits one wait for the next streamed piece, not the whole call. The cause of
that single slow generation was **not determined** (the log has no per-piece timing); in the v3 run
the same question took 39.9 s.

Smoke test (`scripts/smoke_structured.py`, installed `ollama` 0.6.3, server 0.40.16): structured output
accepted, `verdict` comes first, a cut-off reply reports `done_reason == "length"`, and a non-stream
call with `timeout=2` raised `ReadTimeout` after 2.0 s.

## Evaluation (80 questions, seed 42, `hybrid_rerank`, same questions as `e2e_hybrid_rerank`)

| Measure | v1 (`e2e_hybrid_rerank`) | v3 (`e2e_hybrid_rerank_v3`) |
|---|---|---|
| Unanswerable correctly refused | 40/40 | **31/40** (9 lost, sign test p=0.00) |
| Answerable answered with text | 23/40 | 35/40 (13 gained, 1 lost, p=0.00) |
| Gold chunk in prompt | 33/40 | 33/40 |
| Answers citing the gold chunk | 13/23 (57%) | 28/35 (80%) |
| Mean total time | 41.2 s | 33.7 s (p50 35.6 s) |
| JSON parse errors / LLM errors / repairs | n/a | 0 / 0 / 0 (80 LLM calls for 80 questions) |

Pre-registered criteria (fixed before the run):

| | Criterion | Result |
|---|---|---|
| F1 | correct refusals >= 38/40 | **fail** (31/40) |
| F2 | answerable answered with text >= 23/40 | pass (35/40) |
| F3 | questions needing repair <= 10/80 | pass (0) |
| F4 | answers citing gold >= 57% | pass (80%) |
| F5 | median total time <= 34.1 s | **fail** (35.6 s) |

Of the 9 wrongly answered unanswerable questions, 8 are `near_miss` and 1 is `out_of_scope`;
3 of the 9 contain numbers absent from the passages (automatic check only; answer texts were not reviewed here).

## Decision

v3 answers far more answerable questions and cites the right passage more often, but it gives up the
v1 property that **no unanswerable question was answered** (40/40 -> 31/40). For an incident-response
assistant a confident wrong answer is worse than a refusal, so v1 stays the default.
This trade-off is recorded as a known limitation of v1: 17 of 40 answerable questions end without an
answer (v1 answered 23/40 with text).

## Caveats

* The first five questions of the v3 run were also used in a smoke run and were fast (4-10 s), probably
  because of prompt caching in Ollama; the latency figures are therefore slightly optimistic.
* `max_total_s: 120` applies to v1 as well. No question came close to 120 s in the v3 run, so the
  deadline itself has only been verified by unit tests, not by a real slow generation.
* n = 40 per group; correctness of answer text is judged by hand, not automatically.
