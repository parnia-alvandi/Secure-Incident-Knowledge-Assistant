# Demo (Task 4)

A short, repeatable demo of the Secure Incident Knowledge Assistant. It shows the three things the
task asks for: a tool call inside the ReAct cycle, an evidence-based answer with source title and
excerpt, and an unanswerable question. A fourth step shows session memory.

The demo questions were fixed **before** recording, from questions whose behavior was already
measured in the phase 6e evaluation (both the plain pipeline and the agent answered them the same
way). The transcripts in `docs/demo/` are the real output of the run; nothing is edited.

## Before you start

```powershell
.\venv\Scripts\Activate.ps1
ollama list                      # qwen2.5:3b-instruct must be present; the Ollama server must be running
```

Run on mains power. On this CPU one question takes about 50 to 60 seconds with the agent
(about 20 s decision + 30 s answer); the first question also loads the models.

## Steps 1 and 2: recorded automatically

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_demo.ps1
```

(Windows blocks unsigned scripts by default; `-ExecutionPolicy Bypass` applies only to this one call.)

1. **Tool call + evidence-based answer.**
   *"Who decides whether an incident is a personal data breach that must be notified, according to
   the AIT Incident Communications Plan (AIT-IR-PLN-012)?"*
   With `--trace` the output shows the cycle: the first `search_documents` call (made by the code
   with the user's question), the model's decision (**Reason**: a short `thought`; **Act**: a
   `search_documents` call with its own query, or `finish`), the **Observe** step (the tool result),
   and the final answer with `[n]` citations, source title, location and excerpt.
   Expected from phase 6e: ANSWERED, the Data Protection Officer (DPO), cited from the
   communications plan.

2. **Unanswerable question.**
   *"Which commercial EDR product does the NSA recommend for detecting web shells?"*
   The collection contains the NSA/ASD web shell sheet, but it names no product. Expected:
   INSUFFICIENT EVIDENCE, with no invented product or source.

## Step 3: session memory (interactive, about 3 minutes)

```powershell
python scripts\ask.py --trace
```

(If interactive mode does not accept `--trace`, run `python scripts\ask.py`; the answers are the same.)

Type, one after the other:

1. `What does the NCCIC fact sheet say WannaCry attempts to exploit?`
2. `Which patch protects systems against that?`
3. `/reset`
4. `Which patch protects systems against that?`

What phase 6e recorded for exactly these turns (pair FU-03):

| turn | searched as | status | answer |
|---|---|---|---|
| 1 | the question itself | INSUFFICIENT EVIDENCE | (the 3B model refused, although the fact sheet was retrieved) |
| 2, with memory | `patch for WannaCry exploit NCCIC fact sheet` | ANSWERED | the patches for Microsoft Security Bulletin **MS17-010** |
| 4, after `/reset` | the question itself | INSUFFICIENT EVIDENCE | "that" cannot be resolved without the earlier turn |

The memory effect is visible in turn 2: the model used the remembered turn to rewrite "that" into
a standalone query. Turn 1 shows a known weakness (a refusal of an answerable question); say so
openly rather than skipping it. A second pair that can be used: *"When was Log4Shell disclosed,
and which Log4j versions does it affect, according to AA21-356A?"* followed by *"And if we are
still on Java 7, which version should we move to?"* (6e: Log4j 2.12.3; also answered after reset).

## Recorded run (Task 4)

The transcripts in `docs/demo/` match the expectations above:

- `01_tool_call_evidence_answer.txt`: the model chose `search_documents` with its own query
  (Reason: check the DPO in the communications plan), then ANSWERED: the Data Protection Officer,
  cited from *Incident Communications Plan (SYNTHETIC)* with the supporting excerpt. Total 59 s.
- `02_unanswerable.txt`: the model chose `finish`; status INSUFFICIENT EVIDENCE; the closest
  passages are shown for transparency and none names a product. Total 45 s.
- `03_memory_followup.txt`: turn 1 INSUFFICIENT EVIDENCE although the right passage was ranked
  first (known answer-step weakness); turn 2 searched as `patch for WannaCry exploit NCCIC fact
  sheet` and ANSWERED MS17-010; after `/reset` the same follow-up retrieved the generic NIST patch
  guide and was answered INSUFFICIENT EVIDENCE.

## What to say about limitations (honest framing)

- The agent is bounded: one model decision per question (`agent.max_steps: 1`), menu
  `search_documents` / `finish`. `read_chunk` and `get_source_info` are implemented, read-only and
  tested, but not offered to the model (see README, section 13).
- The 3B model on CPU sometimes refuses an answerable question even when the right passage was
  retrieved; it does not answer unanswerable ones (0 of 40 in phase 6e).
- If the result of a recorded run differs from the expectation above, keep the transcript as it
  is and report it; do not re-run until it "looks right".
