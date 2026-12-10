# Agent end-to-end review

```
END-TO-END COMPARISON (phase 6e): plain pipeline vs agent S1 on the same questions
criteria and decision rule fixed before the run

80 questions in both arms (40 answerable, 40 unanswerable)
[PASS] H1 good answers (answerable): plain 14, agent 15 of 40  | required: agent >= plain - 2
[PASS] H2 false answers (unanswerable): plain 0, agent 0 of 40  | required: agent <= plain + 2
[PASS] H3 unsupported numbers: plain 4, agent 4  | required: agent <= plain + 2
[PASS] H4 noise floor: 1 status change(s) among 67 questions with identical evidence (3 answer-text change(s))  | required: <= 2
[info] evidence: identical in 67, changed by the agent in 13 question(s)
[info] outcome vs plain, all: {'improved': 1, 'worsened': 0, 'same': 79}; where the agent changed the evidence: {'improved': 1, 'worsened': 0, 'same': 12}; identical evidence (noise): {'improved': 0, 'worsened': 0, 'same': 67}
[info] decisions (group:kind): {'ans:finish': 6, 'ans:new_query': 10, 'ans:repeat': 24, 'unans:finish': 10, 'unans:new_query': 12, 'unans:repeat': 18}; stops {'no_progress': 42, 'finish': 16, 'max_steps': 22}
[info] total time per question: plain mean 34.3 s (median 33.6, p90 40.1); agent mean 52.2 s (median 53.4, p90 60.8); delta 17.9 s; decision phase median 19.4 s
[info] repair retries: plain 27, agent 26; wrong-source answers (answerable): plain 10, agent 10
[info] follow-ups: good answer with memory 1/8 vs after reset 3/8 (gain 0, loss 2); answer texts are judged by hand in the review file
[info] profile: s1
[info] model: qwen2.5:3b-instruct
[info] retrieval_mode: hybrid_rerank
[info] prompt_version: 1
[info] agent: {'max_steps': 1, 'max_total_s': 45, 'decision_tokens': 120, 'history_turns': 3, 'search_k': 5, 'snippet_chars': 220, 'read_chars': 800, 'schema_form': 'anyof'}
[info] python_rss_mb: 331.7
[info] ollama_rss_mb: 80.9

VERDICT: KEEP_DEFAULT_ON  (KEEP_DEFAULT_ON needs H1-H3 and H4; INCONCLUSIVE if H4 fails or the arms differ)

--- plain arm (eval_baseline) ---
Questions evaluated: 80 (40 unanswerable, 40 answerable)

UNANSWERABLE: correct refusals 39/40 (98%); wrongly answered 0/40 (0%); errors 1
   near_miss     refused 20/20 (100%); answered 0/20 (0%); unverified 0/20 (0%)
   out_of_scope  refused 19/20 (95%); answered 0/20 (0%); unverified 0/20 (0%)
   answered although unanswerable, WITH real answer text: 0; and with numbers absent from the passages: 0
   replies without answer text (citation markers only / no_answer): 0

ANSWERABLE: answered 24/40 (60%); wrongly refused 13/40 (32%); unverified 1/40 (2%); no_answer 2/40 (5%); errors 0; json parse errors 0
   replies without answer text (citation markers only / no_answer): 2/40 (5%)
   answered WITH real answer text: 24/40 (60%)
   gold passage in the prompt (retrieval top-k): 33/40 (82%)
   among answered: cites the gold passage 14/24 (58%) (with real text: 14/24 (58%)); numbers not found in the passages 4/24 (17%)
   repair retries used on 27 question(s); their final status: answered 10, insufficient_evidence 14, no_answer 2, unverified 1

LATENCY (s, whole question): mean 34.3  p50 33.6  p90 40.1 | LLM calls 79 | prefill 334.0 tok/s

Answer TEXT correctness is judged by hand: see the review file.
--- agent arm ---
Questions evaluated: 80 (40 unanswerable, 40 answerable)

UNANSWERABLE: correct refusals 40/40 (100%); wrongly answered 0/40 (0%); errors 0
   near_miss     refused 20/20 (100%); answered 0/20 (0%); unverified 0/20 (0%)
   out_of_scope  refused 20/20 (100%); answered 0/20 (0%); unverified 0/20 (0%)
   answered although unanswerable, WITH real answer text: 0; and with numbers absent from the passages: 0
   replies without answer text (citation markers only / no_answer): 0

ANSWERABLE: answered 25/40 (62%); wrongly refused 11/40 (28%); unverified 1/40 (2%); no_answer 3/40 (8%); errors 0; json parse errors 0
   replies without answer text (citation markers only / no_answer): 3/40 (8%)
   answered WITH real answer text: 25/40 (62%)
   gold passage in the prompt (retrieval top-k): 33/40 (82%)
   among answered: cites the gold passage 15/25 (60%) (with real text: 15/25 (60%)); numbers not found in the passages 4/25 (16%)
   repair retries used on 26 question(s); their final status: answered 11, insufficient_evidence 11, no_answer 3, unverified 1

LATENCY (s, whole question): mean 33.0  p50 35.0  p90 40.8 | LLM calls 80 | prefill 698.1 tok/s

Answer TEXT correctness is judged by hand: see the review file.
```

## Questions where the agent changed the evidence (13)

| id | group | decision | query the model wrote | plain -> agent | plain answer | agent answer |
|---|---|---|---|---|---|---|
| SYN11-09 | answerable | new_query | Within what time does the CISO inform the Vice President for Operation ... | refused -> good (improved) | Not stated in the document collection (insufficient evidence). | [CISO informs the Vice President for Operations within 1 hour for a Severity 1 incident, according to [1].] |
| NEG-32 | unanswerable | new_query | What monthly price does the CISA DDoS guide give for a DDoS mitigation ... | refused -> refused (same) | Not stated in the document collection (insufficient evidence). | Not stated in the document collection (insufficient evidence). |
| NEG-08 | unanswerable | new_query | How should AIT revoke a leaked Google Cloud service account key? | refused -> refused (same) |  | Not stated in the document collection (insufficient evidence). |
| NEG-39 | unanswerable | new_query | What maximum log file size in gigabytes does NIST SP 800-92 require be ... | refused -> refused (same) | Not stated in the document collection (insufficient evidence). | Not stated in the document collection (insufficient evidence). |
| NEG-06 | unanswerable | new_query | What is a data subject's right to erasure after a security incident? | refused -> refused (same) | Not stated in the document collection (insufficient evidence). | Not stated in the document collection (insufficient evidence). |
| NEG-22 | unanswerable | new_query | Within how many hours must AIT notify affected students after a Severi ... | refused -> refused (same) | Not stated in the document collection (insufficient evidence). | Not stated in the document collection (insufficient evidence). |
| DDO-09 | answerable | new_query | What is the purpose of a Captcha challenge according to the guide? | wrong_source -> wrong_source (same) | [4] The purpose of a Captcha challenge, according to the guide, is to help differentiate between human users and automated bots, which helps prevent DDoS attack ... | [4] The purpose of a Captcha challenge, according to the guide, is to help differentiate between human users and automated bots, which helps prevent DDoS attack ... |
| NEG-19 | unanswerable | new_query | What are the rules for mantraps and turnstiles at the AIT data center ... | refused -> refused (same) | Not stated in the document collection (insufficient evidence). | Not stated in the document collection (insufficient evidence). |
| DDO-07 | answerable | new_query | Where does the guide say reflection DDoS attacks typically originate? | wrong_source -> wrong_source (same) | [3] Reflection DDoS attacks typically originate from legitimate public servers. [3] | [3] Reflection DDoS attacks typically originate from legitimate public servers. [3] |
| NEG-38 | unanswerable | new_query | For how many days does NIST SP 800-92 say security logs must be retain ... | refused -> refused (same) | Not stated in the document collection (insufficient evidence). | Not stated in the document collection (insufficient evidence). |
| NEG-31 | unanswerable | new_query | At what traffic volume in Gbps does the CISA DDoS guide classify an at ... | refused -> refused (same) | Not stated in the document collection (insufficient evidence). | Not stated in the document collection (insufficient evidence). |
| FGP-03 | answerable | new_query | To which incidents does the CISA Incident Response Playbook apply? | wrong_source -> wrong_source (same) | The CISA Incident Response Playbook applies to incidents that involve confirmed malicious cyber activity for which a major incident has been declared or not yet ... | Use this playbook for incidents that involve confirmed malicious cyber activity for which a major incident has been declared or not yet been reasonably ruled ou ... |
| NEG-26 | unanswerable | new_query | What is the maximum downtime allowed during a web server rebuild? | refused -> refused (same) | Not stated in the document collection (insufficient evidence). | Not stated in the document collection (insufficient evidence). |

## Every question that got worse (0; evidence identical = noise)

- none

## Follow-ups: with memory vs after /reset (judge the answers by hand)

| pair | follow-up | searched as (memory) | with memory | after reset | your verdict (memory answer correct? yes/no) |
|---|---|---|---|---|---|
| FU-01 | Does that need any additional approval if it is a Severity 1 incident? | Does a Severity 1 incident require any additional approval? | insufficient_evidence / not good: Not stated in the document collection (insufficient evidence). | insufficient_evidence / not good: Not stated in the document collection (insufficient evidence). | |
| FU-02 | Who has to approve it before it is sent? | Who approves the notice to affected users before sending? | insufficient_evidence / not good: Not stated in the document collection (insufficient evidence). | insufficient_evidence / not good: Not stated in the document collection (insufficient evidence). | |
| FU-03 | Which patch protects systems against that? | patch for WannaCry exploit NCCIC fact sheet | answered / not good: [1] Patches to address the vulnerabilities identified in Microsoft Security Bulletin MS17-010 are available fo ... | insufficient_evidence / not good: Not stated in the document collection (insufficient evidence). | |
| FU-04 | And what does it mainly use for command and control? | What methods does Darkside ransomware use for command and control? | insufficient_evidence / not good: Not stated in the document collection (insufficient evidence). | insufficient_evidence / not good: Not stated in the document collection (insufficient evidence). | |
| FU-05 | And if we are still on Java 7, which version should we move to? | Java 7 version transition and recommended Java version | answered / good: [1] [2] recommends upgrading Java 7 to Log4j version 2.12.3. For Java 8, the recommended version is 2.17.0. | answered / good: For environments using Java 7, upgrade to Log4j version 2.12.3 (released December 21, 2021). [1] | |
| FU-06 | And where should I report it to CISA? | CISA reporting guidelines and procedures | unverified / not good: [CISA Federal Incident Notification Guidelines, OMB M-20-04, FISMA, PPD-41, CISA Act of 2019, FING, EO 14029, ... | no_answer / not good:  | |
| FU-07 | And for Tier 2 and Tier 3? | Within how many hours must Tier 2 and Tier 3 suppliers notify AIT of an incident? | insufficient_evidence / not good: Not stated in the document collection (insufficient evidence). | answered / good: [Tier 2 and Tier 3] must notify AIT within 24 hours [1]. Notifications are made by phone to the SOC duty line ... | |
| FU-08 | When does it go up to Severity 1? | When does a confirmed webshell on an internet-facing server escalate to Severity 1 according to AIT-IR-PBK-016? | answered / not good: A confirmed webshell on any internet-facing server is rated Severity 2 under the Incident Severity and Escalat ... | answered / good: [2] and [2][3] indicate that a confirmed webshell on any internet-facing server is rated Severity 2 under the ... | |
