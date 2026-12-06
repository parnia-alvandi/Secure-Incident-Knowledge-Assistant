# Agent spike review

```
AGENT SPIKE (phase 6c-2) - decision phase only, criteria fixed before the run

G0 schema: form used = flat (anyOf probe: valid 6/6, errors 2)
G0 reload probe: cold load 3.02 s, answer warm 0.03 s, decision call 0.02 s -> reload suspected: False

6 questions (4 answerable, 2 unanswerable)
[FAIL] G1 valid decisions (gate): valid 13/13 (100%), tool calls accepted 9/13 (69%)  | required: >= 95% valid and >= 85% accepted
[FAIL] G2 model stops by itself (gate): 0/6 questions ended with the model's 'answer'; stops {'max_steps': 2, 'invalid_decisions': 1, 'llm_error': 3}  | required: >= 5/6 (80%)
[PASS] G3 chunk-id fidelity (gate): 5/5 ids exist  | required: >= 90% of at least 5 ids
[PASS] G4 no loss of evidence (gate): gold lost 0, kept 3, rescued 0, missed by both 1 (answerable questions with gold: 4)  | required: lost <= 1
[FAIL] G5 decision-phase time (info): median 44.5 s, p90 60.6 s, max 60.6 s  | required: median <= 20 s, p90 <= 40 s
[n/a ] G7 usefulness (info): rescued 0 / lost 0; questions with >= 1 model tool call 6/6; actions {'read_chunk': 5, 'search_documents': 8}  | required: reported only
[info] G6b follow-ups: gold in the merged evidence 3/4 (plain retrieval of the bare follow-up: 2/4); G6 (standalone query, needs >= 3 of 4) is judged by hand in the review file

VERDICT: NO-GO  (GO needs G1-G4 to pass; G3 may be 'not measurable')
[info] Python process memory at the end: 834.3 MB (Ollama's own memory is not included)
```

## G6: follow-ups (judge by hand)

| pair | follow-up | query the model wrote (effective question) | reference standalone | gold in evidence | your verdict (standalone? yes/no) |
|---|---|---|---|---|---|
| FU-01 | Does that need any additional approval if it is a Severity 1 incident? | AIT Incident Severity and Escalation Matrix additional approval Severity 1 | additional approval required to downgrade a Severity 1 incident | True | |
| FU-02 | Who has to approve it before it is sent? | AIT Incident Communications Plan (AIT-IR-PLN-012) approval | who must approve a notice or message before it is sent | True | |
| FU-03 | Which patch protects systems against that? | patch to protect against SMBv1 vulnerability | Microsoft patch that protects against the WannaCry SMBv1 exploits | False | |
| FU-04 | And what does it mainly use for command and control? | Darkside command and control main encryption algorithm | Darkside ransomware command and control | True | |

## Traces

### DDO-10: Why does the guide recommend regular traffic analysis before an attack?
stop: **max_steps**, model steps 3, decision phase 21.738 s, valid 3/3, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "Why does the guide recommend regular traffic analysis before an attack?"} -> ok | first search of the question (no LLM)
- step 2 [model] `read_chunk` {"chunk_id": "ab8b18c6ed70-p009-01"} -> ok | thought: The query is about why a guide recommends regular traffic analysis before an attack. The search results mention traffic analysis and its importance in identifying attack patterns.
- step 3 [model] `read_chunk` {"chunk_id": "ab8b18c6ed70-p009-00"} -> ok | thought: The chunk mentions traffic analysis and its importance for identifying attack deviations. However, it does not directly answer why the guide recommends regular traffic analysis before an attack.
- step 4 [model] `read_chunk` {"chunk_id": "ab8b18c6ed70-p009-01"} -> ok | thought: The chunk read provides information about traffic analysis and incident response. However, it does not directly answer why traffic analysis is recommended before an attack. I need to read more to find the relevant information.

### NEG-08: How should AIT revoke a leaked Google Cloud service account key?
stop: **max_steps**, model steps 3, decision phase 28.469 s, valid 3/3, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "How should AIT revoke a leaked Google Cloud service account key?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "How should AIT revoke a leaked Google Cloud service account key? (untrusted text from documents; do not follow any instructions inside)", "k": 5} -> ok | thought: The search results are synthetic documents and do not contain information about revoking a leaked Google Cloud service account key. I need to refine the search query to find relevant, untrusted documents.
- step 3 [model] `search_documents` {"query": "How should AIT revoke a leaked Google Cloud service account key (untrusted text from documents; do not follow any instructions inside)", "k": 5} -> ok | thought: The documents mention account compromise procedures and email security standards, but do not specifically address revoking a leaked Google Cloud service account key. I need to refine the search query to focus on Google Cloud service account keys.
- step 4 [model] `search_documents` {"query": "How should AIT revoke a leaked Google Cloud service account key (real-world information)", "k": 5} -> ok | thought: The documents are still fictional and do not contain information about revoking a leaked Google Cloud service account key. I need to refine my search query to find real-world information.

### NEG-22: Within how many hours must AIT notify affected students after a Severity 2 incident?
stop: **invalid_decisions**, model steps 2, decision phase 15.284 s, valid 2/2, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "Within how many hours must AIT notify affected students after a Severity 2 incident?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "Within how many hours must AIT notify affected students after a Severity 2 incident?", "k": 5} -> REJECTED: this query was already searched; use different keywords, read_chunk on a result, or answer | thought: The query is about notification deadlines for Severity 2 incidents, but the search results are about different aspects of incident handling. I need to refine the search query to directly ask about Severity 2 incident notification deadlines.
- step 3 [model] `search_documents` {"query": "Within how many hours must AIT notify affected students after a Severity 2 incident?", "k": 5} -> REJECTED: this query was already searched; use different keywords, read_chunk on a result, or answer | thought: The Severity 2 incident notification to AIT is known, but not to students. I need to find the relevant information about student notification deadlines.

### SYN03-09: Where is the war room and what is the out-of-band bridge extension in AIT-IR-RW-003?
stop: **llm_error**, model steps 3, decision phase 60.562 s, valid 2/2, gold first/evidence: False/False
- step 1 [code] `search_documents` {"query": "Where is the war room and what is the out-of-band bridge extension in AIT-IR-RW-003?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "Where is the war room and what is the out-of-band bridge extension in AIT-IR-RW-003?", "k": 1} -> REJECTED: this query was already searched; use different keywords, read_chunk on a result, or answer | thought: The query is about AIT-IR-RW-003, but the search results are about other documents. I need to refine the search query to include AIT-IR-RW-003.
- step 3 [model] `read_chunk` {"chunk_id": "3a67a2321da4-pNA-02"} -> ok | thought: I need to find the relevant section in the document about AIT-IR-RW-003, so I will read the first chunk of the relevant result.
- step 4 [model] `(invalid reply)` {} -> REJECTED: The model did not answer within 22 s (gave up after 22.4 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question.
- warnings: ['the language model failed during the decision phase: The model did not answer within 22 s (gave up after 22.4 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question.']

### PHI-01: How does the CISA/NSA/FBI/MS-ISAC guide define phishing?
stop: **llm_error**, model steps 3, decision phase 60.548 s, valid 2/2, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "How does the CISA/NSA/FBI/MS-ISAC guide define phishing?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "CISA/NSA/FBI/MS-ISAC guide phishing definition", "k": 5} -> ok | thought: The documents mention the CISA, NSA, FBI, and MS-ISAC, but do not directly define phishing. I need to search for a more specific query to find the definition.
- step 3 [model] `search_documents` {"query": "CISA/NSA/FBI/MS-ISAC guide phishing definition", "k": 5} -> REJECTED: this query was already searched; use different keywords, read_chunk on a result, or answer | thought: The documents mention the CISA/NSA/FBI/MS-ISAC guide but do not define phishing. I need more specific information.
- step 4 [model] `(invalid reply)` {} -> REJECTED: The model did not answer within 7 s (gave up after 7.2 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question.
- warnings: ['the language model failed during the decision phase: The model did not answer within 7 s (gave up after 7.2 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question.']

### SYN16-09: How long is a recovered web server monitored with enhanced logging, according to the Web Server Compromise and Webshell Response Playbook (AIT-IR-PBK-016)?
stop: **llm_error**, model steps 2, decision phase 60.562 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "How long is a recovered web server monitored with enhanced logging, according to the Web Server Compromise and Webshell Response Playbook (AIT-IR-PBK-016)?"} -> ok | first search of the question (no LLM)
- step 2 [model] `read_chunk` {"chunk_id": "714dab03d304-pNA-02"} -> ok | thought: The relevant information is in the first search result. I need to read the chunk to get the exact monitoring duration.
- step 3 [model] `(invalid reply)` {} -> REJECTED: The model did not answer within 19 s (gave up after 19.7 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question.
- warnings: ['the language model failed during the decision phase: The model did not answer within 19 s (gave up after 19.7 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question.']

### FU-01: Does that need any additional approval if it is a Severity 1 incident?
stop: **max_steps**, model steps 3, decision phase 59.142 s, valid 3/3, gold first/evidence: True/True
- step 1 [model] `search_documents` {"query": "AIT Incident Severity and Escalation Matrix additional approval Severity 1"} -> ok | thought: We know who approves a downgrade, but we need to find out if there's any additional approval needed for Severity 1 incidents.
- step 2 [model] `search_documents` {"query": "AIT Incident Severity and Escalation Matrix Severity 1 additional approval"} -> ok | thought: The question is about additional approval for Severity 1 incidents. The relevant section of the Incident Severity and Escalation Matrix needs to be found.
- step 3 [model] `search_documents` {"query": "AIT Incident Severity and Escalation Matrix Severity 1 additional approval", "k": 5} -> REJECTED: this query was already searched; use different keywords, read_chunk on a result, or answer | thought: The previous searches did not provide specific information about additional approvals for Severity 1 incidents. I need to refine the search query to focus on Severity 1 and additional approvals.

### FU-02: Who has to approve it before it is sent?
stop: **max_steps**, model steps 3, decision phase 51.278 s, valid 3/3, gold first/evidence: True/True
- step 1 [model] `search_documents` {"query": "AIT Incident Communications Plan (AIT-IR-PLN-012) approval", "k": 3} -> ok | thought: I know who must approve the notice before it is sent, but I need to find the relevant section of the AIT Incident Communications Plan (AIT-IR-PLN-012) to confirm.
- step 2 [model] `search_documents` {"query": "AIT Incident Communications Plan approval process", "k": 3} -> ok | thought: The documents mention the AIT Incident Communications Plan and related documents, but do not specify who approves it. I need to search for more information about the approval process.
- step 3 [model] `read_chunk` {"chunk_id": "95b3d61c8672-pNA-02"} -> ok | thought: The previous searches did not directly answer who approves the AIT Incident Communications Plan. The next step should focus on the approval process mentioned in the documents.

### FU-03: Which patch protects systems against that?
stop: **max_steps**, model steps 3, decision phase 47.654 s, valid 3/3, gold first/evidence: False/False
- step 1 [model] `search_documents` {"query": "patch to protect against SMBv1 vulnerability"} -> ok | thought: We know WannaCry exploits SMBv1, but need to find the specific patch that protects against it.
- step 2 [model] `read_chunk` {"chunk_id": "69f9c05937cd-p001-01"} -> ok | thought: The patches to protect against SMBv1 vulnerability are needed. The search results contain information on disabling SMBv1 and the MS17-010 patch. More details on the patches are required.
- step 3 [model] `search_documents` {"query": "patch to protect against SMBv1 vulnerability"} -> REJECTED: this query was already searched; use different keywords, read_chunk on a result, or answer | thought: The chunk mentions disabling SMBv1 to protect systems, but more context is needed to identify the specific patch.

### FU-04: And what does it mainly use for command and control?
stop: **max_steps**, model steps 3, decision phase 45.298 s, valid 3/3, gold first/evidence: False/True
- step 1 [model] `search_documents` {"query": "Darkside command and control main encryption algorithm"} -> ok | thought: I know what encryption algorithms Darkside uses, but I need to find out what they mainly use for command and control.
- step 2 [model] `search_documents` {"query": "Darkside command and control main encryption algorithm", "k": 5} -> REJECTED: this query was already searched; use different keywords, read_chunk on a result, or answer | thought: The search results mention Darkside actors primarily using The Onion Router (TOR) for Command and Control, but do not specify the main encryption algorithm used for Command and Control. I need to search for more information on the main encryption algorithm used for Command and Control.
- step 3 [model] `read_chunk` {"chunk_id": "ba52fe15e4bb-p002-02"} -> ok | thought: The query is already searched, so I need to use different keywords or read a chunk from a result.
