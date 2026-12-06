# Agent spike review

```
AGENT SPIKE (phase 6c-2) - decision phase only, criteria fixed before the run

G0 schema: form used = anyof (anyOf probe: valid 6/6, errors 0, budget timeouts 2)
G0 reload probe: cold load 1.72 s, answer warm 0.01 s, decision call 0.01 s -> reload suspected: False

20 questions (14 answerable, 6 unanswerable)
[FAIL] G1 valid decisions (gate): valid 34/34 (100%), tool calls accepted 25/30 (83%)  | required: >= 95% valid and >= 85% accepted
[FAIL] G2 model stops by itself (gate): 4/20 questions ended with the model's own 'finish'; stops {'finish': 4, 'no_progress': 5, 'time_budget': 11}  | required: >= 16/20 (80%)
[PASS] G3 chunk-id fidelity (gate): 15/15 ids exist  | required: >= 90% of at least 5 ids
[PASS] G4 no loss of evidence (gate): gold lost 0, kept 13, rescued 0, missed by both 1 (answerable questions with gold: 14)  | required: lost <= 1
[FAIL] G5 decision-phase time (info): median 59.8 s, p90 61.0 s, max 61.1 s  | required: median <= 20 s, p90 <= 40 s
[n/a ] G7 usefulness (info): rescued 0 / lost 0; questions with >= 1 model tool call 19/20; actions {'get_source_info': 1, 'search_documents': 15, 'finish': 4, 'read_chunk': 14}  | required: reported only
[info] decision calls cut short by the time budget: 10 (counted as time_budget stops, not as model errors)
[info] G6b follow-ups: gold in the merged evidence 4/4 (plain retrieval of the bare follow-up: 2/4); G6 (standalone query, needs >= 3 of 4) is judged by hand in the review file

VERDICT: NO-GO  (GO needs G1-G4 to pass; G3 may be 'not measurable')
[info] Python process memory at the end: 858.0 MB (Ollama's own memory is not included)
```

## G6: follow-ups (judge by hand)

| pair | follow-up | query the model wrote (effective question) | reference standalone | gold in evidence | your verdict (standalone? yes/no) |
|---|---|---|---|---|---|
| FU-01 | Does that need any additional approval if it is a Severity 1 incident? | Severity 1 incident additional approval downgrade AIT Incident Severity and Escalation Matrix | additional approval required to downgrade a Severity 1 incident | True | |
| FU-02 | Who has to approve it before it is sent? | AIT Incident Communications Plan approval | who must approve a notice or message before it is sent | True | |
| FU-03 | Which patch protects systems against that? | patch protects SMBv1 vulnerability WannaCry | Microsoft patch that protects against the WannaCry SMBv1 exploits | True | |
| FU-04 | And what does it mainly use for command and control? | Darkside ransomware command and control methods | Darkside ransomware command and control | True | |

## Traces

### N83-05: What is the most commonly used technical control for malware threat mitigation, according to NIST SP 800-83r1?
stop: **finish**, model steps 3, decision phase 31.37 s, valid 3/3, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "What is the most commonly used technical control for malware threat mitigation, according to NIST SP 800-83r1?"} -> ok | first search of the question (no LLM)
- step 2 [model] `get_source_info` {"chunk_id": "c9fbc3e92aab-p021-01"} -> ok | thought: The most commonly used technical control for malware threat mitigation is identified as antivirus software, according to the second and third documents.
- step 3 [model] `search_documents` {"query": "most commonly used technical control for malware threat mitigation NIST SP 800-83r1", "k": 2} -> ok | thought: The most commonly used technical control for malware threat mitigation is identified as antivirus software, according to the document. I need to confirm this information from other sources if necessary.
- step 4 [model] `finish` {} -> ok | thought: The second search result confirms that antivirus software is the most commonly used technical control for malware threat mitigation, as stated in NIST SP 800-83r1.

### SYN05-03: What is the critical traffic threshold in AIT-IR-DD-005?
stop: **finish**, model steps 1, decision phase 4.884 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "What is the critical traffic threshold in AIT-IR-DD-005?"} -> ok | first search of the question (no LLM)
- step 2 [model] `finish` {} -> ok | thought: The critical traffic threshold is mentioned in the first document. No further searches are needed as the answer is found.

### SYN08-03: Within how long are emergency patches for actively exploited vulnerabilities deployed under AIT-IR-PM-008?
stop: **no_progress**, model steps 2, decision phase 24.834 s, valid 2/2, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "Within how long are emergency patches for actively exploited vulnerabilities deployed under AIT-IR-PM-008?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "emergency patches for actively exploited vulnerabilities within 48 hours"} -> ok | thought: The document mentions emergency patches for actively exploited vulnerabilities are deployed within 48 hours. Search for more details on this.
- step 3 [model] `search_documents` {"query": "emergency patches for actively exploited vulnerabilities within 48 hours", "k": 5} -> REJECTED: repeated action (no progress) | thought: The query is still relevant but more specific answers are found. Search for the exact phrase 'emergency patches for actively exploited vulnerabilities'. | no progress

### NEG-37: Which patch management product does NIST SP 800-40r4 recommend?
stop: **time_budget**, model steps 3, decision phase 60.989 s, valid 2/2, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "Which patch management product does NIST SP 800-40r4 recommend?"} -> ok | first search of the question (no LLM)
- step 2 [model] `read_chunk` {"chunk_id": "351f4a828d6c-p001-00"} -> ok | thought: The query is about NIST SP 800-40r4 recommendation for a patch management product. The first result mentions NIST SP 800-40r4, which is relevant. I need to read more of this passage to find the specific recommendation.
- step 3 [model] `search_documents` {"query": "NIST SP 800-40r4 recommended patch management product", "k": 5} -> ok | thought: The document mentions NIST SP 800-40r4 but does not specify the recommended patch management product.
- step 4 [model] `(llm error)` {} -> REJECTED: The model did not answer within 12 s (gave up after 12.9 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question. | timeout
- warnings: ['the decision time budget ran out during a model call']

### SYN13-03: Who may not facilitate the review meeting, according to the AIT Post-Incident Review Template (AIT-IR-TPL-013)?
stop: **time_budget**, model steps 2, decision phase 61.112 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "Who may not facilitate the review meeting, according to the AIT Post-Incident Review Template (AIT-IR-TPL-013)?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "AIT Post-Incident Review Template review facilitator"} -> ok | thought: The documents mention the AIT Post-Incident Review Template but do not directly answer who may not facilitate the review meeting.
- step 3 [model] `(llm error)` {} -> REJECTED: The model did not answer within 16 s (gave up after 17.2 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question. | timeout
- warnings: ['the decision time budget ran out during a model call']

### L4S-05: When did exploitation of Log4Shell begin, according to public reporting cited in AA21-356A?
stop: **time_budget**, model steps 2, decision phase 58.79 s, valid 2/2, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "When did exploitation of Log4Shell begin, according to public reporting cited in AA21-356A?"} -> ok | first search of the question (no LLM)
- step 2 [model] `read_chunk` {"chunk_id": "c6fef5f63789-p003-02"} -> ok | thought: The relevant information is in the passages, but I need to find the exact date of the beginning of exploitation.
- step 3 [model] `read_chunk` {"chunk_id": "c6fef5f63789-p003-03"} -> ok | thought: Read the next chunk to get more context about the exploitation start date.

### NEG-21: What acknowledgement time does AIT require for Severity 5 incidents?
stop: **no_progress**, model steps 1, decision phase 20.069 s, valid 1/1, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "What acknowledgement time does AIT require for Severity 5 incidents?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "What acknowledgement time does AIT require for Severity 5 incidents?"} -> REJECTED: repeated action (no progress) | thought: The query is about Severity 5 incidents, but the documents mention Severity 3 and 4 only. Need to search for Severity 5. | no progress

### SYN02-03: How quickly are workstations isolated after an outbreak declaration in AIT-IR-MW-002?
stop: **no_progress**, model steps 2, decision phase 43.008 s, valid 2/2, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "How quickly are workstations isolated after an outbreak declaration in AIT-IR-MW-002?"} -> ok | first search of the question (no LLM)
- step 2 [model] `read_chunk` {"chunk_id": "7306e33323af-pNA-00"} -> ok | thought: The search results are about different procedures, but the first one mentions workstations isolation after an outbreak declaration.
- step 3 [model] `read_chunk` {"chunk_id": "7306e33323af-pNA-00"} -> REJECTED: repeated action (no progress) | thought: The chunk mentions workstations being isolated within 15 minutes of declaration. More context is needed to confirm this. | no progress

### NEG-17: How does AIT secure Modbus communications on its laboratory control systems?
stop: **no_progress**, model steps 2, decision phase 48.982 s, valid 2/2, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "How does AIT secure Modbus communications on its laboratory control systems?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "AIT Modbus communications security", "k": 5} -> ok | thought: The documents do not mention Modbus or AIT's security measures. I need to refine the search query to include these terms.
- step 3 [model] `search_documents` {"query": "AIT Modbus communications security", "k": 5} -> REJECTED: repeated action (no progress) | thought: The documents do not mention Modbus security. I need to refine the search query to include Modbus. | no progress

### SYN03-03: What approval does a ransom payment require in AIT-IR-RW-003?
stop: **time_budget**, model steps 3, decision phase 60.886 s, valid 2/2, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "What approval does a ransom payment require in AIT-IR-RW-003?"} -> ok | first search of the question (no LLM)
- step 2 [model] `read_chunk` {"chunk_id": "3a67a2321da4-pNA-00"} -> ok | thought: The query is about AIT-IR-RW-003 and requires approval for ransom payments. The first result seems relevant.
- step 3 [model] `read_chunk` {"chunk_id": "6f1d448c5fb3-pNA-02"} -> ok | thought: The relevant information is in the first chunk. Next, I need to read the neighboring chunks for more context.
- step 4 [model] `(llm error)` {} -> REJECTED: The model did not answer within 17 s (gave up after 18.2 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question. | timeout
- warnings: ['the decision time budget ran out during a model call']

### FGP-05: Which incident response phases does the CISA Incident Response Playbook follow, as defined in NIST SP 800-61 Rev. 2?
stop: **time_budget**, model steps 2, decision phase 60.867 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "Which incident response phases does the CISA Incident Response Playbook follow, as defined in NIST SP 800-61 Rev. 2?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "incident response phases defined in NIST SP 800-61 Rev. 2"} -> ok | thought: The CISA playbook mentions incident response phases as defined in NIST SP 800-61 Rev. 2. I need to read more about these phases in the documents.
- step 3 [model] `(llm error)` {} -> REJECTED: The model did not answer within 29 s (gave up after 29.6 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question. | timeout
- warnings: ['the decision time budget ran out during a model call']

### SYN15-10: May credentials be written in handover notes, according to the AIT On-Call and Shift Handover Procedure (AIT-IR-PRC-015)?
stop: **time_budget**, model steps 2, decision phase 60.963 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "May credentials be written in handover notes, according to the AIT On-Call and Shift Handover Procedure (AIT-IR-PRC-015)?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "May credentials be written in handover notes, according to the AIT On-Call and Shift Handover Procedure (AIT-IR-PRC-015) section?", "k": 8} -> ok | thought: The relevant section is not in the first search result, so I need to refine the query to find the specific section.
- step 3 [model] `(llm error)` {} -> REJECTED: The model did not answer within 34 s (gave up after 35.1 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question. | timeout
- warnings: ['the decision time budget ran out during a model call']

### LOG-01: Why does NIST SP 800-92 say log management is essential?
stop: **time_budget**, model steps 3, decision phase 60.941 s, valid 2/2, gold first/evidence: False/False
- step 1 [code] `search_documents` {"query": "Why does NIST SP 800-92 say log management is essential?"} -> ok | first search of the question (no LLM)
- step 2 [model] `read_chunk` {"chunk_id": "ea7eb645bcd3-p021-03"} -> ok | thought: The documents mention NIST SP 800-92 but do not directly explain why it says log management is essential.
- step 3 [model] `search_documents` {"query": "NIST SP 800-92 log management", "k": 5} -> ok | thought: The document mentions NIST SP 800-92 for preserving log integrity. Next, find more about why NIST SP 800-92 emphasizes log management.
- step 4 [model] `(llm error)` {} -> REJECTED: The model did not answer within 8 s (gave up after 8.5 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question. | timeout
- warnings: ['the decision time budget ran out during a model call']

### NEG-16: How should AIT respond to GPS spoofing against its satellite time sources?
stop: **time_budget**, model steps 2, decision phase 60.866 s, valid 1/1, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "How should AIT respond to GPS spoofing against its satellite time sources?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "AIT GPS spoofing satellite time sources", "k": 5} -> ok | thought: The documents do not mention GPS spoofing or satellite time sources. I need to search with more specific keywords.
- step 3 [model] `(llm error)` {} -> REJECTED: The model did not answer within 14 s (gave up after 15.4 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question. | timeout
- warnings: ['the decision time budget ran out during a model call']

### N83-06: How does NIST SP 800-83r1 describe sandboxing?
stop: **time_budget**, model steps 2, decision phase 61.071 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "How does NIST SP 800-83r1 describe sandboxing?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "NIST SP 800-83r1 sandboxing", "k": 2} -> ok | thought: The documents mention NIST SP 800-83r1 but not sandboxing. Need to refine the search.
- step 3 [model] `(llm error)` {} -> REJECTED: The model did not answer within 24 s (gave up after 25.4 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question. | timeout
- warnings: ['the decision time budget ran out during a model call']

### NEG-36: Within how many days does NIST SP 800-40r4 require emergency patches to be deployed?
stop: **finish**, model steps 2, decision phase 49.278 s, valid 2/2, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "Within how many days does NIST SP 800-40r4 require emergency patches to be deployed?"} -> ok | first search of the question (no LLM)
- step 2 [model] `read_chunk` {"chunk_id": "9aa2af1b2384-pNA-01"} -> ok | thought: The document mentions emergency patches are deployed within 48 hours, but I need to confirm this is for NIST SP 800-40r4.
- step 3 [model] `finish` {} -> ok | thought: The document mentions emergency patches for actively exploited vulnerabilities are deployed within 48 hours, which answers the question.

### WEB-10: Does the sheet say that only internet-facing systems are targeted for web shells?
stop: **time_budget**, model steps 3, decision phase 60.946 s, valid 2/2, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "Does the sheet say that only internet-facing systems are targeted for web shells?"} -> ok | first search of the question (no LLM)
- step 2 [model] `read_chunk` {"chunk_id": "64eb2ceb63bc-p001-01"} -> ok | thought: Check if the documents contain information about web shells targeting only internet-facing systems.
- step 3 [model] `read_chunk` {"chunk_id": "64eb2ceb63bc-p001-00"} -> ok | thought: The first chunk confirms that web shells are not only targeted at internet-facing systems, but also at non-internet facing systems like internal servers. Need more context to confirm the question.
- step 4 [model] `(llm error)` {} -> REJECTED: The model did not answer within 22 s (gave up after 22.9 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question. | timeout
- warnings: ['the decision time budget ran out during a model call']

### SYN07-02: How often are internet-facing assets scanned in AIT-IR-VM-007?
stop: **no_progress**, model steps 2, decision phase 49.358 s, valid 2/2, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "How often are internet-facing assets scanned in AIT-IR-VM-007?"} -> ok | first search of the question (no LLM)
- step 2 [model] `read_chunk` {"chunk_id": "f54983285eb4-pNA-00"} -> ok | thought: The first document mentions daily scans of internet-facing assets. Need to confirm this is about AIT-IR-VM-007.
- step 3 [model] `read_chunk` {"chunk_id": "f54983285eb4-pNA-00"} -> REJECTED: repeated action (no progress) | thought: The chunk provides information about the frequency of scanning for vulnerabilities. The next step should confirm if this is the answer or if more information is needed. | no progress

### RH-02: How many victims had RansomHub encrypted and exfiltrated data from since February 2024, according to AA24-242A?
stop: **finish**, model steps 2, decision phase 40.779 s, valid 2/2, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "How many victims had RansomHub encrypted and exfiltrated data from since February 2024, according to AA24-242A?"} -> ok | first search of the question (no LLM)
- step 2 [model] `read_chunk` {"chunk_id": "e4bb30bf789a-p001-02"} -> ok | thought: The documents mention RansomHub encrypting and exfiltrating data, but not the exact number of victims since February 2024.
- step 3 [model] `finish` {} -> ok | thought: The document provides the number of victims RansomHub has encrypted and exfiltrated data from since February 2024.

### NEG-14: How should AIT configure trusted execution environments to protect incident evidence?
stop: **time_budget**, model steps 3, decision phase 60.783 s, valid 2/2, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "How should AIT configure trusted execution environments to protect incident evidence?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "AIT trusted execution environments incident evidence protection"} -> ok | thought: The documents do not directly address AIT's configuration of trusted execution environments for incident evidence protection.
- step 3 [model] `search_documents` {"query": "AIT trusted execution environments incident evidence protection, cybersecurity"} -> ok | thought: The documents do not contain specific information about configuring trusted execution environments for incident evidence protection.
- step 4 [model] `(llm error)` {} -> REJECTED: The model did not answer within 11 s (gave up after 11.6 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question. | timeout
- warnings: ['the decision time budget ran out during a model call']

### FU-01: Does that need any additional approval if it is a Severity 1 incident?
stop: **time_budget**, model steps 2, decision phase 56.073 s, valid 2/2, gold first/evidence: True/True
- step 1 [model] `search_documents` {"query": "Severity 1 incident additional approval downgrade AIT Incident Severity and Escalation Matrix"} -> ok | thought: Need to find information about Severity 1 incidents and any additional approvals required for downgrading them.
- step 2 [model] `read_chunk` {"chunk_id": "272bae372707-pNA-02"} -> ok | thought: The question is about Severity 1 incidents and additional approval. The relevant information is in the 4th document neighbor.

### FU-02: Who has to approve it before it is sent?
stop: **no_progress**, model steps 3, decision phase 46.293 s, valid 3/3, gold first/evidence: True/True
- step 1 [model] `search_documents` {"query": "AIT Incident Communications Plan approval"} -> ok | thought: Need to find out who approves the notice to affected users before sending.
- step 2 [model] `read_chunk` {"chunk_id": "95b3d61c8672-pNA-02"} -> ok | thought: Need to find who approves the AIT Incident Communications Plan messages.
- step 3 [model] `read_chunk` {"chunk_id": "95b3d61c8672-pNA-02"} -> REJECTED: repeated action (no progress) | thought: The chunk mentions approval requirements. More context is needed to understand who approves messages. | no progress

### FU-03: Which patch protects systems against that?
stop: **no_progress**, model steps 3, decision phase 44.233 s, valid 3/3, gold first/evidence: False/True
- step 1 [model] `search_documents` {"query": "patch protects SMBv1 vulnerability WannaCry", "k": 3} -> ok | thought: Need to find the patch that protects against WannaCry vulnerabilities in SMBv1.
- step 2 [model] `read_chunk` {"chunk_id": "69f9c05937cd-p002-00"} -> ok | thought: Need more information on the patch that protects against SMBv1 vulnerability.
- step 3 [model] `read_chunk` {"chunk_id": "69f9c05937cd-p002-00"} -> REJECTED: repeated action (no progress) | thought: The patch information is not directly mentioned. Need to read more to find it. | no progress

### FU-04: And what does it mainly use for command and control?
stop: **time_budget**, model steps 3, decision phase 61.052 s, valid 2/2, gold first/evidence: False/True
- step 1 [model] `search_documents` {"query": "Darkside ransomware command and control methods"} -> ok | thought: Need to find out what command and control methods Darkside ransomware uses.
- step 2 [model] `search_documents` {"query": "Darkside ransomware command and control methods T1219"} -> ok | thought: The relevant information is in the passages, but I need to find the specific details about command and control methods.
- step 3 [model] `(llm error)` {} -> REJECTED: The model did not answer within 30 s (gave up after 31.0 s; 0 piece(s) received, first after never). Increase llm.max_total_s / llm.timeout_s in config.yaml or ask a shorter question. | timeout
- warnings: ['the decision time budget ran out during a model call']
