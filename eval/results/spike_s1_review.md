# Agent spike review

```
AGENT SPIKE S1 (one decision, menu search/finish) - decision phase only, criteria fixed before the run

G0 schema: form used = anyof (anyOf probe: valid 3/3, errors 0, budget timeouts 0)
G0 reload probe: cold load 2.01 s, answer warm 0.02 s, decision call 0.01 s -> reload suspected: False

20 questions (14 answerable, 6 unanswerable)
[PASS] S1-G1 valid decisions (gate): valid 20/20 (100%)  | required: >= 95%
[PASS] S1-G2 decision budget (gate): 0/20 questions ended by the time budget (decision calls cut short: 0)  | required: <= 10% of questions
[PASS] S1-G3 no loss of evidence (gate): gold lost 0, kept 14, rescued 0, missed by both 0 (answerable questions with gold: 14)  | required: lost <= 1
[PASS] S1-G4 decision-phase time (gate): median 16.8 s, p90 20.1 s, max 20.9 s  | required: median <= 20 s and p90 <= 40 s
[n/a ] S1-I1 behaviour (info): actions {'finish': 5, 'search_documents': 15}; questions where the model searched again 15/20; 'finish' before any evidence 0; stops {'finish': 5, 'no_progress': 11, 'max_steps': 4}  | required: reported only
[info] G6b follow-ups: gold in the merged evidence 4/4 (plain retrieval of the bare follow-up: 2/4); G6 (standalone query, needs >= 3 of 4) is judged by hand in the review file

VERDICT: GO  (GO needs S1-G1 to S1-G4 to pass)
[info] Python process memory at the end: 820.0 MB (Ollama's own memory is not included)
```

## G6: follow-ups (judge by hand)

| pair | follow-up | query the model wrote (effective question) | reference standalone | gold in evidence | your verdict (standalone? yes/no) |
|---|---|---|---|---|---|
| FU-01 | Does that need any additional approval if it is a Severity 1 incident? | Do Severity 1 incidents require additional approval? | additional approval required to downgrade a Severity 1 incident | True | |
| FU-02 | Who has to approve it before it is sent? | Who approves the notices to affected users according to AIT Incident Communications Plan | who must approve a notice or message before it is sent | True | |
| FU-03 | Which patch protects systems against that? | patch for SMBv1 vulnerabilities to protect against WannaCry | Microsoft patch that protects against the WannaCry SMBv1 exploits | True | |
| FU-04 | And what does it mainly use for command and control? | command and control methods for Darkside ransomware | Darkside ransomware command and control | True | |

## Traces

### NEG-09: How can blockchain be used to protect the integrity of AIT security logs?
stop: **finish**, model steps 1, decision phase 3.525 s, valid 1/1, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "How can blockchain be used to protect the integrity of AIT security logs?"} -> ok | first search of the question (no LLM)
- step 2 [model] `finish` {} -> ok | thought: The documents do not directly address blockchain use for AIT security logs.

### NEG-29: What financial penalty applies when a supplier misses its incident notification deadline?
stop: **no_progress**, model steps 1, decision phase 4.614 s, valid 1/1, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "What financial penalty applies when a supplier misses its incident notification deadline?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "What financial penalty applies when a supplier misses its incident notification deadline?"} -> REJECTED: repeated action (no progress) | thought: Document mentions notification deadlines but not specific penalties. | no progress

### PAT-03: Which responses can completely eliminate vulnerabilities without removing functionality?
stop: **no_progress**, model steps 1, decision phase 4.984 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "Which responses can completely eliminate vulnerabilities without removing functionality?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "Which responses can completely eliminate vulnerabilities without removing functionality?"} -> REJECTED: repeated action (no progress) | thought: Check if any document directly answers the question about responses to eliminate vulnerabilities without removing functionality. | no progress

### LOG-09: What support should administrators with log management duties receive?
stop: **no_progress**, model steps 1, decision phase 12.129 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "What support should administrators with log management duties receive?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "What support should administrators with log management duties receive?"} -> REJECTED: repeated action (no progress) | thought: Check if documents provide support for log management duties. | no progress

### SYN19-06: How often must a supplier send updates during an incident, according to the Supplier Incident Notification Standard (AIT-SEC-STD-019)?
stop: **no_progress**, model steps 1, decision phase 17.646 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "How often must a supplier send updates during an incident, according to the Supplier Incident Notification Standard (AIT-SEC-STD-019)?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "How often must a supplier send updates during an incident, according to the Supplier Incident Notification Standard (AIT-SEC-STD-019)?"} -> REJECTED: repeated action (no progress) | thought: Check if the standard specifies update frequency for incidents. | no progress

### NEG-06: What is a data subject's right to erasure after a security incident?
stop: **max_steps**, model steps 1, decision phase 16.786 s, valid 1/1, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "What is a data subject's right to erasure after a security incident?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "data subject's right to erasure after a security incident"} -> ok | thought: The question is about data subject's right to erasure after a security incident.

### SYN03-06: How long are backups in the offline vault retained according to AIT-IR-RW-003?
stop: **no_progress**, model steps 1, decision phase 17.941 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "How long are backups in the offline vault retained according to AIT-IR-RW-003?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "How long are backups in the offline vault retained according to AIT-IR-RW-003?"} -> REJECTED: repeated action (no progress) | thought: The question is about retention of backups in the offline vault per AIT-IR-RW-003. | no progress

### FGP-08: How often should agencies conduct Continuity TT&E and communications testing, according to the CISA playbooks?
stop: **finish**, model steps 1, decision phase 15.762 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "How often should agencies conduct Continuity TT&E and communications testing, according to the CISA playbooks?"} -> ok | first search of the question (no LLM)
- step 2 [model] `finish` {} -> ok | thought: The question is about Continuity TT&E and communications testing frequency, but the documents do not provide this information.

### SYN15-05: How far in advance must rota swaps be agreed, according to the AIT On-Call and Shift Handover Procedure (AIT-IR-PRC-015)?
stop: **no_progress**, model steps 1, decision phase 20.448 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "How far in advance must rota swaps be agreed, according to the AIT On-Call and Shift Handover Procedure (AIT-IR-PRC-015)?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "How far in advance must rota swaps be agreed, according to the AIT On-Call and Shift Handover Procedure (AIT-IR-PRC-015)?"} -> REJECTED: repeated action (no progress) | thought: Check if the document contains information about rota swaps and their advance notice requirements. | no progress

### WEB-02: How do attackers often create web shells?
stop: **finish**, model steps 1, decision phase 12.315 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "How do attackers often create web shells?"} -> ok | first search of the question (no LLM)
- step 2 [model] `finish` {} -> ok | thought: The documents mention how attackers create web shells by modifying existing applications.

### NEG-24: After how many days must a sealed evidence bag be re-inspected?
stop: **finish**, model steps 1, decision phase 15.957 s, valid 1/1, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "After how many days must a sealed evidence bag be re-inspected?"} -> ok | first search of the question (no LLM)
- step 2 [model] `finish` {} -> ok | thought: The question about evidence bag re-inspection is not found in the documents.

### SYN16-08: Which credentials and keys must be rotated after a web server compromise, according to the Web Server Compromise and Webshell Response Playbook (AIT-IR-PBK-016)?
stop: **no_progress**, model steps 1, decision phase 19.946 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "Which credentials and keys must be rotated after a web server compromise, according to the Web Server Compromise and Webshell Response Playbook (AIT-IR-PBK-016)?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "Which credentials and keys must be rotated after a web server compromise, according to the Web Server Compromise and Webshell Response Playbook (AIT-IR-PBK-016)?"} -> REJECTED: repeated action (no progress) | thought: Check if the document mentions credentials and keys for rotation after web server compromise. | no progress

### SYN11-08: For which severities is a post-incident review mandatory, according to the AIT Incident Severity and Escalation Matrix (AIT-IR-STD-011)?
stop: **max_steps**, model steps 1, decision phase 20.866 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "For which severities is a post-incident review mandatory, according to the AIT Incident Severity and Escalation Matrix (AIT-IR-STD-011)?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "For which severities is a post-incident review mandatory, according to the AIT Incident Severity and Escalation Matrix (AIT-IR-STD-011)? severity levels"} -> ok | thought: The severity levels are mentioned in the matrix document.

### N83-10: What happens if an organization does not state malware prevention considerations clearly in its policies, according to NIST SP 800-83r1?
stop: **no_progress**, model steps 1, decision phase 18.37 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "What happens if an organization does not state malware prevention considerations clearly in its policies, according to NIST SP 800-83r1?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "What happens if an organization does not state malware prevention considerations clearly in its policies, according to NIST SP 800-83r1?"} -> REJECTED: repeated action (no progress) | thought: Check if policies are clearly stated in NIST SP 800-83r1 | no progress

### NEG-34: Which commercial EDR product does the NSA recommend for detecting web shells?
stop: **no_progress**, model steps 1, decision phase 14.101 s, valid 1/1, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "Which commercial EDR product does the NSA recommend for detecting web shells?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "Which commercial EDR product does the NSA recommend for detecting web shells?"} -> REJECTED: repeated action (no progress) | thought: The query is about NSA recommendations for detecting web shells with EDR products. | no progress

### PHI-03: What can malicious actors do against push-notification MFA that lacks number matching?
stop: **no_progress**, model steps 1, decision phase 15.999 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "What can malicious actors do against push-notification MFA that lacks number matching?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "What can malicious actors do against push-notification MFA that lacks number matching?"} -> REJECTED: repeated action (no progress) | thought: Search documents for information on malicious actors against push-notification MFA without number matching. | no progress

### SYN01-03: Into which categories does the analyst classify a phishing report within 30 minutes of acknowledgement in AIT-IR-PR-001?
stop: **max_steps**, model steps 1, decision phase 18.928 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "Into which categories does the analyst classify a phishing report within 30 minutes of acknowledgement in AIT-IR-PR-001?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "classification categories for phishing reports in AIT-IR-PR-001"} -> ok | thought: The question is about classification categories for phishing reports in AIT-IR-PR-001.

### NEG-13: How does AIT secure network slicing on its campus 5G network?
stop: **max_steps**, model steps 1, decision phase 16.84 s, valid 1/1, gold first/evidence: None/None
- step 1 [code] `search_documents` {"query": "How does AIT secure network slicing on its campus 5G network?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "How does AIT secure network slicing on its campus 5G network? network segmentation"} -> ok | thought: Earlier documents mention AIT's network segmentation and security standards.

### L4S-07: Which Log4j version should vendors in environments using Java 7 upgrade to, according to AA21-356A?
stop: **no_progress**, model steps 1, decision phase 20.066 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "Which Log4j version should vendors in environments using Java 7 upgrade to, according to AA21-356A?"} -> ok | first search of the question (no LLM)
- step 2 [model] `search_documents` {"query": "Which Log4j version should vendors in environments using Java 7 upgrade to, according to AA21-356A?"} -> REJECTED: repeated action (no progress) | thought: Check if Java 7 upgrade version is mentioned in the documents. | no progress

### SYN11-07: Who is paged if the SOC Manager does not acknowledge within 10 minutes, according to the AIT Incident Severity and Escalation Matrix (AIT-IR-STD-011)?
stop: **finish**, model steps 1, decision phase 17.371 s, valid 1/1, gold first/evidence: True/True
- step 1 [code] `search_documents` {"query": "Who is paged if the SOC Manager does not acknowledge within 10 minutes, according to the AIT Incident Severity and Escalation Matrix (AIT-IR-STD-011)?"} -> ok | first search of the question (no LLM)
- step 2 [model] `finish` {} -> ok | thought: The SOC Manager's acknowledgment timeout is defined in the AIT Incident Severity and Escalation Matrix.

### FU-01: Does that need any additional approval if it is a Severity 1 incident?
stop: **max_steps**, model steps 1, decision phase 7.904 s, valid 1/1, gold first/evidence: True/True
- step 1 [model] `search_documents` {"query": "Do Severity 1 incidents require additional approval?"} -> ok | thought: Check if Severity 1 incidents require additional approval.

### FU-02: Who has to approve it before it is sent?
stop: **max_steps**, model steps 1, decision phase 8.315 s, valid 1/1, gold first/evidence: True/True
- step 1 [model] `search_documents` {"query": "Who approves the notices to affected users according to AIT Incident Communications Plan"} -> ok | thought: Decide if the approval topic is covered in previous documents.

### FU-03: Which patch protects systems against that?
stop: **max_steps**, model steps 1, decision phase 7.561 s, valid 1/1, gold first/evidence: False/True
- step 1 [model] `search_documents` {"query": "patch for SMBv1 vulnerabilities to protect against WannaCry"} -> ok | thought: Find information about the patch for SMBv1 vulnerabilities.

### FU-04: And what does it mainly use for command and control?
stop: **max_steps**, model steps 1, decision phase 8.237 s, valid 1/1, gold first/evidence: False/True
- step 1 [model] `search_documents` {"query": "command and control methods for Darkside ransomware"} -> ok | thought: Check if the documents contain information about command and control methods for Darkside.
