# e2e_hybrid_rerank vs baseline_eval_v1r

## Unanswerable: now ANSWERED instead of refused (check for a wrong or invented answer) (0)
A refusal was the correct behaviour here.

## Unanswerable: now refused instead of answered (0)
Improvement.

## Answerable: now answered with text (7)
Check that the answer is correct.

### DDO-07  [answerable]  Where does the guide say reflection DDoS attacks typically originate?
- baseline_eval_v1r: **unverified** - [11] Reflection DDoS attacks typically originate from legitimate public servers. [11]
- e2e_hybrid_rerank: **answered** - [3] Reflection DDoS attacks typically originate from legitimate public servers. [3]
- gold in prompt: True -> True; cited gold: False -> False
- your verdict: 

### N61-01  [answerable]  Which earlier NIST publication does SP 800-61r3 supersede?
- baseline_eval_v1r: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank: **answered** - [2] NIST Special Publication 800-61r3 superseded NIST Special Publication 800-61r2. [2]
- gold in prompt: False -> False; cited gold: False -> False
- your verdict: 

### N61-07  [answerable]  Which CSF 2.0 category represents continuous improvement in the incident response life cycle model of NIST SP 800-61r3?
- baseline_eval_v1r: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank: **answered** - [2] The middle level of Fig. 2 represents the need for continuous improvement, indicated by the Improvement Category (ID.IM) within the Identify Function and the dashed green lines.
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### SRG-10  [answerable]  Which kinds of evidence does the #StopRansomware Guide say should be preserved during containment?
- baseline_eval_v1r: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank: **answered** - The #StopRansomware Guide mentions that evidence that is highly volatile in nature or limited in retention should be preserved to prevent loss or tampering, such as system memory, Windows Security logs, and data in firewall log buffers. [2]
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### SYN09-09  [answerable]  What are the RPO and RTO of Tier 1 systems in AIT-IR-BR-009?
- baseline_eval_v1r: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank: **answered** - [Tier 1] | 4 hours | 48 hours

[5]
- gold in prompt: False -> True; cited gold: False -> False
- your verdict: 

### SYN10-02  [answerable]  Within how long must Critical alerts be acknowledged in AIT-IR-ED-010?
- baseline_eval_v1r: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank: **answered** - [1] Critical alerts must be acknowledged within 5 minutes.
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### SYN10-08  [answerable]  What must triage notes include according to AIT-IR-ED-010?
- baseline_eval_v1r: **unverified** - According to AIT-IR-ED-010, triage notes must include the alert ID, host name, user, and verdict. [6]
- e2e_hybrid_rerank: **answered** - According to AIT-IR-ED-010, triage notes must include the alert ID, host name, user, and verdict. [2]
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

## Answerable: no longer answered with text (5)
Why did it stop answering?

### SYN03-07  [answerable]  What recovery time objective applies to Tier 0 identity services in AIT-IR-RW-003?
- baseline_eval_v1r: **answered** - [4] The recovery time objective for Tier 0 identity services is 12 hours. [4]
- e2e_hybrid_rerank: **no_answer**
- gold in prompt: True -> True; cited gold: False -> False
- your verdict: 

### SYN06-06  [answerable]  How long are privileged access audit logs kept according to AIT-IR-LG-006?
- baseline_eval_v1r: **answered** - [4] Privileged access audit logs are kept for 5 years. [4]
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- gold in prompt: True -> True; cited gold: False -> False
- your verdict: 

### SYN20-05  [answerable]  What is the target click rate for phishing simulations, according to the Security Awareness Training Program (AIT-SEC-PRG-020)?
- baseline_eval_v1r: **answered** - [4] The target click rate for phishing simulations is below 5 percent.
- e2e_hybrid_rerank: **no_answer**
- gold in prompt: True -> True; cited gold: False -> False
- your verdict: 

### SYN20-06  [answerable]  What is the target reporting rate for phishing simulations, according to the Security Awareness Training Program (AIT-SEC-PRG-020)?
- baseline_eval_v1r: **answered** - [1] The target reporting rate for phishing simulations is above 60 percent.
- e2e_hybrid_rerank: **unverified** - [6] The target reporting rate for phishing simulations is above 60 percent.
- gold in prompt: True -> True; cited gold: True -> False
- your verdict: 

### WCY-10  [answerable]  What network design measure does the WannaCry fact sheet recommend for preventing this kind of attack going forward?
- baseline_eval_v1r: **answered** - The WannaCry fact sheet recommends segregating networks based on functionality and the need to access resources [2][4].
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- gold in prompt: True -> True; cited gold: True -> False
- your verdict: 

