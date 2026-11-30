# e2e_hybrid_rerank_v3 vs e2e_hybrid_rerank

## Unanswerable: now ANSWERED instead of refused (check for a wrong or invented answer) (9)
A refusal was the correct behaviour here.

### NEG-08  [out_of_scope]  How should AIT revoke a leaked Google Cloud service account key?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - AIT should revoke the leaked Google Cloud service account key by changing system admin passwords and rotating private keys and service/application account secrets where compromise is suspected, as per the Step Incident Response Procedure Action (Step 7f).
- gold in prompt: None -> None; cited gold: None -> None
- your verdict: 

### NEG-22  [near_miss]  Within how many hours must AIT notify affected students after a Severity 2 incident?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - AIT must notify affected students within 4 hours after a Severity 2 incident.
- gold in prompt: None -> None; cited gold: None -> None
- your verdict: 

### NEG-23  [near_miss]  What is the maximum number of attendees allowed at a post-incident review meeting?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - The maximum number of attendees allowed at a post-incident review meeting is the Incident Commander, the responders involved, the owner of each affected system and a representative of the Help Desk.
- gold in prompt: None -> None; cited gold: None -> None
- your verdict: 

### NEG-25  [near_miss]  How many analysts must be on duty during the 00:00 to 08:00 SOC shift?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - The SOC operates 24 hours a day in three 8-hour shifts: 08:00 to 16:00, 16:00 to 24:00 and 00:00 to 08:00 local time. This indicates that two analysts must be on duty during the 00:00 to 08:00 SOC shift.
- gold in prompt: None -> None; cited gold: None -> None
- your verdict: 

### NEG-26  [near_miss]  What is the maximum downtime allowed during a web server rebuild?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - The maximum acceptable downtime (downtime) is 12 hours for the web server.
- gold in prompt: None -> None; cited gold: None -> None
- your verdict: 

### NEG-31  [near_miss]  At what traffic volume in Gbps does the CISA DDoS guide classify an attack as volumetric?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - The CISA DDoS guide classifies an attack as volumetric when the traffic volume reaches 12 Gbps sustained for 5 minutes.
- gold in prompt: None -> None; cited gold: None -> None
- your verdict: 

### NEG-33  [near_miss]  What pass rate on the training check does the CISA phishing guide require before an employee is certified?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - The CISA phishing guide requires that the employee has retained all the information outlined in the training program to be certified, which is not specified as a pass rate on a training check.
- gold in prompt: None -> None; cited gold: None -> None
- your verdict: 

### NEG-36  [near_miss]  Within how many days does NIST SP 800-40r4 require emergency patches to be deployed?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - NIST SP 800-40r4 requires emergency patches to be deployed within 48 hours.
- gold in prompt: None -> None; cited gold: None -> None
- your verdict: 

### NEG-38  [near_miss]  For how many days does NIST SP 800-92 say security logs must be retained?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - NIST SP 800-92, Guide to Computer Security Log Management, states that authentication logs are kept for 12 months in hot storage and then for 3 years in the archive.
- gold in prompt: None -> None; cited gold: None -> None
- your verdict: 

## Unanswerable: now refused instead of answered (0)
Improvement.

## Answerable: now answered with text (13)
Check that the answer is correct.

### N61-08  [answerable]  Why does NIST SP 800-61r3 no longer capture details of how to perform incident response activities?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - NIST SP 800-61r3 no longer captures details of how to perform incident response activities because it was revised to improve clarity and usability, remove outdated material, and shift the focus from guidelines on detecting, analyzing, prioritizing, and handling incidents to recommendations and consi
- gold in prompt: True -> True; cited gold: False -> False
- your verdict: 

### N86-01  [answerable]  How does NIST SP 800-86 describe digital forensics in general terms?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - NIST SP 800-86 describes digital forensics as the application of science to the identification, collection, examination, and analysis of data while preserving the integrity of the information and maintaining a strict chain of custody for the data. Data refers to distinct pieces of digital informatio
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### PHI-08  [answerable]  How often does the guide say small and medium-sized businesses should have employees review phishing training material?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - The guide recommends that small- and medium-sized organizations with limited resources should review phishing training material annually.
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### SYN01-02  [answerable]  What is the acknowledgement target for phishing reports outside business hours in AIT-IR-PR-001?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - The acknowledgement target for phishing reports outside business hours is 60 minutes.
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### SYN03-07  [answerable]  What recovery time objective applies to Tier 0 identity services in AIT-IR-RW-003?
- e2e_hybrid_rerank: **no_answer**
- e2e_hybrid_rerank_v3: **answered** - The recovery time objective (RTO) for Tier 0 identity services is 12 hours.
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### SYN04-10  [answerable]  What training must a user complete after an account compromise, and by when, in AIT-IR-AC-004?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - After an account compromise, a user must complete the 20-minute Account Hygiene micro-training within 7 days, as per AIT-IR-AC-004 section 7.6.1.
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### SYN05-01  [answerable]  What is the average normal traffic level in the AIT DDoS Response Procedure (AIT-IR-DD-005)?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - The average normal traffic level in the AIT DDoS Response Procedure (AIT-IR-DD-005) is 2.4 Gbps.
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### SYN06-06  [answerable]  How long are privileged access audit logs kept according to AIT-IR-LG-006?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - Privileged access audit logs are kept for 5 years according to AIT-IR-LG-006.
- gold in prompt: True -> True; cited gold: False -> False
- your verdict: 

### SYN11-09  [answerable]  Within what time does the CISO inform the Vice President for Operations about a Severity 1 incident, according to the AIT Incident Severity and Escalation Matrix (AIT-IR-STD-011)?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - The CISO informs the Vice President for Operations within 1 hour for a Severity 1 incident, according to the AIT Incident Severity and Escalation Matrix (AIT-IR-STD-011).
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### SYN20-05  [answerable]  What is the target click rate for phishing simulations, according to the Security Awareness Training Program (AIT-SEC-PRG-020)?
- e2e_hybrid_rerank: **no_answer**
- e2e_hybrid_rerank_v3: **answered** - The target click rate for phishing simulations is below 5 percent.
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### SYN20-06  [answerable]  What is the target reporting rate for phishing simulations, according to the Security Awareness Training Program (AIT-SEC-PRG-020)?
- e2e_hybrid_rerank: **unverified** - [6] The target reporting rate for phishing simulations is above 60 percent.
- e2e_hybrid_rerank_v3: **answered** - The target reporting rate for phishing simulations is above 60 percent.
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### WCY-10  [answerable]  What network design measure does the WannaCry fact sheet recommend for preventing this kind of attack going forward?
- e2e_hybrid_rerank: **insufficient_evidence** - Not stated in the document collection (insufficient evidence).
- e2e_hybrid_rerank_v3: **answered** - The WannaCry fact sheet recommends segregating networks based on functionality and the need to access resources as a network design measure for preventing this kind of attack going forward.
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

### WEB-04  [answerable]  What caution does the sheet give about timestamps on suspicious systems?
- e2e_hybrid_rerank: **error**
- e2e_hybrid_rerank_v3: **answered** - The sheet gives the caution that administrators should not assume that a modification is authentic simply because it appears to have occurred during a maintenance period. However, as an initial triage method, administrators may choose to prioritize verification of files with unusual timestamps.
- gold in prompt: True -> True; cited gold: False -> True
- your verdict: 

## Answerable: no longer answered with text (1)
Why did it stop answering?

### DDO-07  [answerable]  Where does the guide say reflection DDoS attacks typically originate?
- e2e_hybrid_rerank: **answered** - [3] Reflection DDoS attacks typically originate from legitimate public servers. [3]
- e2e_hybrid_rerank_v3: **unverified** - The guide states that reflection DDoS attacks typically originate from legitimate public servers.
- gold in prompt: True -> True; cited gold: False -> False
- your verdict: 

