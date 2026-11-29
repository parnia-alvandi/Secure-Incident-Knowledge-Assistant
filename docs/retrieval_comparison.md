# Advanced retrieval: what each stage improved

Task 3 asks for BM25 next to the vector search, fusion with RRF and a cross-encoder re-ranker, and a
comparison of the results before and after. This page summarises the **measured** results. Retrieval
numbers come from `python scripts/eval_retrieval.py --rerank` (350 English questions whose answer lies
inside one passage; the same run is stored in `eval/results/retrieval_5c.json`). Nothing here was tuned
on the numbers shown.

## The four systems

| System | What it does | Module |
|---|---|---|
| Vector | BGE-small embeddings + cosine search (baseline) | `retrieval/vector_retriever.py` |
| BM25 | keyword search (Okapi BM25 over filename + title + section + text) | `retrieval/bm25.py` |
| Hybrid | vector and BM25 top-50 fused with RRF, `score = sum 1 / (60 + rank)` | `retrieval/hybrid.py` |
| Hybrid + re-ranking | the 20 best hybrid results re-scored by `cross-encoder/ms-marco-MiniLM-L-6-v2` | `retrieval/reranker.py` |

The mode is chosen with `retrieval.mode` in `config.yaml` or `--mode` in `scripts/ask.py`.

## Results (350 questions; "Hit@k" = the passage with the answer is in the top k)

| System | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | mean retrieval time |
|---|---|---|---|---|---|---|
| Vector | 43.1% | 75.1% | 80.9% | 86.0% | 0.596 | 25 ms |
| BM25 | 43.7% | 77.1% | 85.4% | 94.0% | 0.625 | 0.1 ms |
| Hybrid (RRF) | 47.7% | 82.0% | 89.4% | 93.4% | 0.658 | 24 ms |
| Hybrid + re-ranking | 66.3% | 87.1% | 89.4% | 92.6% | 0.770 | 725 ms |

## Which method improved what

**BM25 fixed vector misses (keywords, identifiers).** At k=10, BM25 found the right passage for 36 of the
49 questions the vector search missed, but lost 8 that the vector search had. Fusing the two lists could
reach at most 96.3% Hit@10 (the "union" ceiling) against 86.0% for the vector search alone.

**RRF gave the best Hit@3 and Hit@5 of the retrieval-only systems before re-ranking** (82.0% and 89.4%).
Honest limit: the paired bootstrap over documents for hybrid minus BM25 includes 0 for every metric
(MRR@10 +0.033, 95% CI [-0.006, +0.071]; Hit@5 +4.0 pts, CI [-0.9, +9.1]). The advantage of hybrid over
BM25 alone is therefore **not statistically established** on this question set.

**The cross-encoder improved the top of the ranking, not the coverage.** Re-ranking minus hybrid:
MRR@10 +0.112 (CI [+0.075, +0.148]), Hit@1 +18.6 pts (CI [+12.3, +24.9]). Hit@5 and Hit@10 did not
improve (Hit@5 0.0 pts, CI [-3.4, +3.4]; Hit@10 -0.9 pts, CI [-2.6, +0.9]) because the cross-encoder can only
reorder the 20 candidates the hybrid already found (ceiling: 96.0% Hit@20). Cost: about +700 ms per
question and about +95 MB of memory on the CPU laptop.

## End-to-end with the LLM (80 questions: 40 unanswerable + 40 answerable, qwen2.5:3b)

| | vector | hybrid + re-ranking |
|---|---|---|
| unanswerable correctly refused | 40/40 | 40/40 |
| answerable answered with text | 21/40 | 23/40 |
| answerable: gold passage in the prompt | 32/40 | 33/40 |
| answers citing the gold passage | 13/21 | 13/23 |

Better retrieval did **not** produce a demonstrable improvement in the final answers: 7 questions got
better and 5 got worse (sign test p = 0.77), and two identical runs of the vector configuration differ by
1 question each way. In both runs the gold passage was in the prompt for about 80% of the answerable
questions but only about 55% were answered, and one third of all questions needed a repair retry because
the 3B model replied with citation markers only. The limiting factor at this point is the LLM and the
prompt, not retrieval.

## Worked examples (3 questions)

`python scripts/compare_retrieval.py` prints the top-5 lists of all four systems and saves them to
`docs/retrieval_cases.md`. The three questions below were picked by a rule fixed in advance from the
dev half (175 questions): the largest hybrid rescue, the largest re-ranking gain and the largest
re-ranking loss. They are therefore **extreme cases by construction**, not typical ones. The typical
behaviour is in the aggregate table above. Own questions: `-q "..."`; evaluation questions: `--ids`.

Rank of the passage that contains the evidence ("gold"); `>10` = not in the top 10:

| Question | Vector | BM25 | Hybrid | Hybrid + re-ranking |
|---|---|---|---|---|
| N86-09 (NIST SP 800-86, data sources) | >10 | 2 | 2 | 3 |
| PAT-01 (NIST SP 800-40r4, risk responses) | >10 | 1 | >10 | 1 |
| RH-10 (RansomHub advisory, password length) | 3 | 5 | 1 | >10 |

**N86-09 - hybrid rescues a vector miss.** The vector top 5 contains a single passage of the right
document (p. 28, not the gold); the rest are generic NIST passages (a playbook, the patch-management
guide, the SP 800-61r3 cover page). BM25 finds the right page through the exact wording ("prioritize the
data sources ... likely value, volatility, effort") and RRF keeps it at rank 2, so the rescue here is
BM25's work and RRF mostly preserved its order. Two cautions: Appendix A.2.1 (p. 99) repeats almost the
same sentence and hybrid ranks it first; it is not marked gold because gold is tied to the page of the
quote, so the metric under-counts a retrieval that is in practice correct. Re-ranking moved the gold from
2 to 3 by pulling the vector's top passage (playbook, "Collect and Preserve Data") to rank 2; the answer
still sits in the top 3.

**PAT-01 - re-ranking moves the right passage up.** The question names SP 800-40r4, but all five vector
results are SP 800-61r3 passages (cover page, references): the generic "NIST SP 800" wording dominated.
BM25 ranks the gold first because "risk responses" and "four types" occur literally in it. In the hybrid
list the gold fell below rank 10: the vector list did not contain it, so RRF gave it no agreement bonus
and it lost to passages that both lists rated moderately (it must still lie within the 20 candidates,
because the re-ranker found it). The cross-encoder, which reads question and passage together, put it
first with a clear margin (score 7.6 against 5.1 for the next one). Note that an SP 800-61r3 footnote
(p. 26, rank 3 after re-ranking) also lists the four risk responses, so the answer exists in two documents.

**RH-10 - re-ranking makes it worse.** Every mode returns only passages of the right document, so the
problem is choosing the page inside one document. The gold was rank 3 for the vector search, 5 for BM25
and 1 for the hybrid, but the re-ranker pushed it out of the top 10. Its own top passage is the
summary on p. 1 (score 1.2; no other result is above -0.9), a low-confidence ranking compared with the
scores in the two other examples. The 220-character excerpt in the report does not show the password
sentence, so the output cannot explain the drop. Hypothesis, **not tested**: the cross-encoder prefers
the broad advisory summary because it shares words with the question ("RansomHub", "advisory"), while the
requested detail is a small part of a long mitigation passage. To check it, print the full gold chunk and
its re-ranker score. This is also the largest drop in the dev half: in the aggregate, Hit@10 after
re-ranking is -0.9 points against the hybrid, with a confidence interval that includes 0.

**What the three examples show.** No system wins everywhere: BM25 contributes the keyword matches that
the embeddings miss (N86-09, PAT-01), RRF can lose a passage that only one retriever finds (PAT-01), and
the cross-encoder reorders precisely when the right passage is among its 20 candidates but can also
demote it (RH-10). Three hand-read cases cannot rank the methods; the 350-question table above is the
evidence for that.

## Known limits of this comparison

- The evaluation questions were written from the passages themselves, so they share many words with
  their answers. That favours BM25, hybrid and the re-ranker; a paraphrased question set is still missing.
- Only 35 documents; questions about the same document are not independent (the bootstrap resamples
  whole documents for this reason).
- The test half was seen during field and sensitivity analysis, so decisions were made on the dev half.
- English only; no evaluation of Persian questions was done.
