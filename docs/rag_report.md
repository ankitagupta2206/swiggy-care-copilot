# RAG report

## 1. Chunking

Section chunker: **12** chunks (P01-P12). Fixed-size chunker (200 chars): **15** chunks.

Three fixed-size chunks that cut mid-word:

- `F01`: ' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'
- `F02`: 'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl'
- `F03`: 'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery'

Cutting the handbook every 200 characters splits words and sentences at arbitrary points, so a chunk can start with half a word or stop before a condition or number is finished. For example, a threshold such as "30 minutes" can be separated from the rule it belongs to, so the chunk's meaning is incomplete, its embedding is weaker, and a retrieved chunk can mislead the answer.

## 2. Embeddings and cosine similarity

Matrices have 384 columns. Own cosine_sim vs sklearn on 30 pairs: largest absolute difference **5.96e-08**.

## 3. Store

Section store saved to `data/processed/section_store.json` (chunk_id, text, vector per entry). `retrieve(query, k=3)` ranks by cosine similarity.

## 4. Retrieval evaluation (12 questions)

| method | hit@1 | hit@3 |
|---|---|---|
| semantic sections | 10/12 (83%) | 11/12 (92%) |
| semantic fixed-200 | 10/12 (83%) | 11/12 (92%) |
| keyword baseline | 5/12 (42%) | 8/12 (67%) |

| # | question | gold | semantic top1 | fixed top1 (policies overlapped) | keyword top1 |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | P03/P04 | P04 |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 | P02 | P05 |
| 3 | They forgot to include my raita | P03 | P03 | P02/P03 | P01 |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 | P03/P04 | P04 |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 | P04/P05 | P02 |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | P06/P07 | P01 |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 | P07 | P07 |
| 8 | Can I use two coupons together? | P08 | P08 | P07/P08 | P01 |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 | P08/P09 | P09 |
| 10 | The app freezes whenever I open the cart | P10 | P10 | P10/P11 | P10 |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | P06/P07 | P11 |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | P12 | P02 |

Questions where the keyword baseline failed but semantic retrieval succeeded: Q2, Q3, Q5, Q6 and Q8. The vocabulary gaps were: Q2 "money is back in my bank account" versus the policy's "refunds go back to the original payment method"; Q3 "forgot to include my raita" versus "missing or incorrect item"; Q5 "debited" and "did not go through" versus "deducted" and "not confirmed"; Q6 "pay by cash" versus "Cash on Delivery"; and Q8 "coupons" versus "promo codes". The keyword baseline counts only exact shared words, so these paraphrases score zero or tie with an unrelated policy (it returned P05, P01, P02, P01 and P01 for these five), while the embedding model matches the meaning.

Questions where semantic retrieval failed: Q1 (returned P04 instead of P01) and Q12 (returned P03 instead of P12). For Q1, the question says "an hour" and "the wait" but never mentions the delay or the promised time, and the sentence "my food reached" reads like a food-condition complaint, so it was pulled towards P04. P01 does stay in the top three, which is why hit@3 is higher than hit@1. For Q12, the question has no policy vocabulary such as "escalated" or "48 hours", and "nobody solved my issue" is a general complaint that sits closer to P03, which deals with a customer's problem being resolved, so P12 was not retrieved in the top three. The fixed-size chunker's top-1 chunk for Q12 did overlap P12, which suggests a smaller chunk focused on the escalation text matched better than the whole section.


## 5. Hallucination check

| question | gold | top1 | score | answer |
|---|---|---|---|---|
| My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.4460 | Complaints about cold, stale, spilled or unhygienic food must be raise |
| How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.5340 | Approved refunds go back to the original payment method. Wallet refund |
| They forgot to include my raita | P03 | P03 | 0.3080 | A missing or incorrect item must be reported within 2 hours of deliver |
| The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2763 | Complaints about cold, stale, spilled or unhygienic food must be raise |
| Amount debited from my UPI but the order did not go through | P05 | P05 | 0.5190 | If money is deducted but the order is not confirmed, the amount is rev |
| Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5507 | Cash on Delivery is available only for orders up to 2000 INR. Orders a |
| I changed my mind right after placing the order, any charge? | P07 | P07 | 0.4088 | An order can be cancelled free of charge within 60 seconds of placing  |
| Can I use two coupons together? | P08 | P08 | 0.4246 | Only one promo code can be applied to an order. Expired or minimum-val |
| I got a new SIM and need to update my registered number | P09 | P09 | 0.4905 | The registered mobile number can be changed from the account settings  |
| The app freezes whenever I open the cart | P10 | P10 | 0.5306 | For crashes, freezing or blank screens, customers should update the ap |
| Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6623 | Gold members get free delivery on orders above 199 INR and priority ha |
| Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.3322 | A missing or incorrect item must be reported within 2 hours of deliver |
| What is the capital of Australia? | (out of scope) | P11 | 0.0207 | No policy found for this question. |
| Recommend a good laptop under 60000 rupees | (out of scope) | P10 | 0.1381 | No policy found for this question. |
| How do I invest in mutual funds? | (out of scope) | P02 | 0.0462 | No policy found for this question. |

- Max out-of-scope top-1 score: **0.1381**; min in-scope top-1 score: **0.2763**; midpoint suggestion: **0.2072**.
- **MIN_SCORE in src/llm.py = 0.25** (evidence: the gap between the two groups above).
- Correct policy ID returned for in-scope: **10/12** (before refusals); in-scope wrongly refused: **0**.
- Out-of-scope correctly refused: **3/3**.

The highest out-of-scope top-1 score is 0.1381 and the lowest in-scope top-1 score is 0.2763, so the two ranges do not overlap. I set MIN_SCORE = 0.25, which lies between them. With this single threshold, all 3 out-of-scope questions are refused with exactly "No policy found for this question." and 0 of the 12 in-scope questions are wrongly refused. The margin below the lowest in-scope score is small (0.0263), so a reworded question could fall under the line; this is a limitation of using one fixed cosine cut-off. Separately, the top-1 policy was correct for 10 of the 12 in-scope questions; the two misses are discussed in Section 4.

## 6. RAG versus fine-tuning

- A policy handbook changes often (for example the 30- and 60-minute delay limits or the INR credits), and retrieval reads the current text at question time.
- Updating means editing policies.md and rebuilding the small vector store, which takes seconds and costs nothing.
- Retraining or fine-tuning a model for every wording change would be slow, need data and compute, and may still leave old rules baked into the weights.
- Retrieval lets the answer cite the exact policy ID, so a care manager can verify it against the source.
- A model that was never shown the new policy cannot be corrected without retraining, whereas retrieval is auditable and removable.
- Retrieval also reduces invented rules, because the prompt forces the answer to stay inside the retrieved context.
- A trained model is the better tool for refund-risk prediction (Part B): it must learn statistical patterns from thousands of past orders (delay, rating, items) that no document states in words.

