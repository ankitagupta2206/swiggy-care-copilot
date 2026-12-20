import numpy as np, pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from src import llm
from src.rag import *
from src.text import embed
from src.utils import Report, md_table

Q = [("My food reached after an hour, do I get anything for the wait?", "P01"),
     ("How long until the money is back in my bank account after cancelling?", "P02"),
     ("They forgot to include my raita", "P03"),
     ("The biryani was stone cold and soggy when it arrived", "P04"),
     ("Amount debited from my UPI but the order did not go through", "P05"),
     ("Can I pay by cash for a 3000 rupee order?", "P06"),
     ("I changed my mind right after placing the order, any charge?", "P07"),
     ("Can I use two coupons together?", "P08"),
     ("I got a new SIM and need to update my registered number", "P09"),
     ("The app freezes whenever I open the cart", "P10"),
     ("Do Gold members pay delivery fee on small orders?", "P11"),
     ("Nobody solved my issue for three days, who do I talk to?", "P12")]
OOS = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees", "How do I invest in mutual funds?"]

llm.save_system_prompt()
r = Report("docs/rag_report.md", title="RAG report")
secs, fixed = section_chunks(), fixed_chunks()
text = load_policies()
assert len(secs) == 12
r.h("1. Chunking")
r.add(f"Section chunker: **{len(secs)}** chunks (P01-P12). Fixed-size chunker (200 chars): **{len(fixed)}** chunks.")


def midword(c):
    s, e = c["start"], c["end"]
    a = s > 0 and text[s - 1].isalnum() and text[s].isalnum()
    b = e < len(text) and text[e - 1].isalnum() and text[e].isalnum()
    return a or b


ex = [c for c in fixed if midword(c)][:3]
r.add("Three fixed-size chunks that cut mid-word:\n\n" + "\n".join(f"- `{c['chunk_id']}`: {c['text']!r}" for c in ex))
r.add("**WRITE BY HAND: explain what such cuts do (a half-word or half-sentence loses the threshold or condition, e.g. a number separated from its unit, so the chunk can mislead or embed poorly).**")

# 2 embeddings + cosine
sv, fv = embed([c["text"] for c in secs]), embed([c["text"] for c in fixed])
assert sv.shape[1] == 384 and fv.shape[1] == 384
allv = np.vstack([sv, fv])
rng = np.random.default_rng(42)
pairs = [(rng.integers(len(allv)), rng.integers(len(allv))) for _ in range(30)]
maxdiff = max(abs(cosine_sim(allv[i], allv[j]) - cosine_similarity([allv[i]], [allv[j]])[0, 0]) for i, j in pairs)
assert maxdiff < 1e-6
r.h("2. Embeddings and cosine similarity")
r.add(f"Matrices have 384 columns. Own cosine_sim vs sklearn on {len(pairs)} pairs: largest absolute difference **{maxdiff:.2e}**.")

# 3 store
build_store()
r.h("3. Store")
r.add(f"Section store saved to `{STORE_PATH}` (chunk_id, text, vector per entry). `retrieve(query, k=3)` ranks by cosine similarity.")

# 4 evaluation
rows, h = [], {"sem": [0, 0], "fix": [0, 0], "kw": [0, 0]}
for i, (q, gold) in enumerate(Q, 1):
    sem = retrieve(q, 3)
    sid = [c["chunk_id"] for c in sem]
    qv = embed(q)[0]
    order = np.argsort([-cosine_sim(qv, v) for v in fv])[:3]
    fpol = [policies_overlapping(fixed[j], secs) for j in order]
    kw = [c["chunk_id"] for c in keyword_retrieve(q, secs, 3)]
    res = {"sem": (sid[0] == gold, gold in sid), "fix": (gold in fpol[0], any(gold in p for p in fpol)),
           "kw": (kw[0] == gold, gold in kw)}
    for k, (a, b) in res.items():
        h[k][0] += a; h[k][1] += b
    rows.append({"#": i, "question": q, "gold": gold, "semantic top1": sid[0], "fixed top1 (policies overlapped)": "/".join(fpol[0]), "keyword top1": kw[0]})
r.h("4. Retrieval evaluation (12 questions)")

r.add(md_table(pd.DataFrame({"method": ["semantic sections", "semantic fixed-200", "keyword baseline"],
    "hit@1": [f"{h[k][0]}/12 ({100*h[k][0]/12:.0f}%)" for k in ["sem", "fix", "kw"]],
    "hit@3": [f"{h[k][1]}/12 ({100*h[k][1]/12:.0f}%)" for k in ["sem", "fix", "kw"]]}), index=False))

r.add(md_table(pd.DataFrame(rows), index=False))
r.add("**WRITE BY HAND: for each question where keyword failed but semantic succeeded, one phrase for the vocabulary gap (e.g. 'raita' vs 'item', 'stone cold' vs 'cold, stale', 'coupons' vs 'promo codes', 'SIM/number' vs 'mobile number', 'hour wait' vs 'minutes'); for every semantic failure, a likely reason.**")

# 6 hallucination check
r.h("5. Hallucination check")
allq = [(q, g) for q, g in Q] + [(q, None) for q in OOS]
out = []
for q, g in allq:
    a = llm.answer(q)
    out.append({"question": q, "gold": g or "(out of scope)", "top1": a["top1"], "score": a["score"], "answer": a["answer"][:70]})
o = pd.DataFrame(out)
ins, oos = o.iloc[:12], o.iloc[12:]
sug = (oos.score.max() + ins.score.min()) / 2
refused = lambda d: (d.answer.str.startswith("No policy found")).sum()
r.add(md_table(o, index=False))
r.add(f"- Max out-of-scope top-1 score: **{oos.score.max():.4f}**; min in-scope top-1 score: **{ins.score.min():.4f}**; midpoint suggestion: **{sug:.4f}**.\n- **MIN_SCORE in src/llm.py = {llm.MIN_SCORE}** (evidence: the gap between the two groups above).\n- Correct policy ID returned for in-scope: **{int((ins.top1 == ins.gold).sum() - 0)}/12** (before refusals); in-scope wrongly refused: **{refused(ins)}**.\n- Out-of-scope correctly refused: **{refused(oos)}/3**.")
r.h("6. RAG versus fine-tuning")
r.add("""- A policy handbook changes often (for example the 30- and 60-minute delay limits or the INR credits), and retrieval reads the current text at question time.
- Updating means editing policies.md and rebuilding the small vector store, which takes seconds and costs nothing.
- Retraining or fine-tuning a model for every wording change would be slow, need data and compute, and may still leave old rules baked into the weights.
- Retrieval lets the answer cite the exact policy ID, so a care manager can verify it against the source.
- A model that was never shown the new policy cannot be corrected without retraining, whereas retrieval is auditable and removable.
- Retrieval also reduces invented rules, because the prompt forces the answer to stay inside the retrieved context.
- A trained model is the better tool for refund-risk prediction (Part B): it must learn statistical patterns from thousands of past orders (delay, rating, items) that no document states in words.""")
print("Suggested MIN_SCORE:", sug)