import json
import nltk
import numpy as np, pandas as pd, torch, torch.nn as nn, joblib
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from src import text as T
from src.utils import Report, md_table

nltk.download("wordnet", quiet=True); nltk.download("omw-1.4", quiet=True)
tk = pd.read_csv("data/raw/tickets.csv")
r = Report("docs/text_report.md", title="Text report")

# all 900 tickets must be clean
import re
bad = [s for s in tk.ticket_text if any(re.search(p, " ".join(T.clean_text(s))) for p in [r"http", r"@", r"#", r"\d", r"[^\w\s]"])]
assert not bad, bad[:3]

# ---- 1. cleaning
r.h("1. Cleaning and preprocessing")
ex = tk.sample(5, random_state=42)
r.add(md_table(pd.DataFrame({"original": ex.ticket_text.values,
                             "clean_text": [" ".join(T.clean_text(s)) for s in ex.ticket_text],
                             "preprocess (stop words + stem)": [T.prep_str(s) for s in ex.ticket_text]}), index=False))
lem = WordNetLemmatizer()
vocab = sorted({t for s in tk.ticket_text for t in T.clean_text(s) if t not in ENGLISH_STOP_WORDS})
diff = [(w, T._stem.stem(w), lem.lemmatize(w)) for w in vocab if T._stem.stem(w) != lem.lemmatize(w)]
r.add("Words where stemming and lemmatization differ (first 12):\n\n" + md_table(pd.DataFrame(diff[:12], columns=["word", "stem (chosen)", "lemma"]), index=False))
r.add("**WRITE BY HAND: pick three words from this table; say you chose stemming (fast, no POS tags or dictionary needed, merges delay/delayed/delays, and routing only needs a shared token, not a real word) and why that suits care routing.**")

# ---- 2. BoW / TF-IDF
prep = [T.prep_str(s) for s in tk.ticket_text]
bow = CountVectorizer(token_pattern=r"\S+", lowercase=False).fit_transform(prep)
tv = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
tf = tv.fit_transform(prep)
zp = lambda m: 100 * (1 - m.nnz / (m.shape[0] * m.shape[1]))
r.h("2. Bag of Words and TF-IDF")
r.add(md_table(pd.DataFrame([{"matrix": "BoW", "shape": bow.shape, "zero_cells_pct": zp(bow)},
                             {"matrix": "TF-IDF", "shape": tf.shape, "zero_cells_pct": zp(tf)}]), index=False)
      + f"\n\nVocabulary size: {len(tv.vocabulary_)}.")
corpus = [p.split() for p in prep]
di = next(i for i, d in enumerate(corpus) if "refund" in d)
doc = corpus[di]
term = "refund"
cnt, n_terms = doc.count(term), len(doc)
dfreq = sum(1 for d in corpus if term in d)
tfv, idfv = cnt / n_terms, float(np.log(len(corpus) / dfreq))
val = T.tfidf_manual(corpus, di, term)
r.add(f"""Ticket index {di}: "{tk.ticket_text[di]}"  
Preprocessed tokens: `{doc}`

- count of "{term}" = {cnt}; total terms = {n_terms}; tf = {cnt}/{n_terms} = {tfv:.4f}
- documents = {len(corpus)}; documents containing "{term}" = {dfreq}; idf = ln({len(corpus)}/{dfreq}) = {idfv:.4f}
- tf-idf = {tfv:.4f} x {idfv:.4f} = **{tfv*idfv:.4f}**; tfidf_manual returned {val:.4f}""")
top5 = sorted({t: T.tfidf_manual(corpus, di, t) for t in set(doc)}.items(), key=lambda x: -x[1])[:5]
r.add("Top five terms of this ticket (tfidf_manual):\n\n" + md_table(pd.DataFrame(top5, columns=["term", "tfidf"]), index=False))

# ---- 3. class balance
r.h("3. Class balance")
r.add(md_table(tk.category.value_counts().to_frame("tickets"), index_name="category"))

# ---- 4. classifier 1
tr, te = T.split_tickets()
classes = sorted(tr.category.unique())
json.dump(classes, open("models/ticket_classes.json", "w"))
pipe = Pipeline([("tfidf", TfidfVectorizer(preprocessor=T.prep_str, token_pattern=r"\S+", ngram_range=(1, 2), min_df=2)),
                 ("clf", LogisticRegression(max_iter=2000, C=10, random_state=42))]).fit(tr.ticket_text, tr.category)
joblib.dump(pipe, "models/ticket_tfidf_v1.pkl")
pred1 = pipe.predict(te.ticket_text)


def report_tables(yt, yp, name):
    rep = classification_report(yt, yp, labels=classes, output_dict=True, zero_division=0)
    t = pd.DataFrame(rep).T.loc[classes + ["macro avg"], ["precision", "recall", "f1-score", "support"]]
    cm = pd.DataFrame(confusion_matrix(yt, yp, labels=classes), index=[f"true: {c}" for c in classes],
                      columns=[f"pred: {c}" for c in classes])
    r.add(f"**{name}: per-class metrics**\n\n" + md_table(t, index_name="class"))
    r.add(f"**{name}: confusion matrix**\n\n" + md_table(cm, index_name=""))
    return f1_score(yt, yp, average="macro")


r.h("4. Classifier 1: TF-IDF + logistic regression")
f1_a = report_tables(te.category, pred1, "TF-IDF + LR")
r.add(f"Test macro-F1: **{f1_a:.4f}**. Vectoriser fitted on the 720 training tickets only. Saved to models/ticket_tfidf_v1.pkl.")

# ---- 5. classifier 2
torch.manual_seed(42)
E_tr = T.embed([T.clean_str(s) for s in tr.ticket_text])
E_te = T.embed([T.clean_str(s) for s in te.ticket_text])
assert E_tr.shape[1] == 384 and E_te.shape[1] == 384
ci = {c: i for i, c in enumerate(classes)}
Xt, Xe = torch.tensor(E_tr, dtype=torch.float32), torch.tensor(E_te, dtype=torch.float32)
yt_ = torch.tensor(tr.category.map(ci).values)
ye_ = te.category.map(ci).values
net = T.make_mlp()
crit = nn.CrossEntropyLoss()
LR, WD, EPOCHS = 0.01, 1e-4, 150
opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
log = []
for ep in range(1, EPOCHS + 1):
    net.train()
    opt.zero_grad()                 # 1 clear gradients
    logits = net(Xt)                # 2 forward pass
    loss = crit(logits, yt_)        # 3 loss
    loss.backward()                 # 4 backward pass
    opt.step()                      # 5 update
    if ep % 10 == 0:
        log.append({"epoch": ep, "train_loss": loss.item()})
net.eval()
with torch.no_grad():
    pred2 = net(Xe).argmax(1).numpy()
    train_acc = (net(Xt).argmax(1) == yt_).float().mean().item()
torch.save(net.state_dict(), "models/ticket_mlp_v1.pt")
pred2_names = np.array(classes)[pred2]
r.h("5. Classifier 2: MiniLM embeddings (384-d) + PyTorch MLP")
r.add(f"Architecture: Linear(384,128) - ReLU - Dropout(0.3) - Linear(128,6). Optimiser Adam, learning rate {LR}, {EPOCHS} epochs, full batch. Regularisation: dropout 0.3 (stops units co-adapting) plus weight decay {WD} (shrinks weights). Loss: CrossEntropyLoss on raw logits.")
r.add(md_table(pd.DataFrame(log), index=False))
f1_b = report_tables(te.category, pred2_names, "Embeddings + MLP")
test_acc = (pred2_names == te.category.values).mean()
r.add(f"Macro-F1: **{f1_b:.4f}**. Train accuracy {train_acc:.4f} vs test accuracy {test_acc:.4f}. Weights saved to models/ticket_mlp_v1.pt.")
r.add("**WRITE BY HAND: two sentences: what the falling loss shows and whether the train-vs-test gap suggests overfitting.**")

# ---- 6. compare
cmp_ = pd.DataFrame({"TF-IDF+LR F1": [f1_score(te.category, pred1, labels=[c], average="macro") for c in classes],
                     "MLP F1": [f1_score(te.category, pred2_names, labels=[c], average="macro") for c in classes]}, index=classes)
cmp_.loc["MACRO"] = [f1_a, f1_b]
r.h("6. Comparison and error analysis")
r.add(md_table(cmp_, index_name="class"))
err = []
better = ("TF-IDF+LR", pred1) if f1_a >= f1_b else ("MLP", pred2_names)
other = ("MLP", pred2_names) if better[0] == "TF-IDF+LR" else ("TF-IDF+LR", pred1)
for who, pr in [better, other]:
    for t, true, p in zip(te.ticket_text, te.category, pr):
        if true != p and t not in [e["ticket"] for e in err]:
            cause = ("second distracting complaint (contains an 'also' clause)" if ", also" in t.lower()
                     else "vocabulary overlap / ambiguous wording (verify by hand)")
            err.append({"classifier": who, "ticket": t, "true": true, "predicted": p, "likely_cause": cause})
    if len(err) >= 8:
        break
r.add(md_table(pd.DataFrame(err[:8]), index=False))
r.add("**WRITE BY HAND: review each cause above and correct it; state which classifier you route with (set CHOSEN in src/text.py accordingly; TF-IDF is faster, needs no GPU/model download and is usually as good on this keyword-heavy data) and why.**")
print(f1_a, f1_b, T.classify_ticket("my order has not arrived and it is late"))