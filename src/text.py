import re, json, math
from functools import lru_cache
import joblib, numpy as np, pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
ORDREF_RE = re.compile(r"\border\s*#\s*ord\d+")
HASH_RE = re.compile(r"#\w+")
_stem = PorterStemmer()
CHOSEN = "tfidf"    # set to "mlp" if the PyTorch model is clearly better (Part C task 6)


def clean_text(s):
    s = str(s).lower()
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = ORDREF_RE.sub(" ", s)
    s = HASH_RE.sub(" ", s)
    s = re.sub(r"[^a-z\s]", " ", s)     # removes punctuation and digits
    return s.split()


def preprocess(s):
    toks = [t for t in clean_text(s) if t not in ENGLISH_STOP_WORDS and len(t) > 1]
    return [_stem.stem(t) for t in toks]


def clean_str(s):
    return " ".join(clean_text(s))


def prep_str(s):
    return " ".join(preprocess(s))


def split_tickets(path="data/raw/tickets.csv"):
    df = pd.read_csv(path)
    return train_test_split(df, test_size=0.2, stratify=df["category"], random_state=42)


def tfidf_manual(corpus, doc_index, term):
    """tf = count/len(doc); idf = ln(N / df); returns tf*idf. corpus = list of token lists (or strings)."""
    docs = [d.split() if isinstance(d, str) else list(d) for d in corpus]
    doc = docs[doc_index]
    tf = doc.count(term) / len(doc)
    dfreq = sum(1 for d in docs if term in d)
    if dfreq == 0:
        return 0.0
    return tf * math.log(len(docs) / dfreq)


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


def embed(texts):
    if isinstance(texts, str):
        texts = [texts]
    return get_embedder().encode(list(texts), convert_to_numpy=True, show_progress_bar=False)


def make_mlp(d_in=384, hidden=128, n_out=6, p=0.3):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, n_out))


@lru_cache(maxsize=1)
def _tfidf():
    return joblib.load("models/ticket_tfidf_v1.pkl")


@lru_cache(maxsize=1)
def _mlp():
    import torch
    net = make_mlp()
    net.load_state_dict(torch.load("models/ticket_mlp_v1.pt"))
    net.eval()
    return net, json.load(open("models/ticket_classes.json"))


def classify_ticket(text):
    """Return (category, confidence) using the chosen router classifier."""
    if CHOSEN == "tfidf":
        pipe = _tfidf()
        proba = pipe.predict_proba([text])[0]
        classes = pipe[-1].classes_
    else:
        import torch
        net, classes = _mlp()
        with torch.no_grad():
            x = torch.tensor(embed(clean_str(text)), dtype=torch.float32)
            proba = torch.softmax(net(x), dim=1)[0].numpy()
    i = int(np.argmax(proba))
    return str(classes[i]), float(proba[i])