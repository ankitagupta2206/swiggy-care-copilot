import re, json
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from src.text import embed

POLICY_PATH = "data/raw/policies.md"
STORE_PATH = "data/processed/section_store.json"
HEAD = re.compile(r"^## (P\d{2}) - (.+)$", re.M)


def load_policies():
    return open(POLICY_PATH, encoding="utf-8").read()


def section_chunks(text=None):
    text = text or load_policies()
    ms = list(HEAD.finditer(text))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        out.append({"chunk_id": m.group(1), "title": m.group(2), "text": text[m.start():end].strip(),
                    "start": m.start(), "end": end})
    return out


def fixed_chunks(text=None, size=200):
    text = text or load_policies()
    return [{"chunk_id": f"F{i//size:02d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def policies_overlapping(chunk, sections):
    return [s["chunk_id"] for s in sections if chunk["start"] < s["end"] and chunk["end"] > s["start"]]


def cosine_sim(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_store(path=STORE_PATH):
    secs = section_chunks()
    vecs = embed([s["text"] for s in secs])
    assert vecs.shape[1] == 384
    store = [{"chunk_id": s["chunk_id"], "text": s["text"], "vector": v.tolist()} for s, v in zip(secs, vecs)]
    json.dump(store, open(path, "w"))
    return store


def load_store(path=STORE_PATH):
    try:
        return json.load(open(path))
    except FileNotFoundError:
        return build_store(path)


def retrieve(query, k=3, store=None):
    store = store or load_store()
    q = embed(query)[0]
    scored = [{"chunk_id": e["chunk_id"], "text": e["text"], "score": cosine_sim(q, e["vector"])} for e in store]
    return sorted(scored, key=lambda d: -d["score"])[:k]


def keyword_retrieve(query, chunks, k=3):
    words = {w for w in re.findall(r"[a-z]+", query.lower()) if w not in ENGLISH_STOP_WORDS}
    sc = [(len(words & set(re.findall(r"[a-z]+", c["text"].lower()))), c) for c in chunks]
    sc = sorted(sc, key=lambda x: -x[0])[:k]       # stable: ties keep handbook order
    return [{"chunk_id": c["chunk_id"], "score": s} for s, c in sc]