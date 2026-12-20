import re
from src.rag import cosine_sim
from src.text import embed

MAX_CONTEXT_TOKENS = 150
NAME_RE = re.compile(r"(?i:\bi am|\bmy name is)\s+([A-Z][a-z]+)")
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
ORDER_RE = re.compile(r"\bORD\d{6}\b", re.I)


class Memory:
    def __init__(self):
        self.buffer = []       # [{'role': 'user'|'AI', 'text': ...}]
        self.facts = {}        # name, city, last_order_id
        self.vectors = []      # [{'turn', 'text', 'vec'}] user turns only
        self.turn = 0

    def get_fact(self, key, default=None):
        return self.facts.get(key, default)

    def _update_facts(self, text):
        m = NAME_RE.search(text)
        if m:
            self.facts["name"] = m.group(1)
        m = CITY_RE.search(text)
        if m:
            self.facts["city"] = m.group(1)
        ids = ORDER_RE.findall(text)
        if ids:
            self.facts["last_order_id"] = ids[-1].upper()

    def add_turn(self, role, text):
        self.buffer.append({"role": role, "text": text})
        if role == "user":
            self.turn += 1
            self._update_facts(text)
            if text.strip():
                self.vectors.append({"turn": self.turn, "text": text, "vec": embed(text)[0]})

    def history_for_prompt(self):
        """Most recent turns fitting MAX_CONTEXT_TOKENS (words). Older turns leave this view only."""
        view, used = [], 0
        for t in reversed(self.buffer):
            n = len(t["text"].split())
            if used + n > MAX_CONTEXT_TOKENS:
                break
            view.append(t)
            used += n
        return list(reversed(view))

    @staticmethod
    def tokens(view):
        return sum(len(t["text"].split()) for t in view)

    def recall(self, query, k=2):
        if not self.vectors or not query.strip():
            return []
        q = embed(query)[0]
        sc = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vec"])} for v in self.vectors]
        return sorted(sc, key=lambda d: -d["score"])[:k]