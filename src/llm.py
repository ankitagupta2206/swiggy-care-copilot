import re
from src.rag import retrieve

MIN_SCORE = 0.25      # replace with the value suggested by src.rag_eval (see Part D task 6)
INSUFFICIENT = "No policy found for this question."

GOAL = "You are a Swiggy care assistant. Answer the customer's question using only the Context below."
CONSTRAINT = ("- Answer ONLY from the Context.\n- Cite the policy ID (or [MEMORY]) in square brackets at the end.\n"
              "- If the Context does not contain the answer, reply exactly: No policy found for this question.\n"
              "- Keep the answer under 80 words.")
FORMAT = "<one or two plain sentences from the context> [SOURCE_TAG]"
EXAMPLES = """Example 1 (answer with citation)
Context: [P05] If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.
Question: My money was debited but no order was placed.
Answer: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. [P05]

Example 2 (refusal, no policy applies)
Context: CONTEXT_STATUS: INSUFFICIENT
Question: What is the capital of Australia?
Answer: No policy found for this question."""


def _body(text):
    lines = text.strip().split("\n")
    if lines and lines[0].startswith("##"):
        lines = lines[1:]
    return " ".join(" ".join(lines).split())


def save_system_prompt(path="prompts/system_prompt.md"):
    open(path, "w", encoding="utf-8").write(
        f"## Goal\n{GOAL}\n\n## Constraint\n{CONSTRAINT}\n\n## Format\n{FORMAT}\n\n## Example\n{EXAMPLES}\n")


def build_prompt(query, chunks, history=None, facts=None, recalled=None, sufficient=True):
    """chunks: list of {'source': 'P05'|'MEMORY', 'text': ...}. First chunk drives the mock answer."""
    ctx = [f"CONTEXT_STATUS: {'SUFFICIENT' if sufficient else 'INSUFFICIENT'}"]
    if sufficient:
        ctx += [f"[{c['source']}] {_body(c['text'])}" for c in chunks]
    hist = history if isinstance(history, str) else "\n".join(f"{h['role']}: {h['text']}" for h in (history or []))
    fct = "\n".join(f"{k}: {v}" for k, v in (facts or {}).items())
    rec = "\n".join(f"turn {x['turn']} (sim {x['score']:.2f}): {x['text']}" for x in (recalled or []))
    return (f"## Goal\n{GOAL}\n\n## Context\n" + "\n".join(ctx) + f"\n\n## Constraint\n{CONSTRAINT}\n\n"
            f"## Format\n{FORMAT}\n\n## Example\n{EXAMPLES}\n\n## Key facts\n{fct or '(none)'}\n\n"
            f"## History\n{hist or '(none)'}\n\n## Recalled turns\n{rec or '(none)'}\n\n## Question\n{query}\n")


def mock_llm(prompt):
    """Deterministic: answer from the FIRST context chunk only; no network."""
    m = re.search(r"## Context\n(.*?)\n## Constraint", prompt, re.S)
    if not m or "CONTEXT_STATUS: INSUFFICIENT" in m.group(1):
        return INSUFFICIENT
    mm = re.search(r"^\[([^\]]+)\]\s+(.*)$", m.group(1), re.M)
    if not mm:
        return INSUFFICIENT
    tag, text = mm.group(1), mm.group(2).strip()
    words = text.split()
    if len(words) > 70:
        text = " ".join(words[:70]) + "..."
    return f"{text} [{tag}]"


def is_sufficient(chunks):
    return bool(chunks) and chunks[0]["score"] >= MIN_SCORE


def answer(query, k=3):
    chunks = retrieve(query, k=k)
    ok = is_sufficient(chunks)
    prompt = build_prompt(query, [{"source": c["chunk_id"], "text": c["text"]} for c in chunks], [], sufficient=ok)
    return {"answer": mock_llm(prompt), "top1": chunks[0]["chunk_id"], "score": chunks[0]["score"], "prompt": prompt}