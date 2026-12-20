import pandas as pd
from src.agent import run_agent
from src.memory import Memory
from src.utils import Report, md_table

r = Report("docs/agent_report.md", title="Agent report")
r.h("1. Rule table (matches src/agent.py, evaluated top to bottom)")
r.add("""| # | Condition | Tools / action |
|---|---|---|
| 0 | empty or whitespace message | refuse politely, no tool |
| 0 | any malformed order ID (ORD + not exactly 6 digits) | refuse politely, no tool |
| 1 | message asks about an earlier turn ("what did I ask", "earlier") | vector-memory recall, first context chunk tagged [MEMORY] |
| 2 | message asks about remembered facts ("remind me", "my name", "which order") | read key facts, chunk tagged [MEMORY] |
| 3 | greeting without a question | no tool, greeting from key facts |
| 4 | well-formed order ID in the message, or a remembered ID when the message mentions late/delay/compensation/credit/wait | get_order_details; if error -> polite refusal and stop; else check_delay_compensation then predict_refund_risk |
| 5 | everything else (policy question or complaint without an order) | search_policy; answered only if top-1 score >= MIN_SCORE, otherwise "No policy found for this question." |

The ticket category (Part C) is recorded in the Thought and the trace; it does not override rules 0 to 5.""")

r.h("2. Validation behaviour")
for m in ["Where is ORD00026?", "   ", "ORD999999 never reached me"]:
    o = run_agent(m, Memory())
    r.add(f"Message: `{m!r}`  \nTools called: {o['tools_called']}  \nAnswer: {o['answer']}  \nTrace: `{[ (t['action']) for t in o['trace']]}`")

r.h("3. Scripted 12-turn session")
TURNS = ["Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?",
         "Also what is the refund timeline for UPI?", "Can I use two promo codes next time?",
         "How do I change my registered mobile number?", "Do Gold members get free delivery?",
         "The app freezes on the cart page.", "What is the cancellation fee after the restaurant accepts?",
         "Is Cash on Delivery allowed for a 2500 rupee order?",
         "Remind me which order I complained about and what is my name?",
         "What did I ask earlier about changing my number?"]
mem, rows = Memory(), []
for i, t in enumerate(TURNS, 1):
    o = run_agent(t, mem)
    view = mem.history_for_prompt()
    assert Memory.tokens(view) <= 150
    rows.append({"turn": i, "user": t, "answer": o["answer"], "tools": ", ".join(o["tools_called"]) or "-",
                 "buffer_tokens": Memory.tokens(view), "older_dropped": len(view) < len(mem.buffer),
                 "recalled": "; ".join(f"turn {x['turn']} ({x['score']:.2f})" for x in o["recalled"]) or "-",
                 "memory_component": o["memory_used"] or "-"})
r.add(md_table(pd.DataFrame(rows), index=False))
r.add("**WRITE BY HAND: confirm turn 3 uses key facts (remembered order, 104 min, INR 100), turn 11 uses key facts after older turns were dropped from the buffer view, turn 12 uses vector memory and names turn 6 with its similarity score.**")

r.h("4. Scenario evaluation (fresh session each)")
S = [("ORD000266 was delivered so late, what do I get?", (104, 100)), ("Order ORD000047 arrived late", (58, 50)),
     ("ORD000009 reached after a long wait", (30, 50)), ("ORD000001 was a bit late", (29, 0)),
     ("ORD000002 was fine, just checking the status", (8, 0)), ("ORD999999 never reached me", "notfound"),
     ("Where is ORD00026?", "malformed"), ("How long does a card refund take?", "P02")]
srows = []
for i, (m, exp) in enumerate(S, 1):
    o = run_agent(m, Memory())
    if isinstance(exp, tuple):
        ok = (o["delay_min"], o["compensation_inr"]) == exp
    elif exp == "notfound":
        ok = o["tools_called"] == ["get_order_details"]
    elif exp == "malformed":
        ok = o["tools_called"] == []
    else:
        ok = o["tools_called"] == ["search_policy"] and "[P02]" in o["answer"]
    srows.append({"#": i, "message": m, "tools": ", ".join(o["tools_called"]) or "-", "delay": o["delay_min"],
                  "compensation_inr": o["compensation_inr"], "expected": str(exp), "match": ok})
r.add(md_table(pd.DataFrame(srows), index=False))

r.h("5. Single agent or several")
r.add("""- One agent is enough because every request is short, stateless apart from memory, and uses the same four tools.
- A single loop keeps the trace simple: each Thought, Action, Observation is in one place, so a reviewer can follow it.
- Splitting would add hand-offs (and chances to lose the order ID) without adding capability at this size.
- I would split it if the tool set grew a lot (billing, restaurant, rider-dispatch) or needed different permissions.
- A Triage agent would classify the message and pass the category and order ID to a Resolution agent.
- A Policy agent would own retrieval and pass back the cited policy chunk and score.
- A Risk agent would own the refund-risk model and pass back probability and the human-review flag.
- Session memory (key facts) would be the shared object handed between them.""")
print(pd.DataFrame(srows)[["#", "match"]])