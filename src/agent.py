import re, json
from src import tools, llm
from src.text import classify_ticket

ID_RE = re.compile(r"\bORD\d+\b", re.I)
LATE_RE = re.compile(r"\b(late|delay\w*|compensat\w*|credit|wait\w*)\b", re.I)
RECALL_RE = re.compile(r"\b(what did i (ask|say)|i asked|earlier|previously)\b", re.I)
FACTS_RE = re.compile(r"\b(remind me|my name|which order|who am i)\b", re.I)
GREET_RE = re.compile(r"^\s*(hi|hello|hey)\b", re.I)


def _plain(x):
    return json.loads(json.dumps(x, default=str))


def run_agent(message, session):
    trace, called = [], []
    info = {"order_id": None, "delay_min": None, "compensation_inr": None, "memory_used": None}

    def step(thought, action, action_input, observation):
        trace.append({"thought": thought, "action": action, "action_input": action_input, "observation": observation})

    def call(name, thought, **kw):
        called.append(name)
        res = getattr(tools, name)(**kw)
        step(thought, name, kw, res)
        return res

    text = message if isinstance(message, str) else ""
    msg = text.strip()
    # ---------- PERCEIVE
    ids = [i.upper() for i in ID_RE.findall(msg)]
    good = [i for i in ids if tools.ORDER_RE.match(i)]
    bad = [i for i in ids if not tools.ORDER_RE.match(i)]
    category, conf = ("none", 0.0) if not msg else classify_ticket(msg)
    recalled = session.recall(msg, k=2) if msg else []     # before the new turn is stored
    history = session.history_for_prompt()
    session.add_turn("user", text)
    step(f"Perceive: category={category}, order ids found={ids}", "perceive", {"text": msg},
         {"category": category, "confidence": round(conf, 3), "order_ids": ids})

    def finish(answer):
        session.add_turn("AI", answer)
        return _plain({"answer": answer, "trace": trace, "tools_called": called, "category": category,
                       "confidence": round(conf, 3), "recalled": recalled, **info})

    def respond(chunks, sufficient=True):
        prompt = llm.build_prompt(msg, chunks, history, facts=dict(session.facts), recalled=recalled, sufficient=sufficient)
        ans = llm.mock_llm(prompt)
        step("Observe: pass the tool results to the mock LLM through build_prompt.", "mock_llm",
             {"first_chunk": chunks[0]["source"] if chunks else None}, ans)
        return finish(ans)

    # ---------- REASON: validation first
    if not msg:
        step("The message is empty, so I refuse politely and call no tool.", "refuse", {}, "empty message")
        return finish("I did not receive a message. Could you tell me how I can help with your order?")
    if bad:
        step(f"Order ID {bad} is malformed (needs ORD + 6 digits); refuse with no tool call.", "refuse", {"ids": bad}, "malformed id")
        return finish(f"Sorry, {bad[0]} does not look like a valid order ID. Order IDs are ORD followed by six digits, for example ORD000123. Could you check and resend it?")

    # ---------- REASON: choose path (rule table in docs/agent_report.md)
    if RECALL_RE.search(msg):
        info["memory_used"] = "vector_memory"
        if recalled:
            t = recalled[0]
            step("Memory question about an earlier turn: use vector memory recall.", "recall_memory", {"query": msg}, recalled)
            return respond([{"source": "MEMORY", "text": f"Earlier you asked (turn {t['turn']}, similarity {t['score']:.2f}): \"{t['text']}\""}])
        return respond([], sufficient=False)
    if FACTS_RE.search(msg):
        info["memory_used"] = "key_facts"
        f = session.facts
        info["order_id"] = f.get("last_order_id")
        step("Memory question about facts: read the key-facts dictionary.", "read_key_facts", {}, dict(f))
        name = f.get("name", "unknown (you have not told me yet)")
        order = f.get("last_order_id", "none mentioned yet")
        return respond([{"source": "MEMORY", "text": f"Your name is {name} and the last order you mentioned is {order}."}])
    if GREET_RE.search(msg) and "?" not in msg:
        info["memory_used"] = "key_facts"
        step("Greeting: no tools needed.", "greet", {}, "greeting")
        who = session.get_fact("name", "there")
        return respond([{"source": "MEMORY", "text": f"Hello {who}! I can help with late deliveries, refunds, payments and care policies. How can I help?"}])

    oid = good[0] if good else (session.get_fact("last_order_id", None) if LATE_RE.search(msg) else None)
    if oid:
        info["order_id"] = oid
        if not good:
            info["memory_used"] = "key_facts"
        d = call("get_order_details", f"Order {oid} (category {category}): look up the order first.", order_id=oid)
        if "error" in d:
            step("Order not found: stop and refuse politely, no other tool.", "refuse", {"order_id": oid}, d["error"])
            return finish(f"Sorry, I could not find order {oid}. Please double-check the ID and try again.")
        c = call("check_delay_compensation", "Apply policy P01 to the delay.", order_id=oid)
        rk = call("predict_refund_risk", "Score refund risk for this order.", order_id=oid)
        info["delay_min"], info["compensation_inr"] = c["delay_min"], c["compensation_inr"]
        credit = (f"the late-delivery credit is INR {c['compensation_inr']}" if c["compensation_inr"] > 0
                  else "no late-delivery credit applies because the delay is under 30 minutes")
        risk = "high, a human reviews it" if rk["is_high_risk"] else "below the review threshold"
        txt = (f"Order {oid} was promised in {d['promised_eta_min']} minutes and arrived in {d['actual_delivery_min']}, "
               f"a delay of {c['delay_min']} minutes. Under policy P01 {credit}. Refund-risk score {rk['risk_probability']:.2f} ({risk}).")
        return respond([{"source": "P01", "text": txt}])

    res = call("search_policy", f"No order involved (category {category}): answer from policy retrieval.", query=msg)
    chunks = [{"source": c["chunk_id"], "text": c["text"], "score": c["score"]} for c in res["results"]]
    return respond(chunks, sufficient=llm.is_sufficient(chunks))