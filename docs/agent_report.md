# Agent report

## 1. Rule table (matches src/agent.py, evaluated top to bottom)

| # | Condition | Tools / action |
|---|---|---|
| 0 | empty or whitespace message | refuse politely, no tool |
| 0 | any malformed order ID (ORD + not exactly 6 digits) | refuse politely, no tool |
| 1 | message asks about an earlier turn ("what did I ask", "earlier") | vector-memory recall, first context chunk tagged [MEMORY] |
| 2 | message asks about remembered facts ("remind me", "my name", "which order") | read key facts, chunk tagged [MEMORY] |
| 3 | greeting without a question | no tool, greeting from key facts |
| 4 | well-formed order ID in the message, or a remembered ID when the message mentions late/delay/compensation/credit/wait | get_order_details; if error -> polite refusal and stop; else check_delay_compensation then predict_refund_risk |
| 5 | everything else (policy question or complaint without an order) | search_policy; answered only if top-1 score >= MIN_SCORE, otherwise "No policy found for this question." |

The ticket category (Part C) is recorded in the Thought and the trace; it does not override rules 0 to 5.

## 2. Validation behaviour

Message: `'Where is ORD00026?'`  
Tools called: []  
Answer: Sorry, ORD00026 does not look like a valid order ID. Order IDs are ORD followed by six digits, for example ORD000123. Could you check and resend it?  
Trace: `['perceive', 'refuse']`

Message: `'   '`  
Tools called: []  
Answer: I did not receive a message. Could you tell me how I can help with your order?  
Trace: `['perceive', 'refuse']`

Message: `'ORD999999 never reached me'`  
Tools called: ['get_order_details']  
Answer: Sorry, I could not find order ORD999999. Please double-check the ID and try again.  
Trace: `['perceive', 'get_order_details', 'refuse']`

## 3. Scripted 12-turn session

| turn | user | answer | tools | buffer_tokens | older_dropped | recalled | memory_component |
|---|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Hello Aarav! I can help with late deliveries, refunds, payments and care policies. How can I help? [MEMORY] | - | 24 | False | - | key_facts |
| 2 | My order ORD000266 was very late. | Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 the late-delivery credit is INR 100. Refund-risk score 0.80 (high, a human reviews it). [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 64 | False | turn 1 (0.15) | - |
| 3 | Will I get any compensation for it? | Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 the late-delivery credit is INR 100. Refund-risk score 0.80 (high, a human reviews it). [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 105 | False | turn 2 (0.11); turn 1 (0.05) | key_facts |
| 4 | Also what is the refund timeline for UPI? | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 134 | True | turn 2 (0.27); turn 3 (0.22) | - |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 129 | True | turn 2 (0.24); turn 3 (0.15) | - |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 130 | True | turn 5 (0.22); turn 2 (0.13) | - |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 115 | True | turn 2 (0.19); turn 3 (0.19) | - |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 148 | True | turn 2 (0.19); turn 7 (0.13) | - |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 131 | True | turn 4 (0.32); turn 7 (0.31) | - |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 134 | True | turn 7 (0.42); turn 9 (0.23) | - |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav and the last order you mentioned is ORD000266. [MEMORY] | - | 118 | True | turn 2 (0.49); turn 3 (0.19) | key_facts |
| 12 | What did I ask earlier about changing my number? | Earlier you asked (turn 6, similarity 0.56): "How do I change my registered mobile number?" [MEMORY] | - | 143 | True | turn 6 (0.56); turn 11 (0.31) | vector_memory |


Turn 3 ("Will I get any compensation for it?") has no order ID, so the agent used the key-facts dictionary, which held last_order_id = ORD000266 from turn 2, and answered with a delay of 104 minutes and INR 100 under P01. By turn 11 the buffer view had dropped the older turns (older_dropped = True at that turn), so the name and order were answered from the key facts (name = Aarav, last_order_id = ORD000266), tagged [MEMORY]. Turn 12 was answered by vector memory: the most similar past turn was turn 6 ("How do I change my registered mobile number?") with similarity turn 6 (0.56); turn 11 (0.31), and the answer quoted it.



## 4. Scenario evaluation (fresh session each)

| # | message | tools | delay | compensation_inr | expected | match |
|---|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 104.0000 | 100.0000 | (104, 100) | True |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | 58.0000 | 50.0000 | (58, 50) | True |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | 30.0000 | 50.0000 | (30, 50) | True |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | 29.0000 | 0.0000 | (29, 0) | True |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 8.0000 | 0.0000 | (8, 0) | True |
| 6 | ORD999999 never reached me | get_order_details | nan | nan | notfound | True |
| 7 | Where is ORD00026? | - | nan | nan | malformed | True |
| 8 | How long does a card refund take? | search_policy | nan | nan | P02 | True |

## 5. Single agent or several

- One agent is enough because every request is short, stateless apart from memory, and uses the same four tools.
- A single loop keeps the trace simple: each Thought, Action, Observation is in one place, so a reviewer can follow it.
- Splitting would add hand-offs (and chances to lose the order ID) without adding capability at this size.
- I would split it if the tool set grew a lot (billing, restaurant, rider-dispatch) or needed different permissions.
- A Triage agent would classify the message and pass the category and order ID to a Resolution agent.
- A Policy agent would own retrieval and pass back the cited policy chunk and score.
- A Risk agent would own the refund-risk model and pass back probability and the human-review flag.
- Session memory (key facts) would be the shared object handed between them.

