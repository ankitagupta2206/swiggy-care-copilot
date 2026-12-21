# API log

## Start command

```
uvicorn app:app --host 127.0.0.1 --port 8000
```

## /predict-risk

**Call 1** (HTTP 200, 676.4 ms)

Request:
```json
{
  "customer_id": "C0878",
  "order_id": "ORD001627",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766
}
```
Response:
```json
{
  "risk_probability": 0.23616012930870056,
  "threshold": 0.2,
  "is_high_risk": true
}
```

**Call 2** (HTTP 200, 22.7 ms)

Request:
```json
{
  "customer_id": "C0647",
  "order_id": "ORD003968",
  "order_date": "2026-04-06",
  "order_hour": 20,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 3,
  "order_value_inr": 288,
  "delivery_distance_km": 4.9,
  "promised_eta_min": 40,
  "actual_delivery_min": 61,
  "restaurant_rating": 4.1,
  "customer_age": 55.0,
  "customer_tenure_days": 673,
  "orders_last_90d": 14,
  "avg_order_value_inr": 223
}
```
Response:
```json
{
  "risk_probability": 0.10856503993272781,
  "threshold": 0.2,
  "is_high_risk": false
}
```

**Call 3** (HTTP 422, 9.8 ms)

Request:
```json
{
  "customer_id": "C0788",
  "order_id": "ORD001259",
  "order_date": "2026-06-17",
  "order_hour": 99,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337
}
```
Response:
```json
{
  "detail": [
    {
      "type": "less_than_equal",
      "loc": [
        "body",
        "order_hour"
      ],
      "msg": "Input should be less than or equal to 23",
      "input": 99,
      "ctx": {
        "le": 23
      }
    }
  ]
}
```

## /triage

**Call 1** (HTTP 200, 28856.0 ms)

Request:
```json
{
  "text": "my order is very late and the rider is not answering"
}
```
Response:
```json
{
  "category": "late_delivery",
  "confidence": 0.9980105757713318
}
```

**Call 2** (HTTP 200, 20.1 ms)

Request:
```json
{
  "text": "money got debited but order not confirmed"
}
```
Response:
```json
{
  "category": "payment_failure",
  "confidence": 0.9986439347267151
}
```

**Call 3** (HTTP 422, 4.8 ms)

Request:
```json
{
  "text": "   "
}
```
Response:
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "text"
      ],
      "msg": "Value error, text must not be empty",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

## /ask

**Call 1** (HTTP 200, 51.6 ms)

Request:
```json
{
  "message": "How long does a card refund take?",
  "session_id": "s1"
}
```
Response:
```json
{
  "session_id": "s1",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "Perceive: category=refund_status, order ids found=[]",
      "action": "perceive",
      "action_input": {
        "text": "How long does a card refund take?"
      },
      "observation": {
        "category": "refund_status",
        "confidence": 0.992,
        "order_ids": []
      }
    },
    {
      "thought": "No order involved (category refund_status): answer from policy retrieval.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": {
        "query": "How long does a card refund take?",
        "results": [
          {
            "chunk_id": "P02",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "score": 0.7222
          },
          {
            "chunk_id": "P01",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "score": 0.379
          },
          {
            "chunk_id": "P05",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "score": 0.3724
          }
        ]
      }
    },
    {
      "thought": "Observe: pass the tool results to the mock LLM through build_prompt.",
      "action": "mock_llm",
      "action_input": {
        "first_chunk": "P02"
      },
      "observation": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"
    }
  ],
  "tools_called": [
    "search_policy"
  ]
}
```

**Call 2** (HTTP 200, 79.3 ms)

Request:
```json
{
  "message": "ORD000266 was delivered so late, what do I get?",
  "session_id": "s1"
}
```
Response:
```json
{
  "session_id": "s1",
  "answer": "Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 the late-delivery credit is INR 100. Refund-risk score 0.80 (high, a human reviews it). [P01]",
  "trace": [
    {
      "thought": "Perceive: category=late_delivery, order ids found=['ORD000266']",
      "action": "perceive",
      "action_input": {
        "text": "ORD000266 was delivered so late, what do I get?"
      },
      "observation": {
        "category": "late_delivery",
        "confidence": 0.642,
        "order_ids": [
          "ORD000266"
        ]
      }
    },
    {
      "thought": "Order ORD000266 (category late_delivery): look up the order first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Apply policy P01 to the delay.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Score refund risk for this order.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7966,
        "threshold": 0.2,
        "is_high_risk": true
      }
    },
    {
      "thought": "Observe: pass the tool results to the mock LLM through build_prompt.",
      "action": "mock_llm",
      "action_input": {
        "first_chunk": "P01"
      },
      "observation": "Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 the late-delivery credit is INR 100. Refund-risk score 0.80 (high, a human reviews it). [P01]"
    }
  ],
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ]
}
```

**Call 3** (HTTP 422, 2.5 ms)

Request:
```json
{
  "message": "Where is ORD00026?"
}
```
Response:
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "input": {
        "message": "Where is ORD00026?"
      }
    }
  ]
}
```

## Batch versus real-time

| mode | total | per_order_ms |
|---|---|---|
| predict_one (avg of 100 calls) | 1412 ms for 100 | 14.1189 |
| predict_batch (4,000 orders) | 54 ms | 0.0136 |

Largest |predict_one - predict_batch| over 20 orders: **0.00e+00** (must be < 1e-9).

**Use cases:** the nightly list of orders to check proactively should use batch mode: thousands of orders are scored together with a far lower cost per order, and nobody is waiting. A live chat message, a support agent's screen, or the `/predict-risk` API call needs a single answer immediately, so it uses real-time `predict_one`, accepting the higher per-order overhead of rebuilding features for each call.

