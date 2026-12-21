import json, time, urllib.request, urllib.error
import pandas as pd
from src.predict import predict_one, predict_batch
from src.utils import Report, md_table

BASE = "http://127.0.0.1:8000"
FIELDS = ["customer_id", "order_id", "order_date", "order_hour", "city", "city_tier", "cuisine_category",
          "membership_level", "payment_mode", "weather", "items_count", "order_value_inr", "delivery_distance_km",
          "promised_eta_min", "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
          "orders_last_90d", "avg_order_value_inr"]


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req) as resp:
            code, body = resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        code, body = e.code, e.read().decode()
    return code, json.loads(body), (time.perf_counter() - t) * 1000


clean = pd.read_csv("data/processed/orders_clean.csv")
rec = lambda i: {k: json.loads(clean.iloc[[i]].to_json(orient="records"))[0][k] for k in FIELDS}
bad = rec(1); bad["order_hour"] = 99
cases = {
    "/predict-risk": [rec(0), rec(5), bad],
    "/triage": [{"text": "my order is very late and the rider is not answering"},
                {"text": "money got debited but order not confirmed"}, {"text": "   "}],
    "/ask": [{"message": "How long does a card refund take?", "session_id": "s1"},
             {"message": "ORD000266 was delivered so late, what do I get?", "session_id": "s1"},
             {"message": "Where is ORD00026?"}],
}
r = Report("docs/api_log.md", title="API log")
r.h("Start command")
r.code("uvicorn app:app --host 127.0.0.1 --port 8000")
for path, plist in cases.items():
    r.h(path)
    for i, p in enumerate(plist, 1):
        code, body, ms = post(path, p)
        r.add(f"**Call {i}** (HTTP {code}, {ms:.1f} ms)\n\nRequest:\n```json\n{json.dumps(p, indent=2)}\n```\nResponse:\n```json\n{json.dumps(body, indent=2)}\n```")

# batch vs real-time
rows = [json.loads(clean.iloc[[i]].to_json(orient="records"))[0] for i in range(100)]
predict_one(rows[0])    # warm-up: loads model files into the cache
t = time.perf_counter()
for x in rows:
    predict_one(x)
one_ms = (time.perf_counter() - t) * 1000 / 100
t = time.perf_counter()
out = predict_batch("data/processed/orders_clean.csv", "data/processed/batch_predictions.csv")
batch_s = time.perf_counter() - t
diff = max(abs(predict_one(rows[i]) - out.risk_probability.iloc[i]) for i in range(20))
r.h("Batch versus real-time")
r.add(md_table(pd.DataFrame([{"mode": "predict_one (avg of 100 calls)", "total": f"{one_ms*100:.0f} ms for 100", "per_order_ms": one_ms},
                             {"mode": "predict_batch (4,000 orders)", "total": f"{batch_s*1000:.0f} ms", "per_order_ms": batch_s * 1000 / len(out)}]), index=False))
r.add(f"Largest |predict_one - predict_batch| over 20 orders: **{diff:.2e}** (must be < 1e-9).")
r.add("""**Use cases:** the nightly list of orders to check proactively should use batch mode: thousands of orders are scored together with a far lower cost per order, and nobody is waiting. A live chat message, a support agent's screen, or the `/predict-risk` API call needs a single answer immediately, so it uses real-time `predict_one`, accepting the higher per-order overhead of rebuilding features for each call.""")
assert diff < 1e-9