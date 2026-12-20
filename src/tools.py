import re
from functools import lru_cache
import pandas as pd
from src.predict import load_model, predict_one, RISK_THRESHOLD
from src.rag import retrieve

ORDER_RE = re.compile(r"^ORD\d{6}$")
ORDERS_PATH = "data/processed/orders_clean.csv"


@lru_cache(maxsize=1)
def _orders():
    return pd.read_csv(ORDERS_PATH)


def _row(order_id):
    if not isinstance(order_id, str) or not ORDER_RE.match(order_id):
        return None, {"error": f"Malformed order ID '{order_id}': expected ORD followed by exactly six digits."}
    df = _orders()
    m = df[df["order_id"] == order_id]
    if m.empty:
        return None, {"error": f"Order {order_id} not found."}
    return m.iloc[0], None


def get_order_details(order_id):
    """Look up an order in orders_clean.csv; returns its key fields or {'error': ...}."""
    row, err = _row(order_id)
    if err:
        return err
    return {"order_id": order_id, "city": str(row.city), "payment_mode": str(row.payment_mode),
            "promised_eta_min": int(row.promised_eta_min), "actual_delivery_min": int(row.actual_delivery_min),
            "delay_min": int(row.actual_delivery_min - row.promised_eta_min),
            "order_value_inr": int(row.order_value_inr), "membership_level": str(row.membership_level)}


def check_delay_compensation(order_id):
    """Apply policy P01: delay >= 60 min -> INR 100; >= 30 -> INR 50; otherwise INR 0."""
    d = get_order_details(order_id)
    if "error" in d:
        return d
    delay = d["delay_min"]
    amt = 100 if delay >= 60 else (50 if delay >= 30 else 0)
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": amt, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Refund-risk probability from models/model_v2.pkl and whether it reaches RISK_THRESHOLD."""
    row, err = _row(order_id)
    if err:
        return err
    rec = row.drop(labels=["refund_requested"]).to_dict()
    p = predict_one(rec, version="v2")
    return {"order_id": order_id, "risk_probability": round(p, 4), "threshold": RISK_THRESHOLD,
            "is_high_risk": bool(p >= RISK_THRESHOLD)}


def search_policy(query):
    """Top-3 policy chunks for a query (Part D retrieval)."""
    return {"query": query, "results": [{"chunk_id": c["chunk_id"], "text": c["text"], "score": round(c["score"], 4)}
                                        for c in retrieve(query, k=3)]}