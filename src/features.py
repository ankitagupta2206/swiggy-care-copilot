import pandas as pd

DIST_BINS = [0, 2, 4, 6, 9, 15]
DIST_LABELS = ["0-2", "2-4", "4-6", "6-9", "9plus"]
MEMBER_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
NOMINAL = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
    "distance_band": DIST_LABELS,
}
ONEHOT_NAMES = [f"{col}_{c}" for col, cats in NOMINAL.items() for c in cats]
NUMERIC_FEATURES = [
    "order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
    "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
    "orders_last_90d", "avg_order_value_inr", "order_month", "order_dayofweek", "is_weekend",
    "delay_min", "delay_ratio", "value_per_item", "membership_level_code", "is_high_value_order",
]


def build_features(df):
    out = df.copy()
    d = pd.to_datetime(out["order_date"])
    out["order_month"] = d.dt.month
    out["order_dayofweek"] = d.dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]
    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DIST_BINS,
                                  labels=DIST_LABELS, include_lowest=True).astype(str)
    out["membership_level_code"] = out["membership_level"].map(MEMBER_MAP)
    for col, cats in NOMINAL.items():
        for c in cats:
            out[f"{col}_{c}"] = (out[col] == c).astype(int)
    return out


def add_segment_onehot(df, k):
    for i in range(k):
        df[f"segment_{i}"] = (df["segment"] == i).astype(int)
    return df


def model_feature_names(k):
    return NUMERIC_FEATURES + ONEHOT_NAMES + [f"segment_{i}" for i in range(k)]