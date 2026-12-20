import joblib
from functools import lru_cache
import numpy as np, pandas as pd
from src.data import iqr_fences
from src.features import build_features, add_segment_onehot, model_feature_names
from src.segments import SEG_COLS

RISK_THRESHOLD = 0.2
MODEL_FILES = {"v1": "models/model_v1.pkl", "v2": "models/model_v2.pkl"}


@lru_cache(maxsize=4)
def _load(version):
    return joblib.load(MODEL_FILES[version])


def load_model(version="v2"):
    """Load a serialized model: 'v1' (best untuned baseline) or 'v2' (champion)."""
    return _load(version)


@lru_cache(maxsize=1)
def _segmenter():
    return joblib.load("models/segmenter.pkl")


@lru_cache(maxsize=1)
def _segment_map():
    s = pd.read_csv("data/processed/customer_segments.csv")
    return dict(zip(s["customer_id"], s["segment"]))


@lru_cache(maxsize=1)
def _fences():
    c = pd.read_csv("data/processed/orders_clean.csv", usecols=["order_value_inr"])
    return iqr_fences(c["order_value_inr"])


def _prepare(df):
    df = df.copy()
    lo, hi = _fences()
    df["is_high_value_order"] = (df["order_value_inr"] < lo) | (df["order_value_inr"] > hi)
    f = build_features(df)
    seg = f["customer_id"].map(_segment_map())
    miss = seg.isna()
    if miss.any():   # unknown customer: assign segment from the saved scaler + K-Means
        b = _segmenter()
        seg.loc[miss] = b["kmeans"].predict(b["scaler"].transform(f.loc[miss, SEG_COLS]))
    f["segment"] = seg.astype(int)
    k = _segmenter()["kmeans"].n_clusters
    f = add_segment_onehot(f, k)
    return f[model_feature_names(k)].astype(float)


def predict_one(order_dict, version="v2"):
    """Risk probability for one cleaned order (all columns except refund_requested)."""
    X = _prepare(pd.DataFrame([order_dict]))
    return float(load_model(version).predict_proba(X)[0, 1])


def predict_batch(input_csv, output_csv, version="v2"):
    """Score a whole CSV of cleaned orders; writes probabilities + flags, returns the DataFrame."""
    df = pd.read_csv(input_csv)
    p = load_model(version).predict_proba(_prepare(df))[:, 1]
    out = pd.DataFrame({"order_id": df["order_id"], "risk_probability": p,
                        "risk_flag": (p >= RISK_THRESHOLD).astype(int)})
    out.to_csv(output_csv, index=False)
    return out