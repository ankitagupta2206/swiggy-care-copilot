import os, joblib
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from src.utils import Report, md_table

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
CHOSEN_K = 3   # change after reading the inertia/silhouette table, then re-run


def name_segments(profile):
    names = {i: f"Segment {i}" for i in profile.index}
    a = profile["orders_last_90d"].idxmax()
    b = profile["avg_order_value_inr"].idxmax()
    c = profile["customer_tenure_days"].idxmin()
    if len({a, b, c}) == 3:
        names[a], names[b], names[c] = "Frequent Regulars", "Big-Basket Premium", "New Occasional"
    return names


def main(k=CHOSEN_K):
    feats = pd.read_csv("data/processed/orders_features.csv")
    cust = feats.groupby("customer_id")[SEG_COLS].first().reset_index()
    scaler = StandardScaler().fit(cust[SEG_COLS])
    X = scaler.transform(cust[SEG_COLS])
    rows = []
    for kk in range(2, 7):
        km = KMeans(n_clusters=kk, random_state=42, n_init=10).fit(X)
        rows.append({"K": kk, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    cust["segment"] = km.labels_
    cust[["customer_id", "segment"]].to_csv("data/processed/customer_segments.csv", index=False)
    model = feats.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    prof = cust.groupby("segment").agg(n_customers=("customer_id", "count"),
                                       orders_last_90d=("orders_last_90d", "mean"),
                                       avg_order_value_inr=("avg_order_value_inr", "mean"),
                                       customer_tenure_days=("customer_tenure_days", "mean"))
    prof["refund_rate_pct"] = model.groupby("segment")["refund_requested"].mean() * 100
    names = name_segments(prof)
    prof.insert(0, "business_name", prof.index.map(names))
    model["segment_name"] = model["segment"].map(names)
    model.to_csv("data/processed/orders_model.csv", index=False)
    os.makedirs("models", exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": km, "names": names}, "models/segmenter.pkl")

    r = Report("docs/modelling_report.md", title="Modelling report")
    r.h("1. Customer segments (K-Means)")
    r.add(f"Customers: {len(cust)} (one row per customer_id). Columns standardised: {SEG_COLS}.")
    r.add(md_table(pd.DataFrame(rows), index=False))
    r.add(f"**Chosen K = {k}.**")
    r.add(md_table(prof, index_name="segment"))
    print(pd.DataFrame(rows)); print(prof)


if __name__ == "__main__":
    main()