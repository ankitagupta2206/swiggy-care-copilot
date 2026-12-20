import os, platform
import numpy as np, pandas as pd
from src.data import read_orders, audit_orders, clean_orders, iqr_fences
from src.features import build_features, DIST_BINS, DIST_LABELS, MEMBER_MAP
from src.utils import Report, md_table

os.makedirs("data/processed", exist_ok=True)
raw = read_orders("data/raw/orders.csv")
a = audit_orders(raw)
clean = clean_orders(raw)
clean.to_csv("data/processed/orders_clean.csv", index=False)
feats = build_features(clean)
feats.to_csv("data/processed/orders_features.csv", index=False)

# sanity checks required by the acceptance criteria
req = ["order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio", "value_per_item",
       "distance_band", "membership_level_code", "customer_id", "order_id", "refund_requested"]
assert all(c in feats.columns for c in req) and feats["distance_band"].notna().all()
assert feats.loc[feats.membership_level == "Gold", "membership_level_code"].eq(2).all()

# ---------------- data_audit.md
med_r, med_a = raw.restaurant_rating.median(), raw.customer_age.median()
lo, hi = iqr_fences(clean.order_value_inr)
r = Report("docs/data_audit.md", title="Data audit")
r.add(f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}")
r.h("1. Raw orders.csv")
r.add(f"- Shape: {a['shape']}\n- Fully duplicated rows: {a['duplicates']}\n- Unique orders after de-duplication: {len(clean)}\n- Distinct customers: {clean.customer_id.nunique()}")
dt = pd.DataFrame({"dtype": a["dtypes"], "missing": a["missing"]})
r.add(md_table(dt, index_name="column"))
r.h("describe() of numeric columns (raw)", 3)
r.add(md_table(a["describe"].T, index_name="column"))
r.h("2. Cleaning choices")
r.add(f"""- **Duplicates:** {a['duplicates']} exact duplicate rows were removed, keeping the first occurrence, leaving {len(clean)} rows.
- **order_date:** converted with the explicit format `%d-%m-%Y`; an implicit parse would read 03-04-2026 as March 4th in some libraries.
- **restaurant_rating:** missing values filled with the **median** ({med_r}). The rating is bounded (2.5-5.0), slightly skewed, and the median is not pulled by extremes.
- **customer_age:** missing values filled with the **median** ({med_a}). Age is a bounded integer-like column; the median is a typical real age and is robust to outliers.
- **is_high_value_order:** IQR fences for order_value_inr are [{lo:.1f}, {hi:.1f}]; {int(clean.is_high_value_order.sum())} orders ({100*clean.is_high_value_order.mean():.1f}%) are flagged, not deleted. Deleting would be wrong: most flagged rows are genuine large orders from high-spending customers (average basket about 750 INR with a log-normal spread), only 8 are injected extremes, deleting about 10% of rows would discard real refund signal, and the pipeline requires exactly 4,000 rows. The flag lets models and humans treat them separately.""")
r.h("3. Feature engineering choices")
r.add(f"""- **distance_band** uses manual bin edges {DIST_BINS} with labels {DIST_LABELS} (right-closed, lowest included); delivery_distance_km ranges {clean.delivery_distance_km.min()}-{clean.delivery_distance_km.max()} km, so every row lands in a band.
- **membership_level_code** uses the explicit mapping {MEMBER_MAP}. An alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, which wrongly places Silver above Gold. The numeric distances would then misrepresent the real Basic < Silver < Gold ranking that linear models rely on.
- **No scaling in build_features:** scaling needs a mean and standard deviation. Computing them on all rows would leak test-set information into training. Scaling is therefore done inside the modelling pipeline (Part B), fitted on the training part only.
- **Known simplification:** the cleaning statistics (medians, IQR fences) and the customer segmentation (Part B) are computed on all rows by design.""")

# ---------------- eda_findings.md
cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
five = clean[cols].describe().loc[["min", "25%", "50%", "75%", "max"]].T
five.columns = ["min", "Q1", "median", "Q3", "max"]
skew = clean[cols].skew()
reasons = {
    "order_value_inr": "a few injected orders of 4,500-9,000 INR sit far above the typical 200-900 INR range",
    "delivery_distance_km": "distance follows a right-tailed gamma distribution with a few long trips",
    "actual_delivery_min": "about 7% of orders get an extra exponential delay, creating a long right tail",
    "restaurant_rating": "ratings are capped at 5.0, which bunches values against the upper limit",
}
top = skew.abs().idxmax()
out_rows = []
for c in cols:
    l, h = iqr_fences(clean[c])
    out_rows.append({"column": c, "lower_fence": l, "upper_fence": h,
                     "n_outliers": int(((clean[c] < l) | (clean[c] > h)).sum())})
num = clean.select_dtypes("number").drop(columns=["refund_requested"])
corr = num.corrwith(clean["refund_requested"])
corr = corr.reindex(corr.abs().sort_values(ascending=False).index).to_frame("corr_with_refund")
e = Report("docs/eda_findings.md", title="EDA findings")
e.h("(a) Five-number summaries")
e.add(md_table(five, index_name="column"))
e.add(md_table(skew.to_frame("skewness"), index_name="column"))
e.add(f"Most skewed: **{top}** (skewness {skew[top]:.3f}) because {reasons[top]}.")
e.h("(b) Outliers by the 1.5 x IQR rule")
e.add(md_table(pd.DataFrame(out_rows), index=False))
e.h("(c) Correlation with refund_requested (sorted by absolute value)")
e.add(md_table(corr, index_name="column"))
e.h("(d) Refund rate (%) by group")
for g in ["city_tier", "payment_mode", "weather"]:
    t = (clean.groupby(g)["refund_requested"].agg(["count", "mean"]) .rename(columns={"mean": "refund_rate_pct"}))
    t["refund_rate_pct"] *= 100
    e.add(f"**{g}**\n\n" + md_table(t, index_name=g))
print("Part A done:", clean.shape, feats.shape)


# ---------------- verify numbers against the brief
assert a["shape"] == (4080, 21), a["shape"]
assert a["duplicates"] == 80, a["duplicates"]
assert a["missing"]["restaurant_rating"] == 169, a["missing"]["restaurant_rating"]
assert a["missing"]["customer_age"] == 195, a["missing"]["customer_age"]
assert len(clean) == 4000 and clean.customer_id.nunique() == 1048
assert clean.isna().sum().sum() == 0 and clean.order_id.is_unique
print("All Part A numbers match the brief.")




# ---------------- correlation sentence appended to eda_findings.md
c = corr["corr_with_refund"]
top3 = c.head(3)
names = [f"`{n}` (r = {v:+.3f})" for n, v in top3.items()]
delay_related = [n for n in top3.index if "delay" in n or "actual_delivery" in n]

sentence = (f"The columns most strongly correlated with `refund_requested` are "
            f"{names[0]}, {names[1]} and {names[2]}. ")
if len(delay_related) >= 2:
    sentence += ("Most of these are delay-related, which makes sense: customers whose food arrives later "
                 "than promised are more likely to ask for a refund. ")
sentence += (f"Even the strongest correlation is only about {abs(top3.iloc[0]):.2f} in absolute value, so no "
             "single column predicts refunds on its own. Refund requests are a noisy, probabilistic outcome, "
             "which is why a combined model is needed in Part B.")

with open("docs/eda_findings.md", "a", encoding="utf-8") as f:
    f.write("\n## Summary of the correlation finding\n\n" + sentence + "\n")
print(sentence)