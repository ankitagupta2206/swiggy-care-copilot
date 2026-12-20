import re, json, datetime
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.features import add_segment_onehot, model_feature_names
from src.utils import Report, md_table

RS = 42
SCORING = "average_precision"
r = Report("docs/modelling_report.md", mode="a")

df = pd.read_csv("data/processed/orders_model.csv")
K = joblib.load("models/segmenter.pkl")["kmeans"].n_clusters
df = add_segment_onehot(df, K)
FEATS = model_feature_names(K)
X, y = df[FEATS].astype(float), df["refund_requested"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
tier_te = df.loc[Xte.index, "city_tier"]
json.dump(FEATS, open("models/feature_columns.json", "w"))
skf = StratifiedKFold(5, shuffle=True, random_state=RS)

# ---- 2. split
r.h("2. Train/test split (80/20, stratified, random_state=42)")
r.add(md_table(pd.DataFrame({"train": ytr.value_counts().sort_index(), "test": yte.value_counts().sort_index()}),
               index_name="refund_requested") +
      f"\n\nRefund rate: train {100*ytr.mean():.3f}%, test {100*yte.mean():.3f}%. `segment` is one-hot encoded (segment_0..segment_{K-1}).")


def met(yt, p, thr=0.5):
    pr = (p >= thr).astype(int)
    return {"precision": precision_score(yt, pr, zero_division=0), "recall": recall_score(yt, pr),
            "f1": f1_score(yt, pr), "roc_auc": roc_auc_score(yt, p)}


def cm_md(yt, p, thr=0.5):
    c = confusion_matrix(yt, (p >= thr).astype(int))
    return md_table(pd.DataFrame(c, index=["actual 0", "actual 1"], columns=["pred 0", "pred 1"]), index_name="")


# ---- 3 & 4. baselines, ensembles, CV
untuned = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=RS)),
    "RandomForest": RandomForestClassifier(n_estimators=300, oob_score=True, random_state=RS, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, eval_metric="logloss",
                             random_state=RS, n_jobs=1),
}
r.h("3. Baseline and the right metric")
base_acc = 1 - yte.mean()
r.add(f"Always-predict-no-refund accuracy on the test set: **{base_acc:.4f}**.")
r.add("**WRITE BY HAND: two sentences on why accuracy misleads here (about 89% of orders are non-refunds, so a useless model scores about 0.89 while catching zero refunds).**")
res, rows, cv_rows = {}, [], []
for name, m in untuned.items():
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    cv = cross_val_score(m, Xtr, ytr, cv=skf, scoring="roc_auc")
    tr_auc = roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1])
    res[name] = {"model": m, "p": p, "cv_mean": cv.mean()}
    rows.append({"model": name, **met(yte, p)})
    gap = tr_auc - cv.mean()
    verdict = "clear overfitting" if gap > 0.10 else ("mild overfitting" if gap > 0.03 else "no meaningful overfitting")
    cv_rows.append({"model": name, "train_auc": tr_auc, "cv_auc_mean": cv.mean(), "cv_auc_std": cv.std(),
                    "gap": gap, "verdict": verdict})
    if name == "LogReg":
        r.add("**Logistic regression (scaler fitted on train only), threshold 0.5**\n\n" + cm_md(yte, p) +
              "\n\n" + md_table(pd.DataFrame([met(yte, p)]), index=False))
r.h("4. Three models: test metrics (threshold 0.5) and 5-fold stratified CV")
r.add(md_table(pd.DataFrame(rows), index=False))
r.add(md_table(pd.DataFrame(cv_rows), index=False))
r.add("Gap = train ROC AUC minus mean CV ROC AUC (rule used here: >0.10 clear, >0.03 mild overfitting).")

# ---- 5. tuning
rf_grid = GridSearchCV(RandomForestClassifier(oob_score=True, random_state=RS, n_jobs=-1),
                       {"n_estimators": [200, 400], "max_depth": [3, 6, 10], "min_samples_leaf": [1, 5, 10]},
                       scoring=SCORING, cv=skf).fit(Xtr, ytr)
xgb_rs = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", random_state=RS, n_jobs=1),
                            {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4, 5],
                             "learning_rate": [0.01, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
                             "colsample_bytree": [0.7, 0.85, 1.0]},
                            n_iter=15, scoring=SCORING, cv=skf, random_state=RS).fit(Xtr, ytr)
tuned = {"RF (GridSearchCV)": rf_grid, "XGB (RandomizedSearchCV)": xgb_rs}
trows = []
for n, s in tuned.items():
    p = s.best_estimator_.predict_proba(Xte)[:, 1]
    trows.append({"model": n, "combos_evaluated": len(s.cv_results_["params"]), f"cv_{SCORING}": s.best_score_,
                  **met(yte, p), "best_params": str(s.best_params_)})
champ_name = max(tuned, key=lambda n: tuned[n].best_score_)
champ = tuned[champ_name].best_estimator_
r.h("5. Tuning")
r.add(f"Scoring metric: **{SCORING}** (PR-AUC). It focuses on how well the rare refund class is ranked and ignores the huge pool of true negatives; accuracy and plain ROC AUC are dominated by the majority class. The grid evaluates {len(rf_grid.cv_results_['params'])} combinations; the randomized search evaluates n_iter=15 sampled combinations, each with 5-fold CV.")
r.add(md_table(pd.DataFrame(trows), index=False))
r.add(f"**Champion: {champ_name}**, chosen by cross-validated {SCORING} on the training part, not by test score.")

# ---- 6. threshold
pc = champ.predict_proba(Xte)[:, 1]
trow = []
for t in [0.2, 0.3, 0.4, 0.5]:
    tn, fp, fn, tp = confusion_matrix(yte, (pc >= t).astype(int)).ravel()
    trow.append({"threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp, **{k: v for k, v in met(yte, pc, t).items() if k != "roc_auc"},
                 "cost_INR": 15 * fp + 120 * fn})
tt = pd.DataFrame(trow)
best_t = float(tt.loc[tt.cost_INR.idxmin(), "threshold"])
src = open("src/predict.py").read()
open("src/predict.py", "w").write(re.sub(r"^RISK_THRESHOLD = .*$", f"RISK_THRESHOLD = {best_t}", src, flags=re.M))
r.h("6. Decision threshold with cost (FP = INR 15, FN = INR 120)")
r.add(md_table(tt, index=False))
r.add(f"Cheapest threshold: **{best_t}**, saved as `RISK_THRESHOLD` in src/predict.py. **Limitation:** this decision was made on the test set (it is the one allowed exception), so its cost estimate is slightly optimistic.")

# ---- 7. regularisation + importance
sc = StandardScaler().fit(Xtr)
Xs = sc.transform(Xtr)
rr = []
for pen in ["l2", "l1"]:
    m = LogisticRegression(penalty=pen, C=0.05, solver="liblinear", random_state=RS).fit(Xs, ytr)
    z = np.isclose(m.coef_[0], 0.0)
    rr.append({"penalty": pen, "solver": "liblinear", "C": 0.05, "zero_coefs": int(z.sum()),
               "removed_features": ", ".join(np.array(FEATS)[z]) if pen == "l1" else "-"})
r.h("7. Regularisation and interpretation")
r.add(md_table(pd.DataFrame(rr), index=False))
rf = res["RandomForest"]["model"]
imp = pd.Series(rf.feature_importances_, index=FEATS).sort_values(ascending=False).head(10)
pi = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=RS, n_jobs=1)
pim = pd.Series(pi.importances_mean, index=FEATS)
pis = pd.Series(pi.importances_std, index=FEATS)
tab = pd.DataFrame({"impurity_importance": imp, "perm_importance_auc": pim[imp.index],
                    "perm_std": pis[imp.index]})
tab["carries_signal"] = tab.perm_importance_auc > 2 * tab.perm_std
r.add(f"Random forest out-of-bag score (untuned RF): **{rf.oob_score_:.4f}**.")
r.add(md_table(tab, index_name="feature"))
r.add("**WRITE BY HAND: two sentences on whether the top features make business sense (delay-related features and rating should; features with near-zero permutation importance such as order_hour or customer_age are noise that impurity importance over-ranks), and which listed features carry no signal (carries_signal = False).**")

# ---- 8. fairness
flag = (pc >= best_t).astype(int)
frows = []
for g in ["Metro", "Tier-2"]:
    mk = (tier_te == g).to_numpy()
    frows.append({"group": g, "n": int(mk.sum()), "positives": int(yte.to_numpy()[mk].sum()),
                  "pct_flagged_risky": 100 * flag[mk].mean(),
                  "recall": recall_score(yte[mk], flag[mk]), "precision": precision_score(yte[mk], flag[mk], zero_division=0)})
fr = pd.DataFrame(frows)
r.h("8. Fairness check (city_tier, champion at RISK_THRESHOLD)")
r.add(md_table(fr, index=False))
gaps = {c: abs(fr[c].iloc[0] - fr[c].iloc[1]) for c in ["pct_flagged_risky", "recall", "precision"]}
r.add("Absolute gaps: " + ", ".join(f"{k} = {v:.3f}" for k, v in gaps.items()))
r.add("**WRITE BY HAND: say whether each gap is acceptable (Tier-2 genuinely has more delays in the generator, so a higher flag rate may be legitimate; sample is tiny, about 18 positives), and one mitigation, e.g. group-specific thresholds or reweighting.**")

# ---- 9. versioning
base_name = max(res, key=lambda n: res[n]["cv_mean"])
joblib.dump(res[base_name]["model"], "models/model_v1.pkl")
joblib.dump(champ, "models/model_v2.pkl")
mv1, mv2 = met(yte, res[base_name]["p"]), met(yte, pc)
today = datetime.date.today().isoformat()
open("models/model_registry.md", "w").write(f"""# Model registry

| file | training data | model type | key hyperparameters | test ROC AUC | test F1 (thr 0.5) | date |
|---|---|---|---|---|---|---|
| model_v1.pkl | data/processed/orders_model.csv (80% train) | {base_name} (untuned baseline, best CV ROC AUC) | defaults as in train.py | {mv1['roc_auc']:.4f} | {mv1['f1']:.4f} | {today} |
| model_v2.pkl | data/processed/orders_model.csv (80% train) | {champ_name} (champion by CV {SCORING}) | {tuned[champ_name].best_params_} | {mv2['roc_auc']:.4f} | {mv2['f1']:.4f} | {today} |
""")
r.h("9. Versioning")
r.add(f"model_v1 = {base_name} (best untuned by CV ROC AUC); model_v2 = {champ_name}. See models/model_registry.md.")
print("done; RISK_THRESHOLD =", best_t)