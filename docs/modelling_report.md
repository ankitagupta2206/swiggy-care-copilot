# Modelling report

## 1. Customer segments (K-Means)

Customers: 1048 (one row per customer_id). Columns standardised: ['orders_last_90d', 'avg_order_value_inr', 'customer_tenure_days'].

| K | inertia | silhouette |
|---|---|---|
| 2 | 1473.6338 | 0.5337 |
| 3 | 465.9061 | 0.7000 |
| 4 | 362.4480 | 0.5825 |
| 5 | 305.2331 | 0.5777 |
| 6 | 260.3505 | 0.4919 |

**Chosen K = 3.**

| segment | business_name | n_customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | refund_rate_pct |
|---|---|---|---|---|---|---|
| 0 | New Occasional | 366 | 2.2213 | 325.9481 | 60.9863 | 11.4074 |
| 1 | Frequent Regulars | 412 | 14.0049 | 278.5850 | 704.5728 | 9.9040 |
| 2 | Big-Basket Premium | 270 | 5.1222 | 740.0037 | 510.9926 | 12.7778 |

**Segment names:** segment 0 = **New Occasional** (366 customers, about 2.2 orders per 90 days, average tenure about 61 days, refund rate 11.41%); segment 1 = **Frequent Regulars** (412 customers, about 14.0 orders per 90 days, average basket about 279 INR, refund rate 9.90%); segment 2 = **Big-Basket Premium** (270 customers, average basket about 740 INR, about 5.1 orders per 90 days, refund rate 12.78%).

The names come from the profile: segment 1 has by far the most orders and a long tenure, segment 2 has the highest average order value by a wide margin, and segment 0 has the lowest tenure and order count. The three segments sum to 1,048 customers, matching the distinct customer count. Refund rates differ only a little (9.90% to 12.78%), so segment membership is a weak predictor of refunds on its own, which fits the data because the generator's refund probability depends on delay, rating, item count, payment mode and tenure, not on customer type directly.

## 2. Train/test split (80/20, stratified, random_state=42)

| refund_requested | train | test |
|---|---|---|
| 0 | 2858 | 715 |
| 1 | 342 | 85 |

Refund rate: train 10.688%, test 10.625%. `segment` is one-hot encoded (segment_0..segment_2).

## 3. Baseline and the right metric

Always-predict-no-refund accuracy on the test set: **0.8938**.

**Two sentences on why accuracy misleads here (about 89% of orders are non-refunds, so a useless model scores about 0.89 while catching zero refunds).**

**Logistic regression (scaler fitted on train only), threshold 0.5**

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 713 | 2 |
| actual 1 | 67 | 18 |

| precision | recall | f1 | roc_auc |
|---|---|---|---|
| 0.9000 | 0.2118 | 0.3429 | 0.7934 |

## 4. Three models: test metrics (threshold 0.5) and 5-fold stratified CV

| model | precision | recall | f1 | roc_auc |
|---|---|---|---|---|
| LogReg | 0.9000 | 0.2118 | 0.3429 | 0.7934 |
| RandomForest | 0.9412 | 0.1882 | 0.3137 | 0.7416 |
| XGBoost | 0.6923 | 0.2118 | 0.3243 | 0.7398 |

| model | train_auc | cv_auc_mean | cv_auc_std | gap | verdict |
|---|---|---|---|---|---|
| LogReg | 0.7931 | 0.7675 | 0.0291 | 0.0257 | no meaningful overfitting |
| RandomForest | 1.0000 | 0.7393 | 0.0200 | 0.2607 | clear overfitting |
| XGBoost | 0.9524 | 0.7477 | 0.0161 | 0.2047 | clear overfitting |

Gap = train ROC AUC minus mean CV ROC AUC (rule used here: >0.10 clear, >0.03 mild overfitting).

## 5. Tuning

Scoring metric: **average_precision** (PR-AUC). It focuses on how well the rare refund class is ranked and ignores the huge pool of true negatives; accuracy and plain ROC AUC are dominated by the majority class. The grid evaluates 18 combinations; the randomized search evaluates n_iter=15 sampled combinations, each with 5-fold CV.

| model | combos_evaluated | cv_average_precision | precision | recall | f1 | roc_auc | best_params |
|---|---|---|---|---|---|---|---|
| RF (GridSearchCV) | 18 | 0.4015 | 1.0000 | 0.1765 | 0.3000 | 0.7712 | {'max_depth': 10, 'min_samples_leaf': 10, 'n_estimators': 400} |
| XGB (RandomizedSearchCV) | 15 | 0.4118 | 0.9474 | 0.2118 | 0.3462 | 0.7919 | {'subsample': 0.7, 'n_estimators': 100, 'max_depth': 2, 'learning_rate': 0.05, 'colsample_bytree': 0.85} |

**Champion: XGB (RandomizedSearchCV)**, chosen by cross-validated average_precision on the training part, not by test score.

## 6. Decision threshold with cost (FP = INR 15, FN = INR 120)

| threshold | TN | FP | FN | TP | precision | recall | f1 | cost_INR |
|---|---|---|---|---|---|---|---|---|
| 0.2000 | 651 | 64 | 45 | 40 | 0.3846 | 0.4706 | 0.4233 | 6360 |
| 0.3000 | 695 | 20 | 60 | 25 | 0.5556 | 0.2941 | 0.3846 | 7500 |
| 0.4000 | 709 | 6 | 63 | 22 | 0.7857 | 0.2588 | 0.3894 | 7650 |
| 0.5000 | 714 | 1 | 67 | 18 | 0.9474 | 0.2118 | 0.3462 | 8055 |

Cheapest threshold: **0.2**, saved as `RISK_THRESHOLD` in src/predict.py. **Limitation:** this decision was made on the test set (it is the one allowed exception), so its cost estimate is slightly optimistic.

## 7. Regularisation and interpretation

| penalty | solver | C | zero_coefs | removed_features |
|---|---|---|---|---|
| l2 | liblinear | 0.0500 | 0 | - |
| l1 | liblinear | 0.0500 | 34 | order_hour, order_value_inr, delivery_distance_km, promised_eta_min, actual_delivery_min, customer_age, customer_tenure_days, avg_order_value_inr, order_month, order_dayofweek, is_weekend, delay_ratio, value_per_item, membership_level_code, is_high_value_order, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, cuisine_category_South Indian, cuisine_category_Biryani, cuisine_category_Fast Food, cuisine_category_Desserts, cuisine_category_Chinese, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, distance_band_2-4, distance_band_4-6, distance_band_6-9, segment_0, segment_1, segment_2 |

Random forest out-of-bag score (untuned RF): **0.9047**.

| feature | impurity_importance | perm_importance_auc | perm_std | carries_signal |
|---|---|---|---|---|
| delay_ratio | 0.1072 | 0.0291 | 0.0172 | False |
| delay_min | 0.0994 | 0.0266 | 0.0159 | False |
| actual_delivery_min | 0.0889 | 0.0028 | 0.0104 | False |
| value_per_item | 0.0548 | -0.0084 | 0.0078 | False |
| avg_order_value_inr | 0.0535 | -0.0001 | 0.0070 | False |
| delivery_distance_km | 0.0519 | -0.0089 | 0.0059 | False |
| customer_tenure_days | 0.0516 | 0.0046 | 0.0050 | False |
| order_value_inr | 0.0515 | -0.0052 | 0.0056 | False |
| restaurant_rating | 0.0513 | 0.0214 | 0.0104 | True |
| promised_eta_min | 0.0461 | -0.0080 | 0.0080 | False |

**Two sentences on whether the top features make business sense (delay-related features and rating should; features with near-zero permutation importance such as order_hour or customer_age are noise that impurity importance over-ranks), and which listed features carry no signal (carries_signal = False).**

## 8. Fairness check (city_tier, champion at RISK_THRESHOLD)

| group | n | positives | pct_flagged_risky | recall | precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 11.1987 | 0.4478 | 0.4225 |
| Tier-2 | 166 | 18 | 19.8795 | 0.5556 | 0.3030 |

Absolute gaps: pct_flagged_risky = 8.681, recall = 0.108, precision = 0.120

**Say whether each gap is acceptable (Tier-2 genuinely has more delays in the generator, so a higher flag rate may be legitimate; sample is tiny, about 18 positives), and one mitigation, e.g. group-specific thresholds or reweighting.**

## 9. Versioning

model_v1 = LogReg (best untuned by CV ROC AUC); model_v2 = XGB (RandomizedSearchCV). See models/model_registry.md.



## 10. Written analysis

### 10.1 Choice of K (relates to section 1)

I chose K = 3. Inertia drops sharply from 1473.6 at K = 2 to 465.9 at K = 3, but only by about 100 or less for each further step (362.4, 305.2, 260.4), so the elbow of the curve is at K = 3. The silhouette score is also highest at K = 3 (0.7000), against 0.5337 at K = 2 and 0.5825 at K = 4, so the clusters are compact and well separated. Both measures agree, and K = 3 matches the three customer types in the data: frequent regulars, premium big-basket customers and new occasional customers.

### 10.2 Why accuracy is a poor measure here (relates to section 3)

About 89.4 percent of test orders are not refunds, so a model that always predicts "no refund" scores an accuracy of 0.8938 while catching none of the 85 refund orders. Accuracy therefore rewards ignoring the minority class, which is the class the care team needs to find, so I use precision, recall, F1 and ROC AUC (and PR-AUC for tuning) instead.

### 10.3 Do the top features make business sense? (relates to section 7)

Yes. The top impurity-ranked features are delay_ratio, delay_min and actual_delivery_min, and restaurant_rating is also in the top ten. These match intuition, because orders that arrive later than promised or from poorly rated restaurants are more likely to end in a refund request. The L1 model agrees: with C = 0.05 it kept only 7 of 41 features (items_count, restaurant_rating, orders_last_90d, delay_min, payment_mode_UPI, distance_band_0-2 and distance_band_9plus) and set 34 coefficients to exactly zero.

In the permutation table (scored by test ROC AUC), only restaurant_rating clears my "importance > 2 x std" rule (0.0214 vs std 0.0104). delay_ratio (0.0291) and delay_min (0.0266) have the largest drops but fall just inside two standard deviations, so I treat them as probably real. Their effect is shared because delay_min, delay_ratio and actual_delivery_min carry almost the same information, so shuffling one is partly covered by the others. The features with no real signal are value_per_item, avg_order_value_inr, delivery_distance_km, order_value_inr and promised_eta_min, which have zero or negative permutation importance. actual_delivery_min (0.0028) and customer_tenure_days (0.0046) are also within noise. Impurity importance ranks these columns highly only because continuous columns offer many split points that a random forest can use to fit noise. The out-of-bag score of 0.9047 is close to the share of non-refund orders, which shows again that it is not informative on its own.

### 10.4 Fairness judgement (relates to section 8)

At RISK_THRESHOLD, Tier-2 orders are flagged as risky 19.88 percent of the time versus 11.20 percent for Metro, a demographic-parity gap of 8.68 percentage points. Recall is 0.5556 for Tier-2 versus 0.4478 for Metro (gap 0.1078), and precision is 0.3030 versus 0.4225 (gap 0.1195).

- **Flag-rate gap (8.68 points):** I consider this acceptable, because Tier-2 orders really are delayed more often in this data (the generator adds extra delay for Tier-2), so some of the higher flag rate reflects real risk.
- **Recall and precision gaps:** I consider these borderline. The model finds more of the Tier-2 refunds, but it is also wrong more often there, with about 70 percent of Tier-2 flags being false alarms against about 58 percent for Metro. Tier-2 customers therefore get more unnecessary checks.
- **Sample size:** Tier-2 has only 166 test orders and 18 positives, so one or two orders change recall by several points. I treat all three gaps as indicative only.

**Mitigation I would try if a gap were not acceptable:** set a separate decision threshold per city tier so that precision or recall is balanced across the groups, or reweight the Tier-2 training rows, and then re-measure on a larger sample (for example with cross-validated predictions) so the comparison has more than 18 positives.

### 10.5 Limitation of the threshold table (relates to section 6)

The decision threshold of 0.2 was chosen by looking at the test-set cost table, which is the one allowed exception to the rule against tuning on the test set, so its cost estimate is slightly optimistic and should be re-checked on fresh data.