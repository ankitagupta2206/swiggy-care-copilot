# EDA findings

## (a) Five-number summaries

| column | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|
| order_value_inr | 95.0000 | 245.0000 | 311.0000 | 429.0000 | 8874.0000 |
| delivery_distance_km | 0.4000 | 2.4000 | 3.7000 | 5.4000 | 14.0000 |
| actual_delivery_min | 13.0000 | 39.0000 | 49.0000 | 59.0000 | 290.0000 |
| restaurant_rating | 2.5000 | 3.8000 | 4.1000 | 4.4000 | 5.0000 |

| column | skewness |
|---|---|
| order_value_inr | 12.5939 |
| delivery_distance_km | 1.0649 |
| actual_delivery_min | 2.5992 |
| restaurant_rating | -0.1438 |

Most skewed: **order_value_inr** (skewness 12.594) because a few injected orders of 4,500-9,000 INR sit far above the typical 200-900 INR range.

## (b) Outliers by the 1.5 x IQR rule

| column | lower_fence | upper_fence | n_outliers |
|---|---|---|---|
| order_value_inr | -31.0000 | 705.0000 | 410 |
| delivery_distance_km | -2.1000 | 9.9000 | 105 |
| actual_delivery_min | 9.0000 | 89.0000 | 105 |
| restaurant_rating | 2.9000 | 5.3000 | 23 |

## (c) Correlation with refund_requested (sorted by absolute value)

| column | corr_with_refund |
|---|---|
| actual_delivery_min | 0.3323 |
| restaurant_rating | -0.1200 |
| order_hour | 0.0784 |
| items_count | 0.0503 |
| avg_order_value_inr | 0.0366 |
| orders_last_90d | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km | 0.0161 |
| promised_eta_min | 0.0143 |
| customer_age | -0.0072 |
| order_value_inr | 0.0032 |

## (d) Refund rate (%) by group

**city_tier**

| city_tier | count | refund_rate_pct |
|---|---|---|
| Metro | 3183 | 10.0534 |
| Tier-2 | 817 | 13.0967 |

**payment_mode**

| payment_mode | count | refund_rate_pct |
|---|---|---|
| Card | 743 | 10.7672 |
| Cash on Delivery | 694 | 12.1037 |
| UPI | 2157 | 10.0603 |
| Wallet | 406 | 11.3300 |

**weather**

| weather | count | refund_rate_pct |
|---|---|---|
| Clear | 3230 | 9.7214 |
| Rain | 770 | 14.6753 |


## Summary of the correlation finding

The columns most strongly correlated with `refund_requested` are `actual_delivery_min` (r = +0.332), `restaurant_rating` (r = -0.120) and `order_hour` (r = +0.078). Even the strongest correlation is only about 0.33 in absolute value, so no single column predicts refunds on its own. Refund requests are a noisy, probabilistic outcome, which is why a combined model is needed in Part B.


print('The columns most strongly correlated with `refund_requested` are `actual_delivery_min` (r = +0.332), `restaurant_rating` (r = -0.120) and `order_hour` (r = +0.078). Even the strongest correlation is only about 0.33 in absolute value, so no single column predicts refunds on its own. ')