# Data audit

Python 3.11.9, NumPy 2.4.6, pandas 3.1.2

## 1. Raw orders.csv

- Shape: (4080, 21)
- Fully duplicated rows: 80
- Unique orders after de-duplication: 4000
- Distinct customers: 1048

| column | dtype | missing |
|---|---|---|
| order_id | str | 0 |
| customer_id | str | 0 |
| order_date | str | 0 |
| order_hour | int64 | 0 |
| city | str | 0 |
| city_tier | str | 0 |
| cuisine_category | str | 0 |
| membership_level | str | 0 |
| payment_mode | str | 0 |
| weather | str | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

### describe() of numeric columns (raw)

| column | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| order_hour | 4080.0000 | 17.2833 | 3.7804 | 10.0000 | 14.0000 | 18.0000 | 20.0000 | 23.0000 |
| items_count | 4080.0000 | 3.5892 | 1.5836 | 1.0000 | 2.0000 | 3.0000 | 5.0000 | 9.0000 |
| order_value_inr | 4080.0000 | 397.3439 | 370.3997 | 95.0000 | 244.7500 | 312.0000 | 430.0000 | 8874.0000 |
| delivery_distance_km | 4080.0000 | 4.1320 | 2.3687 | 0.4000 | 2.4000 | 3.7000 | 5.4000 | 14.0000 |
| promised_eta_min | 4080.0000 | 36.5123 | 9.9172 | 15.0000 | 29.0000 | 35.0000 | 42.0000 | 80.0000 |
| actual_delivery_min | 4080.0000 | 50.9583 | 18.8397 | 13.0000 | 39.0000 | 49.0000 | 59.0000 | 290.0000 |
| restaurant_rating | 3911.0000 | 4.0840 | 0.4919 | 2.5000 | 3.7000 | 4.1000 | 4.4000 | 5.0000 |
| customer_age | 3885.0000 | 40.7977 | 13.8887 | 18.0000 | 28.0000 | 41.0000 | 53.0000 | 65.0000 |
| customer_tenure_days | 4080.0000 | 557.5735 | 293.4215 | 3.0000 | 417.7500 | 588.0000 | 755.0000 | 1309.0000 |
| orders_last_90d | 4080.0000 | 10.9130 | 5.7751 | 1.0000 | 5.0000 | 13.0000 | 15.0000 | 22.0000 |
| avg_order_value_inr | 4080.0000 | 370.7203 | 184.1743 | 156.0000 | 262.0000 | 298.5000 | 355.0000 | 963.0000 |
| refund_requested | 4080.0000 | 0.1069 | 0.3090 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |

## 2. Cleaning choices

- **Duplicates:** 80 exact duplicate rows were removed, keeping the first occurrence, leaving 4000 rows.
- **order_date:** converted with the explicit format `%d-%m-%Y`; an implicit parse would read 03-04-2026 as March 4th in some libraries.
- **restaurant_rating:** missing values filled with the **median** (4.1). The rating is bounded (2.5-5.0), slightly skewed, and the median is not pulled by extremes.
- **customer_age:** missing values filled with the **median** (41.0). Age is a bounded integer-like column; the median is a typical real age and is robust to outliers.
- **is_high_value_order:** IQR fences for order_value_inr are [-31.0, 705.0]; 410 orders (10.2%) are flagged, not deleted. Deleting would be wrong: most flagged rows are genuine large orders from high-spending customers (average basket about 750 INR with a log-normal spread), only 8 are injected extremes, deleting about 10% of rows would discard real refund signal, and the pipeline requires exactly 4,000 rows. The flag lets models and humans treat them separately.

## 3. Feature engineering choices

- **distance_band** uses manual bin edges [0, 2, 4, 6, 9, 15] with labels ['0-2', '2-4', '4-6', '6-9', '9plus'] (right-closed, lowest included); delivery_distance_km ranges 0.4-14.0 km, so every row lands in a band.
- **membership_level_code** uses the explicit mapping {'Basic': 0, 'Silver': 1, 'Gold': 2}. An alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, which wrongly places Silver above Gold. The numeric distances would then misrepresent the real Basic < Silver < Gold ranking that linear models rely on.
- **No scaling in build_features:** scaling needs a mean and standard deviation. Computing them on all rows would leak test-set information into training. Scaling is therefore done inside the modelling pipeline (Part B), fitted on the training part only.
- **Known simplification:** the cleaning statistics (medians, IQR fences) and the customer segmentation (Part B) are computed on all rows by design.

