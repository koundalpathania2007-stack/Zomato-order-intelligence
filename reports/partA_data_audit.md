# Part A: Data Foundation and Statistical Audit

> **Leakage-Prevention Policy:** The 80/20 stratified train/test split (`seed=42`, stratified on `cancelled`) occurred before any outlier fences, imputation medians/modes, EDA stats, or hypothesis tests. Every statistic below was computed strictly on `data/train.csv` / `data/train_imputed.csv`.

## 1. Cleaning Step Audit Log (Tasks 2, 3 & 4)

All post-cleaning assertions passed. **Cleaned row count: 11960**.

| Step | Row Count | Missing Cells (4 Tracked Cols) | Notes |
| --- | --- | --- | --- |
| Raw data (orders.csv) | 12400 | 1245 | Loaded with keep_default_na=False, na_values=[''] |
| Cleaning Step 1: Remove exact duplicates | 12000 | 1200 | Removed 400 exact duplicate rows |
| Cleaning Step 2: Standardise strings & weather 'NA' | 12000 | 1440 | Standardised city names; converted literal 'NA' in weather to NaN |
| Cleaning Step 3: Correct types (order_value_inr & order_ts) | 12000 | 1440 | Parsed INR strings to float and order_ts with two explicit format strings |
| Cleaning Step 4: Remove impossible values | 11960 | 1437 | Removed 40 rows (items==0 or distance_km<0); NaNs & extreme baskets intact |
| Task 4a: Stratified Split (80/20, seed=42) & IQR Outlier Flagging | 9568 train / 2392 test | 1148 train / 289 test | Train-only fences [-589.00, 2059.00]; flagged 124 train, 30 test (rows kept) |
| Task 4b: Train-Only Imputation (Medians & Weather Mode) | 9568 train / 2392 test | 0 train / 0 test | Medians: dist=3.56, prep=18.20, load=2.00; weather='clear' |

## 2. Merged Training Summary & NumPy Verification (Tasks 5 & 6)

Left joins with `restaurants.csv` (`indicator='merge_restaurant'`) and `customers.csv` (`indicator='merge_customer'`, `customers.city` dropped) produced **0 unmatched rows**.

### 2.1 Mean Delivery Time, Order Count & Cancellation Rate by City and Weather

| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### 2.2 Per-City Percentage of Orders with `delivery_time_min > 60` (Pandas vs NumPy)

| City | Pandas (% > 60) | NumPy (% > 60) | Abs Diff |
| --- | --- | --- | --- |
| Bengaluru | 30.2854% | 30.2854% | 0.00e+00 |
| Delhi | 30.7197% | 30.7197% | 0.00e+00 |
| Hyderabad | 29.1979% | 29.1979% | 0.00e+00 |
| Mumbai | 30.1085% | 30.1085% | 0.00e+00 |
| Pune | 30.0204% | 30.0204% | 0.00e+00 |

### 2.3 NumPy 5 x 3 Mean Delivery Time Matrix (City x Weather)

| City | clear | heavy_rain | rain |
| --- | --- | --- | --- |
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

* **Max absolute difference (Pandas vs NumPy):** `1.42e-14` (Assertion `< 1e-6`: **PASSED**).

## 3. Exploratory Analysis on Training Set (Task 7)

### 3.1 Skewness Before and After `log1p` Transform

| Feature | Raw Skewness | Post-log1p Skewness |
| --- | --- | --- |
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

### 3.2 Top 3 Features Most Correlated with `delivery_time_min`

| Rank | Feature | Pearson r |
| --- | --- | --- |
| 1 | distance_km | 0.7820 |
| 2 | prep_time_min | 0.3703 |
| 3 | rider_load | 0.1915 |

### 3.3 Data Quality Dimensions

| Dimension | Concrete Defect Found | Affected Rows / Cells | Cleaning Step |
| --- | --- | --- | --- |
| Accuracy | Zero items (25) and negative distance_km (15) | 40 rows | Cleaning Step 4 |
| Completeness | Missing numeric cells (1200) and literal 'NA' in weather (240) | 1440 cells | Cleaning Step 2 & Task 4b |
| Consistency | Exact duplicates (400), DD/MM/YYYY dates (2400), dirty cities (1438), INR text (1200) | 400 dup + 2400 dates + 1438 cities + 1200 values | Cleaning Steps 1, 2 & 3 |
| Timeliness | All order_ts values fall within 2026-01-01 00:00 to 2026-04-30 23:59 | None found, 0 rows | Verified in Step 3 & Task 3 |

## 4. Hypothesis Tests on Imputed Training Set (Task 8, alpha = 0.05)

### Test (i): Delivery Time — Clear vs Rain
* **Normality (Shapiro-Wilk, n=500 each):** Clear W=0.9658 (p=2.175e-09); Rain W=0.9823 (p=9.232e-06). Shapiro-Wilk rejects normality at alpha=0.05 (clear W=0.9658, p=2.175e-09; rain W=0.9823, p=9.232e-06), so non-parametric Mann-Whitney U is used.
* **H0:** Delivery time distribution is equal in clear and rain weather.
* **H1:** Delivery time distribution differs between clear and rain weather.
* **Test:** Mann-Whitney U test | **Stat:** `5216525.0000` | **p-value:** `3.2699e-65` | **alpha:** `0.05`
* **Decision:** Reject H0: Rain significantly increases delivery time vs clear weather, so ETA estimates must incorporate weather buffers.

### Test (ii): Delivery Time Across Five Cities
* **H0:** Delivery time distribution is equal across all five cities.
* **H1:** At least one city differs in delivery time distribution.
* **Test:** Kruskal-Wallis H test | **Stat:** `2.9936` | **p-value:** `5.5890e-01` | **alpha:** `0.05`
* **Decision:** Fail to reject H0: Delivery times do not differ significantly across the five cities, so baseline SLAs can remain uniform.

### Test (iii): Independence of `payment_mode` and `cancelled`
* **H0:** `payment_mode` and `cancelled` are independent.
* **H1:** `payment_mode` and `cancelled` are associated.
* **Test:** Chi-Square (df=3) | **Stat:** `182.2249` | **p-value:** `2.9172e-39` | **alpha:** `0.05`
* **Decision:** Reject H0: Payment mode and cancellation are statistically dependent, making payment mode a useful predictive signal.
* **Causation Caveat:** Statistical dependence in observational data does not prove payment mode causes cancellation, because unobserved confounders (such as lower customer commitment on COD orders) may drive both.

**Observed Frequencies:**
| Payment Mode | Not Cancelled (0) | Cancelled (1) | Total |
| --- | --- | --- | --- |
| card | 1841 | 96 | 1937 |
| cod | 1574 | 247 | 1821 |
| upi | 4653 | 245 | 4898 |
| wallet | 874 | 38 | 912 |

**Expected Frequencies:**
| Payment Mode | Not Cancelled (0) | Cancelled (1) | Total |
| --- | --- | --- | --- |
| card | 1810.27 | 126.73 | 1937.00 |
| cod | 1701.86 | 119.14 | 1821.00 |
| upi | 4577.54 | 320.46 | 4898.00 |
| wallet | 852.33 | 59.67 | 912.00 |

### Test (iv): 95% Confidence Interval & Error Types
* **Stats:** n = 9568, x-bar = 53.9166 min, s = 14.5575 min
* **95% CI:** **`[53.6249, 54.2083]` minutes**
* **Interpretation:** Under repeated random sampling of 9568 orders from the same process, 95% of intervals built this way would contain the true population mean delivery time.
* **Type I & Type II Errors (Test i):** A Type I error concludes rain slows delivery when it does not (causing unnecessarily inflated ETAs), whereas a Type II error misses a real rain delay (causing late deliveries and unhappy customers).
