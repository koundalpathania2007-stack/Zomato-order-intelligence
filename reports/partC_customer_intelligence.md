# Part C — Customer Segmentation, Anomaly Detection & Restaurant Recommendation

## 1. Customer Segmentation (K-Means, Seed 42)
Standardised behavioural features from `data/customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) were clustered with `KMeans(n_init=10, random_state=42)` for $K = 2$ to $7$.

| K | Within-Cluster Sum of Squares (WCSS) | Dunn Index |
| --- | --- | --- |
| 2 | 3587.04 | 0.1740 |
| 3 | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

- **Chosen K:** **`3`**. WCSS drops sharply from $K=2$ to $K=3$ and flattens thereafter (clear elbow at $K=3$), while the Dunn index peaks/stays strongest at $K=3$ before degrading as cohesive segments are split into smaller fragments.

## 2. Segment Profiles & PCA Dimensionality Reduction
| Cluster | Business Name | Size | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Concrete Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Budget Regulars | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Offer low-threshold free-delivery bundles and value combos to lift monthly order frequency. |
| 2 | Promo-Driven Frequent Diners | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Transition from flat discounts to loyalty-tier perks to protect margins while retaining high frequency. |
| 0 | High-Value Late-Night Spenders | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Prioritise fast late-night rider availability and curated premium restaurant recommendations. |

### PCA Explained Variance (4 Standardised Features)
| Component | Explained Variance Ratio | Cumulative Variance |
| --- | --- | --- |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

- **Sum of Explained Variance Ratios:** `1.000000` (verified $= 1$ within `1e-6`).
- **Components Needed for 95% Variance:** **3**.

### Cluster Centroids in 2D PCA Space
| Cluster | PC1 | PC2 |
| --- | --- | --- |
| 1 (Budget Regulars) | -1.5106 | +0.0398 |
| 2 (Promo-Driven Frequent Diners) | +1.2697 | -1.2700 |
| 0 (High-Value Late-Night Spenders) | +1.4340 | +2.2305 |

- **PCA Limitation:** PCA only captures linear combinations of features and maximises global variance rather than cluster separation, so non-linear behavioural boundaries can overlap in 2D projections. Furthermore, principal components mix original business metrics into abstract axes, reducing direct interpretability for marketing teams.

## 3. Anomaly Detection on Cleaned Orders (Scored Against `anomaly_truth.csv`)
Evaluated on all `11960` cleaned orders (`train.csv` + `test.csv`, numeric missing values imputed with medians; `120` injected anomalies in `anomaly_truth.csv`).

| Method | Flagged | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-Score (`|z| > 3` on `order_value_inr`) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR Rule (`1.5 * IQR` on `order_value_inr`) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (`contamination=0.01`, 5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Isolation Forest Contamination Sensitivity & Deployment Decision
| Contamination | Flagged | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| `0.005` | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| `0.010` | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| `0.020` | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

We would deploy the **Z-Score rule (`|z| > 3`)** (or pair it with Isolation Forest `contamination=0.01` for multivariate checks), as the Z-Score achieves the highest F1 (`1.0000`, Precision `1.0000`, Recall `1.0000`) on these extreme basket anomalies. A z-score rule fails when a distribution is heavily skewed or when many extreme outliers inflate the mean and standard deviation (masking). Those conditions are present here—`order_value_inr` is strongly right-skewed (skewness `10.46`)—yet because the injected baskets are extreme (INR 14,000–40,000 vs normal baskets), z-score still separates them cleanly while IQR over-flags normal high-value orders.

## 5. Item-Based Collaborative Filtering (`data/interactions.csv`)
- **Matrix Sparsity:** `0.9179` (over the 3,000 x 80 panel; `0.9178` over observed users x 80 restaurants).
- **Neighbour Rule:** Mean-centred user ratings on 80% training split (`seed=42`); item-item cosine similarity (unrated = 0); top-10 positive-similarity neighbours (ties broken by smaller `restaurant_id`), fallback to user mean or global training mean.
- **Global-Mean Predictor Test RMSE:** `1.1751`
- **Item-Based CF Test RMSE:** `1.0055` (lower than global-mean baseline)
- **Why Item-CF Wins Despite `91.8%` Sparsity:** Even though ~91.8% of user-restaurant pairs are unrated, the 80 restaurants share enough co-rating overlap across 3,000 users to uncover latent cuisine taste groups and beat a constant global average.

### Top-5 Recommended Restaurants (Refit on All Ratings, Excluding Already Rated)
| User | Rated Count | Top-5 Recommendations (Restaurant ID & Predicted Rating) |
| --- | --- | --- |
| User 1 | 7 | R71 (2.4691), R58 (2.3439), R56 (2.2886), R46 (2.2824), R6 (2.2787) |
| User 2 | 6 | R42 (4.7815), R68 (4.7236), R10 (4.6988), R8 (4.6801), R59 (4.6446) |
| User 3 | 3 | R1 (4.0000), R11 (4.0000), R12 (4.0000), R13 (4.0000), R14 (4.0000) |
