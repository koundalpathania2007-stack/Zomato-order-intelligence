# Part B — Stage 1: Delivery-Time ETA Regression Report

## 1. Problem Framing & Baseline
- **Target:** `delivery_time_min` (continuous delivery duration in minutes).
- **Problem Type:** Supervised tabular regression on the Part A stratified split (`data/train.csv` and `data/test.csv`, `seed = 42`).
- **Baseline (Training Mean = 53.9166 min):** Test RMSE = **14.7496 min**.
- **Success Criterion (at least 30% RMSE reduction vs baseline):** Target Test RMSE <= **10.3247 min**.
- **Final Model Result:** Test RMSE = **5.3279 min** (**63.88%** reduction vs baseline) — Target Met.

## 2. Feature Engineering & Leakage Register
`build_features(df, freq_counts)` runs as the first step of every pipeline via `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`. Restaurant frequency counts come strictly from `data/train.csv` (unseen IDs map to `0`; no target used).

- **Linear-family design matrix rank check (with intercept column):** `rank = 33` vs `X.shape[1] + 1 = 33` (full column rank confirmed with `OneHotEncoder(drop='first')`).

| Column / Feature | Decision | Rationale |
| --- | --- | --- |
| `order_id` | Excluded | Row identifier with no predictive signal; keeping it risks memorisation/overfitting. |
| `cancelled` | Excluded | Separate target for Part B Stage 2; not an input feature for ETA regression. |
| `refund_issued` | Excluded | Post-outcome column recorded after order completion/cancellation (target leakage). |
| `delivery_time_min` | Target | Regression target variable; never included in input features. |
| `prep_time_min` | Kept (operational estimate) | Treated as a known kitchen prep estimate at order/dispatch time; imputed from train median when missing. |
| `rider_load` | Kept (operational estimate) | Treated as active rider load snapshot available at assignment/ETA time; imputed from train median when missing. |

## 3. Linear & KNN Models (5-Fold CV, Seed 42)
- **Linear Regression 5-fold CV RMSE:** `4.7815` min.
- **Top 3 Linear Model Coefficients (by magnitude):**
- `cat__weather_heavy_rain`: +13.9293 min
- `num__distance_km`: +11.1040 min
- `cat__weather_rain`: +5.8615 min

| k (odd) | 5-Fold CV RMSE Mean | 5-Fold CV RMSE Std |
| --- | --- | --- |
| 3 | 7.7511 | 0.2013 |
| 5 | 7.3517 | 0.2285 |
| 7 | 7.2053 | 0.2971 |
| 9 | 7.1362 | 0.2720 |
| 11 | 7.1087 | 0.2619 |
| 13 | 7.1137 | 0.2624 |
| 15 | 7.1056 | 0.2613 |
| 17 | 7.1142 | 0.2688 |
| 19 | 7.1145 | 0.2779 |
| 21 | 7.1253 | 0.2683 |
| 23 | 7.1413 | 0.2692 |
| 25 | 7.1611 | 0.2659 |
| 27 | 7.1702 | 0.2719 |
| 29 | 7.1853 | 0.2739 |
| 31 | 7.2046 | 0.2618 |

Best KNN `k`: **15** (CV RMSE = `7.1056` min).

## 4. Regularisation (Ridge, Lasso, ElasticNet)
- Best Ridge CV RMSE: `4.7815` min (best alpha around `2.154`).
- Best Lasso CV RMSE: `4.7799` min (best alpha around `0.01292`).
- Lasso zeroed features count: **10** (`['num__items', 'num__hour_sin', 'num__hour_cos', 'num__rest_price_tier', 'cat__city_Mumbai', 'cat__city_Pune', 'cat__payment_mode_cod', 'cat__payment_mode_wallet', 'cat__rest_cuisine_Pizza', 'cat__rest_cuisine_South Indian']`). Lasso uses L1 penalty with non-differentiable corner at zero that shrinks weak coefficients to exact zero, whereas Ridge uses L2 penalty that shrinks smoothly toward zero without forcing exact zeros.
- Best ElasticNet CV RMSE: `4.7813` min (best alpha around `0.001`).

## 5. Tree Ensembles & ETA Validation Split (80/20, Seed 42)
- **Random Forest (fit on 80% train sub-split):** OOB R2 = `0.8681`, Validation R2 = `0.8650`, Test R2 (reporting) = `0.8654`.
- **XGBoost on Validation Split:** xgboost unavailable (No module named 'xgboost').
- **Top 5 by Impurity Importance:**
- `num__distance_km`: 0.6563
- `num__prep_time_min`: 0.1491
- `num__dist_x_rain`: 0.0583
- `num__rider_load`: 0.0271
- `num__is_peak_hour`: 0.0229
- **Top 5 by Permutation Importance:**
- `num__distance_km`: 1.0362
- `num__prep_time_min`: 0.2270
- `num__dist_x_rain`: 0.0910
- `num__rider_load`: 0.0415
- `num__is_peak_hour`: 0.0400
- **Why they can disagree:** Impurity importance favours high-cardinality or continuous features with many split points on training splits, whereas permutation importance measures out-of-sample error increase on validation data and can split credit among correlated features.

## 6. Tuning & Experiment Log
All tuning runs (`GridSearchCV` and `RandomizedSearchCV` with 24 sampled configurations) are logged in `experiments/experiment_log.csv` (`data_version = 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`), with test metrics populated only in the `FINAL` row:
- **Test RMSE:** `5.3279` min
- **Test MAE:** `3.9118` min
- **Test R2:** `0.8695`

## 7. Residual & Segment Analysis (Test Set)
- **Overall Residual (`actual - predicted`):** mean = `+0.0236` min, std = `5.3289` min.

| City | Test Orders | RMSE (min) | Residual Std (min) |
| --- | --- | --- | --- |
| Bengaluru | 518 | 5.2414 | 5.2464 |
| Delhi | 450 | 4.8625 | 4.8653 |
| Hyderabad | 426 | 5.4857 | 5.4879 |
| Mumbai | 525 | 5.1787 | 5.1832 |
| Pune | 473 | 5.8395 | 5.8364 |

| Distance Band | Test Orders | RMSE (min) | Residual Std (min) |
| --- | --- | --- | --- |
| short (<= 3.0 km) | 950 | 4.0482 | 4.0503 |
| medium (3.0 to 7.0 km) | 1021 | 4.5446 | 4.5425 |
| long (> 7.0 km) | 330 | 6.6585 | 6.6291 |
| distance missing | 91 | 13.5118 | 13.5845 |

- **Business Translation:** A typical ETA estimate has a mean absolute error of about **3.91 minutes** (RMSE **5.33 minutes**). Showing a short buffer or range during peak/rainy hours helps customers trust promises.
- **Limitations:** Longer-distance and adverse-weather orders carry higher variance than short clear-weather trips, and missing operational/distance inputs rely on training medians.

## 8. Saved Artefact
- **Path:** `models/eta_pipeline.joblib`
- **Size:** `6.66` MB (< 25 MB limit)
- **SHA-256:** `0af9d1c411be1927d1efa78b05ce5302064715f6dd30c389c9041ff6683f5487`
- **Security Note:** Never load a `.joblib` or pickle model file from an untrusted source.
