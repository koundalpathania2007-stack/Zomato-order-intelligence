# Model Card: Delivery-Time (ETA) Regression Pipeline (`models/eta_pipeline.joblib`)

## Intended Use
- **Primary Use:** Predict real-time order delivery duration (`delivery_time_min`) at checkout so customers receive an accurate arrival estimate.
- **Out-of-Scope Use:** Not intended for rider payroll penalties, disciplinary actions, or routes outside the 5 supported Indian metro cities.

## Training Data
- **Source:** `data/train.csv` (`9568` cleaned, stratified training orders from Jan-Apr 2026 across Bengaluru, Mumbai, Delhi, Hyderabad, and Pune), joined with `restaurants.csv` inside `src/features.py`.
- **Leakage Controls:** Excludes `order_id`, `cancelled`, `refund_issued`, and `delivery_time_min`; `prep_time_min` and `rider_load` follow the Part B leakage register so only order-time features are used.

## Evaluation Metrics (Held-Out `data/test.csv`, `n = 2392`)
- **Mean Baseline Test RMSE:** `14.7496` minutes
- **Final Pipeline Test RMSE:** `5.3279` minutes (`63.88%` error reduction, exceeding the `30%` target)
- **Final Pipeline Test MAE:** `3.9118` minutes
- **Final Pipeline Test R-squared:** `0.8695`

### Segment Performance by City
| City | Test Orders | RMSE (min) |
| :--- | :---: | :---: |
| Bengaluru | 518 | 5.2414 |
| Mumbai | 525 | 5.1787 |
| Delhi | 450 | 4.8625 |
| Hyderabad | 426 | 5.4857 |
| Pune | 473 | 5.8395 |

## Limitations & Ethical Considerations
- Synthetic data distributions assume stationary weather and traffic patterns; sudden monsoon surges or unmodeled road closures increase tail error.
- Wide uncertainty on long-distance and imputed-distance orders means the UI should display an ETA window (e.g., `+/- 5 min`) rather than an over-confident point estimate.
