# Part E: Serving, MLOps, Monitoring, and Responsible AI

## 1. FastAPI Serving & Packaging Overview
- **Service Endpoints (`app/main.py`):** `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`.
- **Zero Training-Serving Skew:** Both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib` embed `FunctionTransformer(build_features, kw_args={"freq_counts": ...})` as step 0, ensuring identical feature engineering and frozen training restaurant frequencies during online inference.
- **Container & Local Runtime:** `Dockerfile` uses `python:3.12-slim`, caches dependency layers (`requirements.txt` with PyTorch CPU wheel index), and launches Uvicorn on `0.0.0.0:8000`. Because Docker Engine/Desktop is unavailable on this local Windows workstation, the container image build could not be executed locally and the service was verified directly via Uvicorn and FastAPI `TestClient` (`GET /health` returned `{'status': 'ok'}`).

## 2. Release Gates (`mlops/pipeline_gates.py`)
- **Data-Quality Gate:** Verifies binary `cancelled` target, minority class share `>= 0.05` (observed `0.0654`), 0 missing values after pipeline imputation, exact expected transformed feature count, and absence of constant features.
- **Model Gate:** Confirms ETA test RMSE (`5.3279` min) achieves a `63.88%` reduction over the mean baseline (`14.7496` min, exceeding the `30%` requirement) and cancel-risk PR-AUC (`0.3390`) exceeds twice the positive rate (`0.1313`) with zero `NaN` probabilities.
- **Output Gate:** Ensures cancel-risk predictions are strictly in `{0, 1}` and all ETA predictions are strictly positive.
- **Configurable Minority Threshold:** The 5 percent minority-share threshold is configurable so teams can relax it for naturally rare operational events (such as fraud or severe cancellations under 5%) without blocking valid retraining runs while still catching broken all-zero label pipelines.

## 3. Structured Logging & Latency Distribution (`mlops/monitoring.py`)
Simulated **200** prediction requests (`100` `/predict/eta` + `100` `/predict/cancel-risk`) through `TestClient(app)`:

| Requests | Mean Latency (ms) | P50 Latency (ms) | P95 Latency (ms) | P99 Latency (ms) |
| :---: | :---: | :---: | :---: | :---: |
| 200 | 78.23 | 68.55 | 140.80 | 156.68 |

- **Why P99 Matters More Than Average:** Average latency hides rare worst-case stalls (such as garbage collection or cold cache spikes) that directly cause checkout timeouts and frustrated customers during peak dinner traffic, whereas P99 measures the tail experience of the slowest 1 percent of orders.

## 4. Data Drift Detection (`mlops/drift.py`)

### 4a. Reference (`data/train.csv`) vs Unshifted `data/test.csv`
| Feature | Model Role | Bins Used | KS Statistic | KS p-value | PSI | Drift Flag |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `items` | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | **no drift** |
| `order_value_inr` | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | **no drift** |
| `distance_km` | model feature | 10 | 0.0142 | 0.8471 | 0.0031 | **no drift** |
| `prep_time_min` | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | **no drift** |
| `rider_load` | not a model feature | 5 | 0.0048 | 1 | 0.0009 | **no drift** |
| `promo_used` | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | **no drift** |
| `weather` | model feature | 4 | N/A | N/A | 0.0007 | **no drift** |

### 4b. Reference (`data/train.csv`) vs Shifted Test Set (`distance_km + 4`, `heavy_rain = 25%`)
| Feature | Model Role | Bins Used | KS Statistic | KS p-value | PSI | Drift Flag |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `items` | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | **no drift** |
| `order_value_inr` | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | **no drift** |
| `distance_km` | model feature | 10 | 0.6178 | 3.409e-321 | 4.8945 | **significant drift** |
| `prep_time_min` | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | **no drift** |
| `rider_load` | not a model feature | 5 | 0.0048 | 1 | 0.0009 | **no drift** |
| `promo_used` | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | **no drift** |
| `weather` | model feature | 4 | N/A | N/A | 0.2326 | **significant drift** |

- **Retraining Rule:** If any active model feature exceeds `PSI > 0.20` (significant drift) for two consecutive daily monitoring windows or if rolling 7-day ETA RMSE / cancellation cost degrades by more than 10 percent against release baselines, the pipeline triggers an automated retraining job on the latest 90 days of audited orders. Re-trained artefacts are promoted to production only after passing all three checks in `mlops/pipeline_gates.py`.

## 5. Responsible AI

### 5i. Fairness Evaluation Across Cities (Cancel-Risk at Threshold `0.13`)
| City | Test Positives | Selection Rate | True-Positive Rate | False-Positive Rate | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bengaluru | 33 | 0.1293 | 0.4242 | 0.1093 | 0.2090 |
| Mumbai | 29 | 0.1676 | 0.6207 | 0.1411 | 0.2045 |
| Delhi | 25 | 0.1089 | 0.4400 | 0.0894 | 0.2245 |
| Hyderabad | 29 | 0.1221 | 0.5862 | 0.0882 | 0.3269 |
| Pune | 41 | 0.1163 | 0.4878 | 0.0810 | 0.3636 |

- **Demographic Parity Difference:** `0.0587`
- **Equal Opportunity Difference (TPR):** `0.1964`
- **Selection Ratio (`min / max` selection rate):** `0.6496` (`FLAGGED (< 0.80)`)
- **Honest Interpretation & Mitigation:** Each city in `data/test.csv` contains only ~25-38 positive cancellations (`157` total across 2,392 test orders), so a swing of just 2-3 flagged orders causes noticeable variance in city-level TPR and selection ratio. One practical mitigation is **city-aware threshold calibration** (adjusting decision thresholds per city to equalize TPR/selection rates), though its trade-off is slightly higher overall false-positive confirmation call costs (`INR 15` per call) in lower-risk cities.

### 5ii. Privacy & Data Classification
| File | Column / Key | Classification | Rationale |
| :--- | :--- | :--- | :--- |
| `restaurants.csv` | `restaurant_id` | Quasi-identifier | Merchant identifier; not linked to individual consumers |
| `restaurants.csv` | `cuisine` | Non-identifying | Public cuisine category |
| `restaurants.csv` | `rating` | Non-identifying | Aggregate merchant rating |
| `restaurants.csv` | `avg_prep_min` | Non-identifying | Aggregate kitchen prep time |
| `restaurants.csv` | `price_tier` | Non-identifying | Coarse 1-3 price bracket |
| `customers.csv` | `customer_id` | Direct identifier | Unique customer primary key |
| `customers.csv` | `city` | Quasi-identifier | Geographic attribute narrowing down an individual |
| `customers.csv` | `monthly_orders` | Quasi-identifier | Behavioural frequency that aids re-identification when combined |
| `customers.csv` | `avg_order_value_inr` | Quasi-identifier | Spending fingerprint when combined with city/frequency |
| `customers.csv` | `promo_share` | Quasi-identifier | Behavioural usage pattern |
| `customers.csv` | `late_night_share` | Quasi-identifier | Temporal lifestyle pattern |
| `orders.csv` | `order_id` | Direct identifier | Unique transaction key |
| `orders.csv` | `customer_id` | Direct identifier | Unique customer foreign key |
| `orders.csv` | `restaurant_id` | Quasi-identifier | Identifies venue visited when combined with timestamp |
| `orders.csv` | `order_ts` | Quasi-identifier | Exact minute timestamp narrowing down a specific trip |
| `orders.csv` | `city` | Quasi-identifier | Geographic location attribute |
| `orders.csv` | `items` | Non-identifying | Coarse basket item count |
| `orders.csv` | `order_value_inr` | Quasi-identifier | Exact bill value that can match a receipt when combined with time |
| `orders.csv` | `distance_km` | Quasi-identifier | Distance trace narrowing down customer location |
| `orders.csv` | `prep_time_min` | Non-identifying | Kitchen preparation duration |
| `orders.csv` | `rider_load` | Non-identifying | Operational courier workload |
| `orders.csv` | `weather` | Non-identifying | Environmental weather state |
| `orders.csv` | `payment_mode` | Non-identifying | Coarse payment type (UPI/card/COD/wallet) |
| `orders.csv` | `promo_used` | Non-identifying | Binary promotion flag |
| `orders.csv` | `delivery_time_min` | Non-identifying | Operational delivery duration target |
| `orders.csv` | `cancelled` | Non-identifying | Binary order outcome target |
| `orders.csv` | `refund_issued` | Non-identifying | Post-outcome refund flag |
| `anomaly_truth.csv` | `order_id` | Direct identifier | Links directly to transaction key in `orders.csv` |
| `interactions.csv` | `user_id` | Direct identifier | Separate rating-panel user identifier |
| `interactions.csv` | `restaurant_id` | Quasi-identifier | Identifies rated venue |
| `interactions.csv` | `rating` | Non-identifying | Coarse 1-5 preference score |
| `tickets.csv` | `ticket_id` | Direct identifier | Unique support ticket key |
| `tickets.csv` | `text` | Quasi-identifier | Free-text customer message that could contain user details |
| `tickets.csv` | `category` | Non-identifying | Broad support triage label |
| `help_center.json` | `doc_id` | Non-identifying | Public policy document identifier |
| `help_center.json` | `text` | Non-identifying | Public platform policy text |
| `golden_set.json` | `question` | Non-identifying | Synthetic policy evaluation prompt |
| `golden_set.json` | `expected_doc_id` | Non-identifying | Target policy ID for retrieval scoring |

- **Prediction Log Identifier Policy:** `logs/predictions.jsonl` stores **no customer, order, or restaurant identifiers at all** (only timestamp, model version, endpoint, prediction, confidence, and latency), which enables full aggregate latency and prediction-drift monitoring while eliminating re-identification risk if logs are ever exposed.
- **Pseudonymisation vs Anonymisation:** **Pseudonymisation** replaces direct identifiers (such as `customer_id`) with a reversible keyed token or hash so records can still be linked across systems by authorized key-holders, whereas **anonymisation** irreversibly strips or aggregates identifying attributes so an individual can never be re-identified from the data.

### 5iii. Human Oversight Policy (3 Cancel-Risk Bands)
| Risk Band | Operational Action | Expected Orders / 1,000 | Actual Cancels / 1,000 | Cost Implication |
| :--- | :--- | :---: | :---: | :--- |
| Low Risk (p < 0.13) | No action (automated standard dispatch) | 870.0 | 32.2 | INR 0 intervention; missed cancels incur INR 120 wasted dispatch |
| Medium Risk (0.13 <= p < 0.50) | Proactive confirmation message (automated in-app/SMS prompt) | 121.7 | 28.0 | Low-friction automated nudge; confirms borderline orders cheaply |
| High Risk (p >= 0.50) | Human support call before rider dispatch | 8.4 | 5.4 | INR 15 agent call per order; prevents INR 120 wasted dispatch |
