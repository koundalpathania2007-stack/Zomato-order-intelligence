# Zomato Order Intelligence Platform

End-to-end machine learning, customer intelligence, retrieval-augmented support assistant, and serving system built on a deterministic synthetic food-delivery dataset (`seed = 2026` for data generation; `seed = 42` for all modelling, splits, and evaluations).

## Repository Layout

- `data/` — Synthetic generator (`generate_data.py`), raw generated datasets, and Part A train/test splits (`train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv`).
- `src/` — Reusable Python modules (`cleaning.py`, `features.py`, etc.).
- `scripts/` — Runnable per-Part execution scripts (`partA_clean_and_audit.py`, etc.).
- `reports/` — Markdown analysis and evaluation reports (`partA_data_audit.md`, etc.).
- `models/` — Saved model artefacts and thresholds (each under 25 MB).
- `experiments/` — Experiment tracking logs (`experiment_log.csv`).
- `prompts/` — Prompt templates for ticket triage, RAG answers, and answer judging.
- `app/` — FastAPI application and assistant modules.
- `guardrails/` — Input and output safety guardrails.
- `mlops/` — Release gates, structured monitoring, and drift detection.
- `tests/` — Automated API verification checks (`api_checks.py`).
- `docs/` — Verification log, model cards, and architectural decision records.

## Data Dictionary

### `data/orders.csv` (Raw, Deliberately Dirty — 12,400 rows)

| Column | Meaning |
| --- | --- |
| `order_id` | Unique order identifier (12,000 unique IDs + 400 exact duplicate rows in raw file). |
| `customer_id` | Foreign key joining to `data/customers.csv`. |
| `restaurant_id` | Foreign key joining to `data/restaurants.csv`. |
| `order_ts` | Order timestamp stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`). |
| `city` | Order city with inconsistent case, stray spaces, and the spelling variant `"Bangalore"`. |
| `items` | Number of items in the order (includes 25 impossible `0`-item rows in raw file). |
| `order_value_inr` | Basket value in Indian Rupees (some rows stored as text such as `INR 1,240`). |
| `distance_km` | Restaurant-to-customer distance in km (includes missing values and 15 negative values in raw file). |
| `prep_time_min` | Kitchen preparation time in minutes (includes missing values). |
| `rider_load` | Orders already assigned to the rider (includes missing values). |
| `weather` | Weather condition (`clear`, `rain`, `heavy_rain`, or literal text `NA`). |
| `payment_mode` | Payment method used (`upi`, `card`, `cod`, `wallet`). |
| `promo_used` | Binary flag (`0`/`1`) indicating whether a promo code was applied. |
| `delivery_time_min` | Actual delivery time in minutes — target for Part B, Stage 1 (ETA regression). |
| `cancelled` | Binary flag (`0`/`1`) indicating order cancellation — target for Part B, Stage 2 (cancellation risk). |
| `refund_issued` | Binary flag (`0`/`1`) recorded after order outcome (post-outcome leakage column; excluded from features). |

### Other Generated Data Files

- `data/restaurants.csv`: Restaurant catalog (`restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` from 1 to 3; 240 rows).
- `data/customers.csv`: Customer behavioural profiles (`customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`; 1,800 rows across 3 hidden segments, used in Part C).
- `data/interactions.csv`: Separate rating panel (`user_id`, `restaurant_id`, `rating` 1 to 5; ~92% sparse; `user_id` is independent of `customers.csv`'s `customer_id`, used in Part C).
- `data/tickets.csv`: Customer support tickets (`ticket_id`, `text`, `category` across 6 classes: `delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`; 600 rows, used in Part D).
- `data/help_center.json`: 18 help-centre policy documents (`doc_id`, `text`) used for RAG indexing and retrieval in Part D.
- `data/golden_set.json`: 16 evaluation questions (`question`, `expected_doc_id`) for measuring retrieval and grounded answer quality in Part D.
- `data/anomaly_truth.csv`: `order_id` list of the 120 orders injected with abnormal baskets (25–39 items, INR 14,000–40,000), used strictly for scoring anomaly detectors in Part C.

## Reproduction Commands (In Order)

Run all commands from the repository root with `PYTHONPATH=.` set (on Windows PowerShell use `$env:PYTHONPATH="."` before the command).

1. **Generate synthetic dataset:** `python data/generate_data.py`
   - *Result:* Generates 6 CSV files and 2 JSON files in `data/` (`orders.csv`: 12,400 rows, 12,000 unique IDs, 400 exact duplicates).
2. **Part A — Clean, split, verify, and run statistical audit:** `PYTHONPATH=. python scripts/partA_clean_and_audit.py`
   - *Result:* `Cleaned row count: 11960` | `Split saved -> train: 9568, test: 2392` | `NumPy vs pandas max abs diff: 1.42e-14 (< 1e-6 PASSED)` | Report written to `reports/partA_data_audit.md`.

*(Commands for Parts B, C, D, and E will be appended as each stage is completed.)*