# Zomato Order Intelligence Platform

End-to-end, reproducible machine-learning and MLOps system for a food-delivery platform covering:
1. **Part A:** Data cleaning, strict leakage-free splitting, statistical auditing, and NumPy/Pandas verification.
2. **Part B:** Delivery-time (ETA) regression, cost-sensitive cancellation-risk classification (`INR 120` FN / `INR 15` FP) with SHAP explanations, and a PyTorch MLP challenger.
3. **Part C:** Customer segmentation (K-Means + PCA), abnormal-basket anomaly detection, and mean-centred item-based collaborative filtering.
4. **Part D:** Support ticket triage, hybrid RAG policy assistant (ChromaDB cosine + BM25 + Cross-Encoder), similarity threshold guardrail (`0.25`), and two-level input/output safety guardrails.
5. **Part E:** FastAPI serving (`app/main.py`), Docker packaging, release gates (`mlops/pipeline_gates.py`), structured monitoring (`mlops/monitoring.py`), drift detection (`mlops/drift.py`), fairness/privacy governance, and model cards.

---

## Data Dictionary

### `data/orders.csv` (Raw, Deliberately Dirty - 12,400 Rows)

| Column | Description |
| :--- | :--- |
| `order_id` | Unique order identifier (`100001` to `112000`; 400 exact duplicate rows present in raw file) |
| `customer_id` | Foreign key joining to `data/customers.csv` |
| `restaurant_id` | Foreign key joining to `data/restaurants.csv` |
| `order_ts` | Order timestamp stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | Delivery city (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`) with inconsistent case, spaces, and `"Bangalore"` spelling |
| `items` | Number of items in the order (includes 25 invalid `0`-item rows in raw data) |
| `order_value_inr` | Basket value in Indian Rupees (some rows stored as formatted text such as `"INR 1,240"`) |
| `distance_km` | Restaurant-to-customer distance in km (includes missing values and 15 invalid `-1.0` rows) |
| `prep_time_min` | Kitchen preparation time in minutes (contains missing values) |
| `rider_load` | Active orders already assigned to the rider (contains missing values) |
| `weather` | Weather condition (`clear`, `rain`, `heavy_rain`, or string `"NA"`) |
| `payment_mode` | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | Binary indicator (`0` or `1`) of whether a promo code was applied |
| `delivery_time_min` | Actual delivery duration in minutes - **Target for Part B Stage 1 (ETA)** |
| `cancelled` | Binary cancellation outcome (`0` or `1`) - **Target for Part B Stage 2 & Stage 3** |
| `refund_issued` | Binary post-outcome refund flag (`0` or `1`) - excluded from features as post-outcome leakage |

### Other Dataset Files
- `data/restaurants.csv`: Restaurant metadata (`restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` 1-3; 240 rows).
- `data/customers.csv`: Customer behavioural profiles (`customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`; 1,800 rows).
- `data/interactions.csv`: Separate user-restaurant rating panel (`user_id`, `restaurant_id`, `rating` 1-5; 19,694 ratings across 3,000 panel users and 80 restaurants).
- `data/tickets.csv`: Customer support tickets (`ticket_id`, `text`, `category` across 6 classes; 600 rows).
- `data/help_center.json`: 18 official help-centre policy documents (`doc_id`, `text`).
- `data/golden_set.json`: 16 evaluation questions paired with `expected_doc_id`.
- `data/anomaly_truth.csv`: Ground-truth `order_id` list of 120 injected abnormal high-value baskets (used only for scoring in Part C).

---

## Repository Layout

```text
├── README.md
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── data/
├── src/
├── scripts/
├── reports/
├── experiments/
├── models/
├── prompts/
├── app/
├── guardrails/
├── mlops/
├── tests/
└── docs/
```

---

## Free-Path Stack & Engineering Choices
- **Python Environment:** Python `3.14.3` CPU stack with exact package versions pinned in `requirements.txt` (`numpy`, `pandas`, `scipy`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `shap`, `torch` CPU build, `joblib`, `fastapi`, `uvicorn`, `pydantic`, `httpx`, `transformers`, `sentence-transformers`, `chromadb`, `rank-bm25`).
- **Part D Embeddings & Re-Ranker:** Local Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (384-dim unit vectors) stored in persisted ChromaDB with cosine distance (`hnsw:space = cosine`), fused with regex-tokenised BM25 (`RRF k=60`), and re-ranked locally with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Part D Language Model Path:** Uses the documented deterministic offline stub (rule-based ticket triage, verbatim top-ranked policy answer generation with `0.25` similarity refusal threshold, and token-overlap rubric judge) implementing the exact model call signatures so the entire repository runs offline with zero API keys.
- **Container & API Serving:** `Dockerfile` is included at the repository root; because Docker Desktop/Engine is unavailable on the local Windows workstation, the FastAPI application was verified directly with Uvicorn and FastAPI `TestClient`.

---

## Reproduction Commands (Run in Order from Repository Root)

On Windows PowerShell set `$env:PYTHONPATH="."` first (or prefix commands with `PYTHONPATH=.` on Linux/macOS):

1. **Generate synthetic datasets (seed `2026`):**
   ```bash
   python data/generate_data.py
   ```
   *Prints:* `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400` and dataset self-report summary.

2. **Part A - Clean, audit, split, impute, and run statistical tests:**
   ```bash
   PYTHONPATH=. python scripts/partA_clean_and_audit.py
   ```
   *Prints:* Cleaned row count `11960`, train/test split counts (`9568` / `2392`), Pandas-vs-NumPy max diff `< 1e-6`, and writes `reports/partA_data_audit.md`.

3. **Part B Stage 1 - Train and evaluate ETA regression pipeline:**
   ```bash
   PYTHONPATH=. python scripts/partB_eta.py
   ```
   *Prints:* Design matrix full-rank confirmation, tuning summary (`experiments/experiment_log.csv`), and final test RMSE (`5.3279` min, `63.88%` below baseline).

4. **Part B Stage 2 - Train and evaluate cancellation-risk classifier:**
   ```bash
   PYTHONPATH=. python scripts/partB_cancel.py
   ```
   *Prints:* 5-fold CV comparison, cost-optimal threshold (`0.13`), SHAP additivity check, and writes `models/cancel_pipeline.joblib` and `models/cancel_threshold.json`.

5. **Part B Stage 3 - Train and evaluate PyTorch neural challenger:**
   ```bash
   PYTHONPATH=. python scripts/partB_neural.py
   ```
   *Prints:* Parameter count equality check, early-stopping epoch summary, checkpoint reload verification (`< 1e-6`), and writes `models/cancel_mlp.pt`.

6. **Part C - Customer segmentation, anomaly detection, and collaborative filtering:**
   ```bash
   PYTHONPATH=. python scripts/partC.py
   ```
   *Prints:* Optimal `K`, PCA variance check, anomaly F1 scores, and item-based CF test RMSE vs global-mean baseline.

7. **Part D - Build persisted ChromaDB cosine index & evaluate support assistant:**
   ```bash
   PYTHONPATH=. python scripts/partD_build_index.py
   PYTHONPATH=. python scripts/partD_evaluate.py
   ```
   *Prints:* `18` indexed policy chunks (`384`-dim unit vectors), retrieval MRR/Hit@3 table, `0.25` similarity threshold sweep, guardrail precision/recall, and judge evaluation.

8. **Part E - Run API checks, release gates, drift detection, and generate final governance docs:**
   ```bash
   PYTHONPATH=. python -m tests.api_checks
   PYTHONPATH=. python -m mlops.pipeline_gates
   PYTHONPATH=. python -m mlops.drift
   PYTHONPATH=. python -m scripts.partE_evaluate
   ```
   *Prints:* `ALL API CHECKS PASSED!`, `OVERALL RELEASE GATE STATUS: PASSED`, drift tables, and updates `reports/partE_serving_and_responsible_ai.md`, `docs/`, and `README.md`.

---

## Running the API Server Locally

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Verify health endpoint locally:
```bash
curl -s localhost:8000/health
```
Returns `{"status": "ok"}`.
