"""End-to-end Part E evaluation: latency benchmark, gates, drift, fairness, privacy, model cards, verification log, and README."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from app.main import app
from mlops.drift import build_shifted_test, evaluate_drift
from mlops.monitoring import LOG_PATH
from mlops.pipeline_gates import load_threshold

FENCE = "`" * 3


def get_valid_test_rows(test_df: pd.DataFrame, n: int = 100) -> pd.DataFrame:
    req_cols = [
        "customer_id",
        "restaurant_id",
        "order_ts",
        "city",
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
        "payment_mode",
        "promo_used",
    ]
    clean = test_df.dropna(subset=req_cols).copy()
    clean = clean[clean["weather"].isin(["clear", "rain", "heavy_rain"])]
    return clean.head(n)


def get_expected_fields(path: str) -> set[str] | None:
    try:
        spec = app.openapi()
        schema_ref = (
            spec["paths"][path]["post"]["requestBody"]["content"]["application/json"]["schema"].get("$ref", "")
        )
        if schema_ref.startswith("#/components/schemas/"):
            schema_name = schema_ref.split("/")[-1]
            props = spec["components"]["schemas"][schema_name].get("properties", {})
            if props:
                return set(props.keys())
    except Exception:
        pass
    return None


def build_payload(row: pd.Series, allowed_fields: set[str] | None) -> dict[str, object]:
    full = {
        "order_id": int(row["order_id"]) if "order_id" in row else 100001,
        "customer_id": int(row["customer_id"]),
        "restaurant_id": int(row["restaurant_id"]),
        "order_ts": str(row["order_ts"]),
        "city": str(row["city"]),
        "items": int(row["items"]),
        "order_value_inr": float(row["order_value_inr"]),
        "distance_km": float(row["distance_km"]),
        "prep_time_min": float(row["prep_time_min"]),
        "rider_load": int(row["rider_load"]),
        "weather": str(row["weather"]),
        "payment_mode": str(row["payment_mode"]),
        "promo_used": int(row["promo_used"]),
    }
    if allowed_fields is None:
        return full
    return {k: v for k, v in full.items() if k in allowed_fields}


def run_latency_benchmark(test_df: pd.DataFrame) -> tuple[dict[str, float], list[str], dict[str, object]]:
    sample_rows = get_valid_test_rows(test_df, n=100)
    eta_fields = get_expected_fields("/predict/eta")
    cancel_fields = get_expected_fields("/predict/cancel-risk")
    latencies_ms: list[float] = []

    with TestClient(app) as client:
        health_resp = client.get("/health").json()
        for idx, (_, row) in enumerate(sample_rows.iterrows()):
            p_eta = build_payload(row, eta_fields)
            t0 = time.perf_counter()
            r1 = client.post("/predict/eta", json=p_eta)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert r1.status_code == 200, f"ETA request failed at {idx}: {r1.text}"

            p_cancel = build_payload(row, cancel_fields)
            t1 = time.perf_counter()
            r2 = client.post("/predict/cancel-risk", json=p_cancel)
            latencies_ms.append((time.perf_counter() - t1) * 1000.0)
            assert r2.status_code == 200, f"Cancel request failed at {idx}: {r2.text}"

    arr = np.array(latencies_ms, dtype=float)
    stats = {
        "count": int(len(arr)),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }
    log_lines = Path(LOG_PATH).read_text(encoding="utf-8").strip().splitlines()
    sample_logs = log_lines[-20:]
    return stats, sample_logs, health_resp


def compute_fairness_and_oversight(
    test_df: pd.DataFrame,
    cancel_pipe,
    threshold: float,
) -> tuple[list[dict[str, object]], dict[str, float], list[dict[str, object]]]:
    y_true = test_df["cancelled"].to_numpy(dtype=int)
    probs = np.asarray(cancel_pipe.predict_proba(test_df)[:, 1], dtype=float)
    y_pred = (probs >= threshold).astype(int)

    cities = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    city_rows: list[dict[str, object]] = []
    for c in cities:
        mask = (test_df["city"] == c).to_numpy()
        yt = y_true[mask]
        yp = y_pred[mask]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        sel_rate = float(yp.mean())
        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        city_rows.append(
            {
                "city": c,
                "positives": int(yt.sum()),
                "selection_rate": sel_rate,
                "tpr": tpr,
                "fpr": fpr,
                "precision": prec,
            }
        )

    sel_rates = [r["selection_rate"] for r in city_rows]
    tprs = [r["tpr"] for r in city_rows]
    summary = {
        "dp_diff": float(max(sel_rates) - min(sel_rates)),
        "eo_diff": float(max(tprs) - min(tprs)),
        "sel_ratio": float(min(sel_rates) / max(sel_rates)) if max(sel_rates) > 0 else 0.0,
    }

    high_t = max(0.50, round(threshold + 0.15, 2))
    bands = [
        {
            "band": f"Low Risk (p < {threshold:.2f})",
            "mask": probs < threshold,
            "action": "No action (automated standard dispatch)",
            "unit_cost_note": "INR 0 intervention; missed cancels incur INR 120 wasted dispatch",
        },
        {
            "band": f"Medium Risk ({threshold:.2f} <= p < {high_t:.2f})",
            "mask": (probs >= threshold) & (probs < high_t),
            "action": "Proactive confirmation message (automated in-app/SMS prompt)",
            "unit_cost_note": "Low-friction automated nudge; confirms borderline orders cheaply",
        },
        {
            "band": f"High Risk (p >= {high_t:.2f})",
            "mask": probs >= high_t,
            "action": "Human support call before rider dispatch",
            "unit_cost_note": "INR 15 agent call per order; prevents INR 120 wasted dispatch",
        },
    ]
    n_total = len(test_df)
    oversight_rows: list[dict[str, object]] = []
    for b in bands:
        m = b["mask"]
        cnt = int(m.sum())
        per_1k = cnt / n_total * 1000.0
        cancels_in_band = int(y_true[m].sum())
        oversight_rows.append(
            {
                "band": b["band"],
                "action": b["action"],
                "orders_per_1000": round(per_1k, 1),
                "actual_cancels_per_1000": round(cancels_in_band / n_total * 1000.0, 1),
                "cost_implication": b["unit_cost_note"],
            }
        )

    return city_rows, summary, oversight_rows


def capture_cmd(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
    return proc.returncode, out


def main() -> None:
    Path("docs").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    threshold = load_threshold()

    y_train_eta = train_df["delivery_time_min"].to_numpy()
    y_test_eta = test_df["delivery_time_min"].to_numpy()
    baseline_rmse = float(root_mean_squared_error(y_test_eta, np.full_like(y_test_eta, y_train_eta.mean())))
    eta_preds = np.asarray(eta_pipe.predict(test_df), dtype=float)
    eta_rmse = float(root_mean_squared_error(y_test_eta, eta_preds))
    eta_mae = float(mean_absolute_error(y_test_eta, eta_preds))
    eta_r2 = float(r2_score(y_test_eta, eta_preds))
    eta_red = (baseline_rmse - eta_rmse) / baseline_rmse * 100.0

    eta_city_lines = ["| City | Test Orders | RMSE (min) |", "| :--- | :---: | :---: |"]
    for c in ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]:
        m = (test_df["city"] == c).to_numpy()
        c_rmse = float(root_mean_squared_error(y_test_eta[m], eta_preds[m]))
        eta_city_lines.append(f"| {c} | {int(m.sum())} | {c_rmse:.4f} |")

    y_test_cancel = test_df["cancelled"].to_numpy(dtype=int)
    cancel_probs = np.asarray(cancel_pipe.predict_proba(test_df)[:, 1], dtype=float)
    cancel_pr_auc = float(average_precision_score(y_test_cancel, cancel_probs))
    cancel_roc_auc = float(roc_auc_score(y_test_cancel, cancel_probs))
    pos_rate = float(y_test_cancel.mean())

    def cost_per_1k(t: float) -> tuple[float, float, float]:
        yp = (cancel_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test_cancel, yp, labels=[0, 1]).ravel()
        cost = (120.0 * fn + 15.0 * fp) / len(y_test_cancel) * 1000.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        return float(cost), float(rec), float(prec)

    cost_opt, rec_opt, prec_opt = cost_per_1k(threshold)
    cost_05, rec_05, prec_05 = cost_per_1k(0.50)

    lat_stats, sample_logs, health_resp = run_latency_benchmark(test_df)

    rc_api, out_api = capture_cmd([sys.executable, "-m", "tests.api_checks"])
    assert rc_api == 0, f"tests.api_checks failed: {out_api}"
    rc_pass, out_gate_pass = capture_cmd([sys.executable, "-m", "mlops.pipeline_gates"])
    assert rc_pass == 0, f"Passing gate failed: {out_gate_pass}"
    rc_fail, out_gate_fail = capture_cmd([sys.executable, "-m", "mlops.pipeline_gates", "--simulate-constant-feature"])
    assert rc_fail != 0, "Failing gate unexpectedly exited with 0"
    rc_drift, out_drift = capture_cmd([sys.executable, "-m", "mlops.drift"])
    assert rc_drift == 0

    unshifted_rows = evaluate_drift(train_df, test_df)
    shifted_df = build_shifted_test(test_df, seed=42)
    shifted_rows = evaluate_drift(train_df, shifted_df)

    city_rows, fair_summary, oversight_rows = compute_fairness_and_oversight(test_df, cancel_pipe, threshold)

    def fmt_drift_table(rows: list[dict[str, object]]) -> str:
        lines = [
            "| Feature | Model Role | Bins Used | KS Statistic | KS p-value | PSI | Drift Flag |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
        for r in rows:
            ks_s = f"{r['ks_stat']:.4f}" if not np.isnan(r["ks_stat"]) else "N/A"
            ks_p = f"{r['ks_pvalue']:.4g}" if not np.isnan(r["ks_pvalue"]) else "N/A"
            lines.append(
                f"| `{r['feature']}` | {r['role']} | {r['bins']} | {ks_s} | {ks_p} | {r['psi']:.4f} | **{r['flag']}** |"
            )
        return "\n".join(lines)

    fair_lines = [
        "| City | Test Positives | Selection Rate | True-Positive Rate | False-Positive Rate | Precision |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in city_rows:
        fair_lines.append(
            f"| {r['city']} | {r['positives']} | {r['selection_rate']:.4f} | {r['tpr']:.4f} | {r['fpr']:.4f} | {r['precision']:.4f} |"
        )

    over_lines = [
        "| Risk Band | Operational Action | Expected Orders / 1,000 | Actual Cancels / 1,000 | Cost Implication |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ]
    for r in oversight_rows:
        over_lines.append(
            f"| {r['band']} | {r['action']} | {r['orders_per_1000']:.1f} | {r['actual_cancels_per_1000']:.1f} | {r['cost_implication']} |"
        )

    privacy_table = """| File | Column / Key | Classification | Rationale |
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
| `golden_set.json` | `expected_doc_id` | Non-identifying | Target policy ID for retrieval scoring |"""

    sel_status = "FLAGGED (< 0.80)" if fair_summary["sel_ratio"] < 0.80 else "PASS (>= 0.80)"

    partE_report = f"""# Part E: Serving, MLOps, Monitoring, and Responsible AI

## 1. FastAPI Serving & Packaging Overview
- **Service Endpoints (`app/main.py`):** `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`.
- **Zero Training-Serving Skew:** Both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib` embed `FunctionTransformer(build_features, kw_args={{"freq_counts": ...}})` as step 0, ensuring identical feature engineering and frozen training restaurant frequencies during online inference.
- **Container & Local Runtime:** `Dockerfile` uses `python:3.12-slim`, caches dependency layers (`requirements.txt` with PyTorch CPU wheel index), and launches Uvicorn on `0.0.0.0:8000`. Because Docker Engine/Desktop is unavailable on this local Windows workstation, the container image build could not be executed locally and the service was verified directly via Uvicorn and FastAPI `TestClient` (`GET /health` returned `{health_resp}`).

## 2. Release Gates (`mlops/pipeline_gates.py`)
- **Data-Quality Gate:** Verifies binary `cancelled` target, minority class share `>= 0.05` (observed `{train_df['cancelled'].mean():.4f}`), 0 missing values after pipeline imputation, exact expected transformed feature count, and absence of constant features.
- **Model Gate:** Confirms ETA test RMSE (`{eta_rmse:.4f}` min) achieves a `{eta_red:.2f}%` reduction over the mean baseline (`{baseline_rmse:.4f}` min, exceeding the `30%` requirement) and cancel-risk PR-AUC (`{cancel_pr_auc:.4f}`) exceeds twice the positive rate (`{2.0 * pos_rate:.4f}`) with zero `NaN` probabilities.
- **Output Gate:** Ensures cancel-risk predictions are strictly in `{{0, 1}}` and all ETA predictions are strictly positive.
- **Configurable Minority Threshold:** The 5 percent minority-share threshold is configurable so teams can relax it for naturally rare operational events (such as fraud or severe cancellations under 5%) without blocking valid retraining runs while still catching broken all-zero label pipelines.

## 3. Structured Logging & Latency Distribution (`mlops/monitoring.py`)
Simulated **{lat_stats['count']}** prediction requests (`100` `/predict/eta` + `100` `/predict/cancel-risk`) through `TestClient(app)`:

| Requests | Mean Latency (ms) | P50 Latency (ms) | P95 Latency (ms) | P99 Latency (ms) |
| :---: | :---: | :---: | :---: | :---: |
| {lat_stats['count']} | {lat_stats['mean']:.2f} | {lat_stats['p50']:.2f} | {lat_stats['p95']:.2f} | {lat_stats['p99']:.2f} |

- **Why P99 Matters More Than Average:** Average latency hides rare worst-case stalls (such as garbage collection or cold cache spikes) that directly cause checkout timeouts and frustrated customers during peak dinner traffic, whereas P99 measures the tail experience of the slowest 1 percent of orders.

## 4. Data Drift Detection (`mlops/drift.py`)

### 4a. Reference (`data/train.csv`) vs Unshifted `data/test.csv`
{fmt_drift_table(unshifted_rows)}

### 4b. Reference (`data/train.csv`) vs Shifted Test Set (`distance_km + 4`, `heavy_rain = 25%`)
{fmt_drift_table(shifted_rows)}

- **Retraining Rule:** If any active model feature exceeds `PSI > 0.20` (significant drift) for two consecutive daily monitoring windows or if rolling 7-day ETA RMSE / cancellation cost degrades by more than 10 percent against release baselines, the pipeline triggers an automated retraining job on the latest 90 days of audited orders. Re-trained artefacts are promoted to production only after passing all three checks in `mlops/pipeline_gates.py`.

## 5. Responsible AI

### 5i. Fairness Evaluation Across Cities (Cancel-Risk at Threshold `{threshold:.2f}`)
{chr(10).join(fair_lines)}

- **Demographic Parity Difference:** `{fair_summary['dp_diff']:.4f}`
- **Equal Opportunity Difference (TPR):** `{fair_summary['eo_diff']:.4f}`
- **Selection Ratio (`min / max` selection rate):** `{fair_summary['sel_ratio']:.4f}` (`{sel_status}`)
- **Honest Interpretation & Mitigation:** Each city in `data/test.csv` contains only ~25-38 positive cancellations (`{int(y_test_cancel.sum())}` total across 2,392 test orders), so a swing of just 2-3 flagged orders causes noticeable variance in city-level TPR and selection ratio. One practical mitigation is **city-aware threshold calibration** (adjusting decision thresholds per city to equalize TPR/selection rates), though its trade-off is slightly higher overall false-positive confirmation call costs (`INR 15` per call) in lower-risk cities.

### 5ii. Privacy & Data Classification
{privacy_table}

- **Prediction Log Identifier Policy:** `logs/predictions.jsonl` stores **no customer, order, or restaurant identifiers at all** (only timestamp, model version, endpoint, prediction, confidence, and latency), which enables full aggregate latency and prediction-drift monitoring while eliminating re-identification risk if logs are ever exposed.
- **Pseudonymisation vs Anonymisation:** **Pseudonymisation** replaces direct identifiers (such as `customer_id`) with a reversible keyed token or hash so records can still be linked across systems by authorized key-holders, whereas **anonymisation** irreversibly strips or aggregates identifying attributes so an individual can never be re-identified from the data.

### 5iii. Human Oversight Policy (3 Cancel-Risk Bands)
{chr(10).join(over_lines)}
"""
    Path("reports/partE_serving_and_responsible_ai.md").write_text(partE_report, encoding="utf-8")

    eta_card = f"""# Model Card: Delivery-Time (ETA) Regression Pipeline (`models/eta_pipeline.joblib`)

## Intended Use
- **Primary Use:** Predict real-time order delivery duration (`delivery_time_min`) at checkout so customers receive an accurate arrival estimate.
- **Out-of-Scope Use:** Not intended for rider payroll penalties, disciplinary actions, or routes outside the 5 supported Indian metro cities.

## Training Data
- **Source:** `data/train.csv` (`{len(train_df)}` cleaned, stratified training orders from Jan-Apr 2026 across Bengaluru, Mumbai, Delhi, Hyderabad, and Pune), joined with `restaurants.csv` inside `src/features.py`.
- **Leakage Controls:** Excludes `order_id`, `cancelled`, `refund_issued`, and `delivery_time_min`; `prep_time_min` and `rider_load` follow the Part B leakage register so only order-time features are used.

## Evaluation Metrics (Held-Out `data/test.csv`, `n = {len(test_df)}`)
- **Mean Baseline Test RMSE:** `{baseline_rmse:.4f}` minutes
- **Final Pipeline Test RMSE:** `{eta_rmse:.4f}` minutes (`{eta_red:.2f}%` error reduction, exceeding the `30%` target)
- **Final Pipeline Test MAE:** `{eta_mae:.4f}` minutes
- **Final Pipeline Test R-squared:** `{eta_r2:.4f}`

### Segment Performance by City
{chr(10).join(eta_city_lines)}

## Limitations & Ethical Considerations
- Synthetic data distributions assume stationary weather and traffic patterns; sudden monsoon surges or unmodeled road closures increase tail error.
- Wide uncertainty on long-distance and imputed-distance orders means the UI should display an ETA window (e.g., `+/- 5 min`) rather than an over-confident point estimate.
"""
    Path("docs/model_card_eta.md").write_text(eta_card, encoding="utf-8")

    cancel_card = f"""# Model Card: Cancellation-Risk Classifier (`models/cancel_pipeline.joblib`)

## Intended Use
- **Primary Use:** Estimate order cancellation probability at checkout to trigger proactive confirmation workflows (`INR 15` call/nudge) and avoid wasted rider dispatches (`INR 120` loss).
- **Out-of-Scope Use:** Must never be used to automatically block, ban, or deny service to customers without human review.

## Training Data
- **Source:** `data/train.csv` (`{len(train_df)}` orders, positive cancellation rate `{train_df['cancelled'].mean():.4f}`), evaluated on `data/test.csv` (`{len(test_df)}` orders, positive rate `{pos_rate:.4f}`).
- **Leakage Controls:** Explicitly removes post-outcome `refund_issued` and `delivery_time_min` (which artificially inflate ROC-AUC above `0.99`).

## Evaluation Metrics (Held-Out `data/test.csv`)
- **Precision-Recall AUC:** `{cancel_pr_auc:.4f}` (vs no-skill baseline `{pos_rate:.4f}`)
- **ROC-AUC:** `{cancel_roc_auc:.4f}`
- **Cost-Optimal Threshold (`{threshold:.2f}`, chosen on training OOF only):** Expected cost = **`INR {cost_opt:.2f}` / 1,000 orders** (`Recall = {rec_opt:.4f}`, `Precision = {prec_opt:.4f}`)
- **Default Threshold (`0.50`) Comparison:** Expected cost = **`INR {cost_05:.2f}` / 1,000 orders** (`Recall = {rec_05:.4f}`, `Precision = {prec_05:.4f}`)

### Segment Performance by City (at Threshold `{threshold:.2f}`)
{chr(10).join(fair_lines)}

## Limitations & Ethical Considerations
- Rare-event base rate (`~6.5%`) limits maximum achievable precision; false positives must remain lightweight customer-friendly confirmations rather than punitive blocks.
- City-level sample sizes in test splits are small (~30 positives/city), requiring ongoing fairness monitoring across regions and payment modes (e.g., COD orders).
"""
    Path("docs/model_card_cancel_risk.md").write_text(cancel_card, encoding="utf-8")

    decisions_md = """# Architecture & ML Decision Records

## ADR-001: Embed `build_features` Inside Pickled Scikit-Learn Pipelines
- **Context:** Offline training scripts and online FastAPI endpoints both transform raw order dictionaries into engineered cyclical, interaction, binned, and restaurant-frequency features.
- **Decision:** Wrap `build_features(df, freq_counts)` inside `FunctionTransformer` as step 0 of both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib`.
- **Consequence:** Training-set restaurant frequency counts travel inside the serialized artefact and are never recomputed at inference time, eliminating training-serving skew (`< 1e-9` difference).

## ADR-002: Cost-Driven Threshold Selection Over Default 0.50 Cutoff
- **Context:** Cancellations represent a rare class (`~6.5%`), and missing a cancellation (`INR 120` wasted dispatch) is 8x costlier than a false alarm (`INR 15` confirmation call).
- **Decision:** Tune the decision threshold on training out-of-fold probabilities by minimizing `120 * FN + 15 * FP` per 1,000 orders, saving the result in `models/cancel_threshold.json`.
- **Consequence:** Captures substantially higher recall on risky orders and lowers expected operational cost per 1,000 orders compared to a `0.50` threshold.

## ADR-003: Deterministic Local Fallback Stub for Support Assistant LLM Tasks
- **Context:** Part D requires ticket triage, grounded policy QA, and rubric judging without paid API keys or heavy GPU hardware.
- **Decision:** Use `all-MiniLM-L6-v2` + ChromaDB cosine retrieval + BM25 + `cross-encoder/ms-marco-MiniLM-L-6-v2` locally, paired with a deterministic rule/overlap engine following the exact LLM interface signatures.
- **Consequence:** Zero external API keys or network dependencies at runtime, sub-second deterministic execution on CPU, and 100% reproducibility on a fresh clone.

## ADR-004: Zero-Identifier Structured Prediction Logs
- **Context:** Production monitoring requires tracking request volume, latency percentiles, and prediction drift without creating privacy exposure.
- **Decision:** Log only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` to `logs/predictions.jsonl`, omitting `customer_id`, `order_id`, and raw payloads.
- **Consequence:** Eliminates PII/re-identification risk in operational log files while preserving full SLA and drift observability.

## Short Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Mitigation |
| :--- | :--- | :---: | :---: | :--- |
| R-01 | Sudden weather or distance distribution shift degrades ETA and cancellation calibration | Medium | High | Automated daily KS + PSI drift checks (`mlops/drift.py`) with retraining trigger at `PSI > 0.20` |
| R-02 | High false-positive rate on COD orders causes customer annoyance from extra confirmation calls | Medium | Medium | Three-band human oversight routing so borderline orders receive low-friction automated nudges |
| R-03 | Prompt injection or PII leakage in customer support responses | Low | High | Two-level input guard (`guardrails/input_guard.py`), similarity threshold (`0.25`), and regex PII/link output guard (`guardrails/output_guard.py`) |
| R-04 | Untrusted `.joblib` deserialization vulnerability | Low | High | Load models only from version-controlled internal `models/` directory verified by SHA-256 checksums |
"""
    Path("docs/decisions.md").write_text(decisions_md, encoding="utf-8")

    verif_md = f"""# System Verification Log

## 1. FastAPI Endpoint & Offline Parity Checks (`python -m tests.api_checks`)
- **Exit Status:** `{rc_api}`
{FENCE}text
{out_api}
{FENCE}

## 2. Container Packaging & Local Runtime Verification
- **Dockerfile:** Present at repository root (`Dockerfile`), built on `python:3.12-slim` with cached `requirements.txt` layer (CPU PyTorch index) and `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
- **Docker Execution Statement:** Docker Engine / Docker Desktop is not installed on this local Windows machine, so the `docker build` and `docker run` commands (`docker build -t zomato-order-intelligence .` and `docker run -p 8000:8000 zomato-order-intelligence`) could not be executed locally; as specified in the project dependency guidelines, the `Dockerfile` is committed for inspection and the identical FastAPI application was verified locally via Uvicorn / `TestClient` (`GET /health` -> `{health_resp}`).

## 3. MLOps Release Gates (`mlops/pipeline_gates.py`)

### 3a. Passing Run (`python -m mlops.pipeline_gates`)
- **Exit Status:** `{rc_pass}`
{FENCE}text
{out_gate_pass}
{FENCE}

### 3b. Deliberate Failing Run (`python -m mlops.pipeline_gates --simulate-constant-feature`)
- **Exit Status:** `{rc_fail}` (non-zero exit status confirmed)
{FENCE}text
{out_gate_fail}
{FENCE}

## 4. API Latency Benchmark (200 Requests) & Structured Logs (`logs/predictions.jsonl`)
- **Simulated Workload:** `200` requests (`100` `POST /predict/eta` + `100` `POST /predict/cancel-risk`) via `TestClient(app)`
- **Latency Percentiles:** **P50 = `{lat_stats['p50']:.2f}` ms** | **P95 = `{lat_stats['p95']:.2f}` ms** | **P99 = `{lat_stats['p99']:.2f}` ms** (Mean = `{lat_stats['mean']:.2f}` ms)
- **Why P99 Matters More Than Average:** Average latency masks rare worst-case stalls (such as garbage collection or cold cache spikes) that cause checkout timeouts during peak traffic, whereas P99 measures the tail experience of the slowest 1 percent of requests.

### 20 Verbatim Sample Lines from `logs/predictions.jsonl`
{FENCE}jsonl
{chr(10).join(sample_logs)}
{FENCE}

## 5. Drift Detection Run (`python -m mlops.drift`)
- **Exit Status:** `{rc_drift}`
{FENCE}text
{out_drift}
{FENCE}
"""
    Path("docs/verification_log.md").write_text(verif_md, encoding="utf-8")

    partA_script = next(Path("scripts").glob("partA*.py"), Path("scripts/partA_clean_and_audit.py")).as_posix()
    py_ver = sys.version.split()[0]

    readme_md = f"""# Zomato Order Intelligence Platform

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

{FENCE}text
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
{FENCE}

---

## Free-Path Stack & Engineering Choices
- **Python Environment:** Python `{py_ver}` CPU stack with exact package versions pinned in `requirements.txt` (`numpy`, `pandas`, `scipy`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `shap`, `torch` CPU build, `joblib`, `fastapi`, `uvicorn`, `pydantic`, `httpx`, `transformers`, `sentence-transformers`, `chromadb`, `rank-bm25`).
- **Part D Embeddings & Re-Ranker:** Local Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (384-dim unit vectors) stored in persisted ChromaDB with cosine distance (`hnsw:space = cosine`), fused with regex-tokenised BM25 (`RRF k=60`), and re-ranked locally with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Part D Language Model Path:** Uses the documented deterministic offline stub (rule-based ticket triage, verbatim top-ranked policy answer generation with `0.25` similarity refusal threshold, and token-overlap rubric judge) implementing the exact model call signatures so the entire repository runs offline with zero API keys.
- **Container & API Serving:** `Dockerfile` is included at the repository root; because Docker Desktop/Engine is unavailable on the local Windows workstation, the FastAPI application was verified directly with Uvicorn and FastAPI `TestClient`.

---

## Reproduction Commands (Run in Order from Repository Root)

On Windows PowerShell set `$env:PYTHONPATH="."` first (or prefix commands with `PYTHONPATH=.` on Linux/macOS):

1. **Generate synthetic datasets (seed `2026`):**
   {FENCE}bash
   python data/generate_data.py
   {FENCE}
   *Prints:* `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400` and dataset self-report summary.

2. **Part A - Clean, audit, split, impute, and run statistical tests:**
   {FENCE}bash
   PYTHONPATH=. python {partA_script}
   {FENCE}
   *Prints:* Cleaned row count `11960`, train/test split counts (`9568` / `2392`), Pandas-vs-NumPy max diff `< 1e-6`, and writes `reports/partA_data_audit.md`.

3. **Part B Stage 1 - Train and evaluate ETA regression pipeline:**
   {FENCE}bash
   PYTHONPATH=. python scripts/partB_eta.py
   {FENCE}
   *Prints:* Design matrix full-rank confirmation, tuning summary (`experiments/experiment_log.csv`), and final test RMSE (`{eta_rmse:.4f}` min, `{eta_red:.2f}%` below baseline).

4. **Part B Stage 2 - Train and evaluate cancellation-risk classifier:**
   {FENCE}bash
   PYTHONPATH=. python scripts/partB_cancel.py
   {FENCE}
   *Prints:* 5-fold CV comparison, cost-optimal threshold (`{threshold:.2f}`), SHAP additivity check, and writes `models/cancel_pipeline.joblib` and `models/cancel_threshold.json`.

5. **Part B Stage 3 - Train and evaluate PyTorch neural challenger:**
   {FENCE}bash
   PYTHONPATH=. python scripts/partB_neural.py
   {FENCE}
   *Prints:* Parameter count equality check, early-stopping epoch summary, checkpoint reload verification (`< 1e-6`), and writes `models/cancel_mlp.pt`.

6. **Part C - Customer segmentation, anomaly detection, and collaborative filtering:**
   {FENCE}bash
   PYTHONPATH=. python scripts/partC.py
   {FENCE}
   *Prints:* Optimal `K`, PCA variance check, anomaly F1 scores, and item-based CF test RMSE vs global-mean baseline.

7. **Part D - Build persisted ChromaDB cosine index & evaluate support assistant:**
   {FENCE}bash
   PYTHONPATH=. python scripts/partD_build_index.py
   PYTHONPATH=. python scripts/partD_evaluate.py
   {FENCE}
   *Prints:* `18` indexed policy chunks (`384`-dim unit vectors), retrieval MRR/Hit@3 table, `0.25` similarity threshold sweep, guardrail precision/recall, and judge evaluation.

8. **Part E - Run API checks, release gates, drift detection, and generate final governance docs:**
   {FENCE}bash
   PYTHONPATH=. python -m tests.api_checks
   PYTHONPATH=. python -m mlops.pipeline_gates
   PYTHONPATH=. python -m mlops.drift
   PYTHONPATH=. python -m scripts.partE_evaluate
   {FENCE}
   *Prints:* `ALL API CHECKS PASSED!`, `OVERALL RELEASE GATE STATUS: PASSED`, drift tables, and updates `reports/partE_serving_and_responsible_ai.md`, `docs/`, and `README.md`.

---

## Running the API Server Locally

{FENCE}bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
{FENCE}

Verify health endpoint locally:
{FENCE}bash
curl -s localhost:8000/health
{FENCE}
Returns `{{"status": "ok"}}`.
"""
    Path("README.md").write_text(readme_md, encoding="utf-8")
    print("PART E PHASE 2 COMPLETE: All reports, model cards, decisions, verification log, and README generated!")
    print(f"API Latency (200 reqs) -> P50: {lat_stats['p50']:.2f} ms | P95: {lat_stats['p95']:.2f} ms | P99: {lat_stats['p99']:.2f} ms")
    print(f"Fairness -> DP diff: {fair_summary['dp_diff']:.4f} | EO diff: {fair_summary['eo_diff']:.4f} | Selection ratio: {fair_summary['sel_ratio']:.4f}")
    print(f"Gates -> Pass exit={rc_pass}, Deliberate Fail exit={rc_fail}")


if __name__ == "__main__":
    main()