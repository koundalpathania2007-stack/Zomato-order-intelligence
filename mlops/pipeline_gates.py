"""MLOps release gates for data quality, model performance, and prediction outputs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error


def load_threshold(path: Path = Path("models/cancel_threshold.json")) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("threshold", "optimal_threshold", "best_threshold", "chosen_threshold"):
        if key in data:
            return float(data[key])
    for val in data.values():
        if isinstance(val, (int, float)):
            return float(val)
    raise ValueError(f"Could not find numeric threshold in {path}")


def check_data_quality_gate(
    train_df: pd.DataFrame,
    eta_pipeline: Any,
    min_minority_share: float = 0.05,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    if "cancelled" not in train_df.columns:
        reasons.append("FAIL: 'cancelled' target column missing.")
    else:
        unique_targets = set(train_df["cancelled"].dropna().unique().tolist())
        if not unique_targets.issubset({0, 1}) or len(unique_targets) < 2:
            reasons.append(f"FAIL: 'cancelled' target is not binary {{0, 1}}: {unique_targets}.")
        else:
            minority_share = float((train_df["cancelled"] == 1).mean())
            if minority_share < min_minority_share:
                reasons.append(
                    f"FAIL: Minority class share {minority_share:.4f} is below threshold {min_minority_share:.4f}."
                )
            else:
                reasons.append(
                    f"PASS: Binary target valid; minority class share = {minority_share:.4f} (>= {min_minority_share:.4f})."
                )

    X_trans = eta_pipeline[:-1].transform(train_df)
    X_dense = X_trans.toarray() if hasattr(X_trans, "toarray") else np.asarray(X_trans)

    missing_after = int(np.isnan(X_dense).sum())
    if missing_after > 0:
        reasons.append(f"FAIL: {missing_after} missing values remain after pipeline imputation.")
    else:
        reasons.append("PASS: 0 missing values after pipeline imputation.")

    expected_cols = int(getattr(eta_pipeline[-1], "n_features_in_", X_dense.shape[1]))
    if X_dense.shape[1] != expected_cols:
        reasons.append(f"FAIL: Transformed feature count {X_dense.shape[1]} != expected {expected_cols}.")
    else:
        reasons.append(f"PASS: Exact expected transformed feature count verified ({expected_cols} columns).")

    raw_check_cols = [
        c for c in ["city", "items", "order_value_inr", "distance_km", "weather", "payment_mode", "promo_used"]
        if c in train_df.columns
    ]
    const_raw = [c for c in raw_check_cols if train_df[c].dropna().nunique() <= 1]
    variances = np.var(X_dense, axis=0)
    const_trans = int(np.sum(variances <= 1e-12))
    if const_raw or const_trans > 0:
        reasons.append(
            f"FAIL: Constant feature detected (raw={const_raw}, transformed_zero_var={const_trans})."
        )
    else:
        reasons.append("PASS: No constant features in raw inputs or transformed matrix.")

    passed = all(r.startswith("PASS:") for r in reasons)
    return passed, reasons


def check_model_gate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eta_pipeline: Any,
    cancel_pipeline: Any,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    y_train_eta = train_df["delivery_time_min"].to_numpy()
    y_test_eta = test_df["delivery_time_min"].to_numpy()
    baseline_pred = np.full_like(y_test_eta, fill_value=float(y_train_eta.mean()), dtype=float)
    baseline_rmse = float(root_mean_squared_error(y_test_eta, baseline_pred))
    eta_preds = np.asarray(eta_pipeline.predict(test_df), dtype=float)
    eta_rmse = float(root_mean_squared_error(y_test_eta, eta_preds))
    reduction_pct = (baseline_rmse - eta_rmse) / baseline_rmse * 100.0
    if reduction_pct < 30.0:
        reasons.append(
            f"FAIL: ETA RMSE reduction {reduction_pct:.2f}% is below 30.0% target (RMSE={eta_rmse:.4f} vs baseline={baseline_rmse:.4f})."
        )
    else:
        reasons.append(
            f"PASS: ETA test RMSE = {eta_rmse:.4f} min ({reduction_pct:.2f}% below baseline {baseline_rmse:.4f} min, >= 30% target)."
        )

    y_test_cancel = test_df["cancelled"].to_numpy()
    pos_rate = float(y_test_cancel.mean())
    cancel_probs = np.asarray(cancel_pipeline.predict_proba(test_df)[:, 1], dtype=float)
    if np.isnan(cancel_probs).any():
        reasons.append("FAIL: Cancel-risk predicted probabilities contain NaN values.")
    else:
        reasons.append("PASS: Cancel-risk predicted probabilities contain 0 NaN values.")

    pr_auc = float(average_precision_score(y_test_cancel, cancel_probs))
    if pr_auc < 2.0 * pos_rate:
        reasons.append(
            f"FAIL: Cancel-risk PR-AUC {pr_auc:.4f} is below 2x positive rate ({2.0 * pos_rate:.4f})."
        )
    else:
        reasons.append(
            f"PASS: Cancel-risk PR-AUC = {pr_auc:.4f} (>= 2x positive rate {2.0 * pos_rate:.4f})."
        )

    passed = all(r.startswith("PASS:") for r in reasons)
    return passed, reasons


def check_output_gate(
    test_df: pd.DataFrame,
    eta_pipeline: Any,
    cancel_pipeline: Any,
    threshold: float,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    eta_preds = np.asarray(eta_pipeline.predict(test_df), dtype=float)
    cancel_probs = np.asarray(cancel_pipeline.predict_proba(test_df)[:, 1], dtype=float)
    cancel_labels = (cancel_probs >= threshold).astype(int)

    if not set(np.unique(cancel_labels).tolist()).issubset({0, 1}):
        reasons.append(f"FAIL: Cancel-risk labels outside {{0, 1}}: {np.unique(cancel_labels)}.")
    else:
        reasons.append("PASS: Cancel-risk predicted labels strictly in {0, 1}.")

    if np.isnan(eta_preds).any() or not (eta_preds > 0).all():
        reasons.append("FAIL: ETA predictions contain non-positive or NaN values.")
    else:
        reasons.append(f"PASS: All {len(eta_preds)} ETA predictions are strictly positive (min={eta_preds.min():.2f} min).")

    passed = all(r.startswith("PASS:") for r in reasons)
    return passed, reasons


def run_all_gates(
    simulate_constant_feature: bool = False,
    min_minority_share: float = 0.05,
) -> tuple[bool, dict[str, tuple[bool, list[str]]]]:
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    if simulate_constant_feature:
        train_df = train_df.copy()
        train_df["distance_km"] = 5.0

    eta_pipeline = joblib.load("models/eta_pipeline.joblib")
    cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")
    threshold = load_threshold()

    results = {
        "data_quality_gate": check_data_quality_gate(train_df, eta_pipeline, min_minority_share=min_minority_share),
        "model_gate": check_model_gate(train_df, test_df, eta_pipeline, cancel_pipeline),
        "output_gate": check_output_gate(test_df, eta_pipeline, cancel_pipeline, threshold),
    }
    overall = all(res[0] for res in results.values())
    return overall, results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLOps release gates.")
    parser.add_argument(
        "--simulate-constant-feature",
        action="store_true",
        help="Inject a constant feature into training data to demonstrate gate failure.",
    )
    parser.add_argument(
        "--min-minority-share",
        type=float,
        default=0.05,
        help="Minimum acceptable minority class share (default 0.05).",
    )
    args = parser.parse_args()

    overall, results = run_all_gates(
        simulate_constant_feature=args.simulate_constant_feature,
        min_minority_share=args.min_minority_share,
    )
    for gate_name, (passed, reasons) in results.items():
        status = "PASSED" if passed else "FAILED"
        print(f"[{status}] {gate_name}")
        for r in reasons:
            print(f"  - {r}")

    print(f"OVERALL RELEASE GATE STATUS: {'PASSED' if overall else 'FAILED'}")
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
