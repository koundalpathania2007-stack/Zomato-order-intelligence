"""Data drift detection using two-sample KS tests and Population Stability Index (PSI)."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def get_active_model_features() -> set[str]:
    try:
        pipe = joblib.load("models/eta_pipeline.joblib")
        for _, step in pipe.named_steps.items():
            if hasattr(step, "transformers_"):
                cols: set[str] = set()
                for _, _, c in step.transformers_:
                    if isinstance(c, (list, tuple, np.ndarray, pd.Index)):
                        cols.update(str(x) for x in c)
                    elif isinstance(c, str) and c != "drop":
                        cols.add(c)
                if cols:
                    return cols
    except Exception:
        pass
    return {"items", "order_value_inr", "distance_km", "promo_used", "weather"}


def classify_psi(psi: float) -> str:
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def compute_numeric_drift(ref: pd.Series, cur: pd.Series) -> dict[str, float | int | str]:
    ref_clean = pd.to_numeric(ref, errors="coerce").dropna().to_numpy(dtype=float)
    cur_clean = pd.to_numeric(cur, errors="coerce").dropna().to_numpy(dtype=float)

    ks_res = ks_2samp(ref_clean, cur_clean)
    ks_stat = float(ks_res.statistic)
    ks_pval = float(ks_res.pvalue)

    raw_edges = np.quantile(ref_clean, np.linspace(0.0, 1.0, 11))
    edges = np.unique(raw_edges)
    n_bins = max(1, len(edges) - 1)

    if n_bins == 1:
        psi = 0.0
    else:
        bin_edges = edges.copy()
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref_clean, bins=bin_edges)
        cur_counts, _ = np.histogram(cur_clean, bins=bin_edges)

        expected = ref_counts / len(ref_clean)
        actual = cur_counts / len(cur_clean)
        expected = np.where(expected == 0, 1e-4, expected)
        actual = np.where(actual == 0, 1e-4, actual)
        psi = float(np.sum((actual - expected) * np.log(actual / expected)))

    return {
        "bins": n_bins,
        "ks_stat": ks_stat,
        "ks_pvalue": ks_pval,
        "psi": psi,
        "flag": classify_psi(psi),
    }


def compute_weather_psi(ref: pd.Series, cur: pd.Series) -> dict[str, float | int | str]:
    ref_cat = ref.fillna("missing").replace("", "missing").astype(str)
    cur_cat = cur.fillna("missing").replace("", "missing").astype(str)

    expected = np.array([(ref_cat == c).mean() for c in WEATHER_CATEGORIES], dtype=float)
    actual = np.array([(cur_cat == c).mean() for c in WEATHER_CATEGORIES], dtype=float)
    expected = np.where(expected == 0, 1e-4, expected)
    actual = np.where(actual == 0, 1e-4, actual)
    psi = float(np.sum((actual - expected) * np.log(actual / expected)))

    return {
        "bins": len(WEATHER_CATEGORIES),
        "ks_stat": float("nan"),
        "ks_pvalue": float("nan"),
        "psi": psi,
        "flag": classify_psi(psi),
    }


def build_shifted_test(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    weather_norm = shifted["weather"].fillna("missing").replace("", "missing").astype(str)
    current_heavy = int((weather_norm == "heavy_rain").sum())
    target_heavy = int(round(0.25 * len(shifted)))
    n_relabel = max(0, target_heavy - current_heavy)

    non_heavy_idx = shifted.index[weather_norm != "heavy_rain"].to_numpy()
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(non_heavy_idx, size=n_relabel, replace=False)
    shifted.loc[chosen_idx, "weather"] = "heavy_rain"
    return shifted


def evaluate_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> list[dict[str, object]]:
    active_cols = get_active_model_features()
    rows: list[dict[str, object]] = []
    for feat in NUMERIC_FEATURES:
        res = compute_numeric_drift(ref_df[feat], cur_df[feat])
        role = "model feature" if feat in active_cols else "not a model feature"
        rows.append({"feature": feat, "role": role, **res})
    w_res = compute_weather_psi(ref_df["weather"], cur_df["weather"])
    rows.append({"feature": "weather", "role": "model feature", **w_res})
    return rows


def main() -> None:
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    shifted_df = build_shifted_test(test_df, seed=42)

    for label, df in [("Unshifted Test Set", test_df), ("Shifted Test Set", shifted_df)]:
        print(f"=== Drift Report: {label} ===")
        for r in evaluate_drift(train_df, df):
            ks_str = f"{r['ks_stat']:.4f} (p={r['ks_pvalue']:.4g})" if not np.isnan(r["ks_stat"]) else "N/A (categorical)"
            print(
                f"  {r['feature']:16s} [{r['role']:19s}] | bins={r['bins']} | KS={ks_str:22s} | PSI={r['psi']:.4f} | {r['flag']}"
            )


if __name__ == "__main__":
    main()
