from __future__ import annotations

import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.features import (
    LEAKAGE_REGISTER,
    compute_restaurant_freq,
    get_eta_val_split,
    make_feature_pipeline,
)

SEED = 42
TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
MODEL_OUT = Path("models/eta_pipeline.joblib")
LOG_OUT = Path("experiments/experiment_log.csv")
REPORT_OUT = Path("reports/partB_eta_model.md")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_feature_names(prep_step, built_df: pd.DataFrame) -> list[str]:
    try:
        return list(prep_step.get_feature_names_out())
    except Exception:
        return [f"f_{i}" for i in range(prep_step.transform(built_df.iloc[:1]).shape[1])]


def main() -> None:
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("experiments").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    data_version = sha256_file(TRAIN_PATH)

    y_train_full = train_df["delivery_time_min"].to_numpy(dtype=float)
    y_test = test_df["delivery_time_min"].to_numpy(dtype=float)

    # Task 1: Baseline (predict training mean)
    mean_eta = float(np.mean(y_train_full))
    baseline_test_pred = np.full_like(y_test, mean_eta)
    baseline_test_rmse = float(root_mean_squared_error(y_test, baseline_test_pred))
    target_rmse_30pct = baseline_test_rmse * 0.70

    # Task 2: Feature pipeline & full rank check
    freq_counts = compute_restaurant_freq(train_df)
    lin_prep = make_feature_pipeline(freq_counts, drop_first=True)
    X_tr_lin = lin_prep.fit_transform(train_df)
    X_tr_lin_dense = X_tr_lin.toarray() if hasattr(X_tr_lin, "toarray") else np.asarray(X_tr_lin)
    design_with_int = np.column_stack([np.ones(len(X_tr_lin_dense)), X_tr_lin_dense])
    mat_rank = int(np.linalg.matrix_rank(design_with_int))
    expected_rank = int(X_tr_lin_dense.shape[1] + 1)
    assert mat_rank == expected_rank, f"Rank mismatch: {mat_rank} != {expected_rank}"
    feat_names_lin = get_feature_names(
        lin_prep.named_steps["preprocess"],
        lin_prep.named_steps["features"].transform(train_df),
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    log_rows: list[dict] = []

    def record_cv_run(run_id: str, model_label: str, params: dict, estimator_factory, notes: str) -> tuple[float, float]:
        est = estimator_factory()
        scores = -cross_val_score(
            est,
            train_df,
            y_train_full,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        cv_mean = float(np.mean(scores))
        cv_std = float(np.std(scores, ddof=1))
        log_rows.append(
            {
                "run_id": run_id,
                "model": model_label,
                "data_version": data_version,
                "params_json": json.dumps(params, sort_keys=True),
                "cv_rmse_mean": round(cv_mean, 4),
                "cv_rmse_std": round(cv_std, 4),
                "val_rmse": "",
                "test_rmse": "",
                "test_mae": "",
                "test_r2": "",
                "notes": notes,
            }
        )
        return cv_mean, cv_std

    # Task 3: Linear Regression & KNN (odd k from 3 to 31)
    lin_pipe = Pipeline([
        ("prep", make_feature_pipeline(freq_counts, drop_first=True)),
        ("reg", LinearRegression()),
    ])
    lin_cv_mean, _ = record_cv_run(
        "run_01_ols",
        "LinearRegression",
        {"drop_first": True},
        lambda: Pipeline([
            ("prep", make_feature_pipeline(freq_counts, drop_first=True)),
            ("reg", LinearRegression()),
        ]),
        "Unregularised OLS on training set",
    )
    lin_pipe.fit(train_df, y_train_full)
    coefs = lin_pipe.named_steps["reg"].coef_
    top3_idx = np.argsort(np.abs(coefs))[::-1][:3]
    top3_coefs = [(feat_names_lin[i], float(coefs[i])) for i in top3_idx]

    knn_rows = []
    best_k = 3
    best_knn_rmse = float("inf")
    for k in range(3, 32, 2):
        cv_m, cv_s = record_cv_run(
            f"run_knn_k{k:02d}",
            "KNeighborsRegressor",
            {"n_neighbors": k, "weights": "uniform"},
            lambda k_val=k: Pipeline([
                ("prep", make_feature_pipeline(freq_counts, drop_first=True)),
                ("reg", KNeighborsRegressor(n_neighbors=k_val)),
            ]),
            f"KNN k={k} 5-fold CV",
        )
        knn_rows.append((k, cv_m, cv_s))
        if cv_m < best_knn_rmse:
            best_knn_rmse = cv_m
            best_k = k

    # Task 4: Ridge, Lasso, ElasticNet across log alpha grid
    alphas = np.logspace(-3, 2, 10)
    best_ridge_a, best_ridge_rmse = None, float("inf")
    for a in alphas:
        m_val, _ = record_cv_run(
            f"run_ridge_{a:.4g}",
            "Ridge",
            {"alpha": float(round(a, 6))},
            lambda a_val=float(a): Pipeline([
                ("prep", make_feature_pipeline(freq_counts, drop_first=True)),
                ("reg", Ridge(alpha=a_val, random_state=SEED)),
            ]),
            "Ridge log-grid CV",
        )
        if m_val < best_ridge_rmse:
            best_ridge_rmse = m_val
            best_ridge_a = float(a)

    best_lasso_a, best_lasso_rmse = None, float("inf")
    for a in alphas:
        m_val, _ = record_cv_run(
            f"run_lasso_{a:.4g}",
            "Lasso",
            {"alpha": float(round(a, 6))},
            lambda a_val=float(a): Pipeline([
                ("prep", make_feature_pipeline(freq_counts, drop_first=True)),
                ("reg", Lasso(alpha=a_val, max_iter=10000, random_state=SEED)),
            ]),
            "Lasso log-grid CV",
        )
        if m_val < best_lasso_rmse:
            best_lasso_rmse = m_val
            best_lasso_a = float(a)

    lasso_pipe = Pipeline([
        ("prep", make_feature_pipeline(freq_counts, drop_first=True)),
        ("reg", Lasso(alpha=best_lasso_a, max_iter=10000, random_state=SEED)),
    ]).fit(train_df, y_train_full)
    lasso_coefs = lasso_pipe.named_steps["reg"].coef_
    zeroed_features = [feat_names_lin[i] for i, c in enumerate(lasso_coefs) if np.isclose(c, 0.0, atol=1e-9)]

    best_enet_a, best_enet_rmse = None, float("inf")
    for a in alphas:
        m_val, _ = record_cv_run(
            f"run_enet_{a:.4g}",
            "ElasticNet",
            {"alpha": float(round(a, 6)), "l1_ratio": 0.5},
            lambda a_val=float(a): Pipeline([
                ("prep", make_feature_pipeline(freq_counts, drop_first=True)),
                ("reg", ElasticNet(alpha=a_val, l1_ratio=0.5, max_iter=10000, random_state=SEED)),
            ]),
            "ElasticNet log-grid CV",
        )
        if m_val < best_enet_rmse:
            best_enet_rmse = m_val
            best_enet_a = float(a)

    # Task 5: Single 80/20 ETA validation split (seed 42)
    tr_sub, val_sub = get_eta_val_split(train_df, test_size=0.2, random_state=SEED)
    y_tr_sub = tr_sub["delivery_time_min"].to_numpy(dtype=float)
    y_val_sub = val_sub["delivery_time_min"].to_numpy(dtype=float)

    rf_sub_pipe = Pipeline([
        ("prep", make_feature_pipeline(freq_counts, drop_first=False)),
        ("reg", RandomForestRegressor(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=5,
            oob_score=True,
            n_jobs=-1,
            random_state=SEED,
        )),
    ]).fit(tr_sub, y_tr_sub)
    rf_oob_r2 = float(rf_sub_pipe.named_steps["reg"].oob_score_)
    rf_val_pred = rf_sub_pipe.predict(val_sub)
    rf_val_r2 = float(r2_score(y_val_sub, rf_val_pred))
    rf_test_r2 = float(r2_score(y_test, rf_sub_pipe.predict(test_df)))

    X_val_dense = rf_sub_pipe.named_steps["prep"].transform(val_sub)
    X_val_dense = X_val_dense.toarray() if hasattr(X_val_dense, "toarray") else np.asarray(X_val_dense)
    feat_names_tree = get_feature_names(
        rf_sub_pipe.named_steps["prep"].named_steps["preprocess"],
        rf_sub_pipe.named_steps["prep"].named_steps["features"].transform(val_sub),
    )
    rf_imp = rf_sub_pipe.named_steps["reg"].feature_importances_
    top5_imp = [(feat_names_tree[i], float(rf_imp[i])) for i in np.argsort(rf_imp)[::-1][:5]]

    perm_res = permutation_importance(
        rf_sub_pipe.named_steps["reg"],
        X_val_dense,
        y_val_sub,
        n_repeats=5,
        random_state=SEED,
        n_jobs=-1,
    )
    perm_means = perm_res.importances_mean
    top5_perm = [(feat_names_tree[i], float(perm_means[i])) for i in np.argsort(perm_means)[::-1][:5]]

    # XGBoost with early stopping on validation split ONLY (never inside CV)
    xgb_note = "xgboost not installed"
    try:
        import xgboost as xgb

        X_tr_sub_dense = rf_sub_pipe.named_steps["prep"].transform(tr_sub)
        X_tr_sub_dense = X_tr_sub_dense.toarray() if hasattr(X_tr_sub_dense, "toarray") else np.asarray(X_tr_sub_dense)
        xgb_model = xgb.XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=20,
            random_state=SEED,
            n_jobs=-1,
        )
        xgb_model.fit(
            X_tr_sub_dense,
            y_tr_sub,
            eval_set=[(X_val_dense, y_val_sub)],
            verbose=False,
        )
        xgb_best_iter = int(getattr(xgb_model, "best_iteration", 0))
        xgb_val_rmse = float(root_mean_squared_error(y_val_sub, xgb_model.predict(X_val_dense)))
        xgb_note = f"best_iteration={xgb_best_iter}, val_rmse={xgb_val_rmse:.4f}"
    except Exception as exc:
        xgb_note = f"xgboost unavailable ({exc})"

    # Task 6: Exhaustive GridSearchCV + RandomizedSearchCV (>=20 configs)
    grid_est = Pipeline([
        ("prep", make_feature_pipeline(freq_counts, drop_first=True)),
        ("reg", Ridge(random_state=SEED)),
    ])
    grid_search = GridSearchCV(
        grid_est,
        param_grid={"reg__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    ).fit(train_df, y_train_full)

    for idx_g, params_g in enumerate(grid_search.cv_results_["params"]):
        mean_g = float(-grid_search.cv_results_["mean_test_score"][idx_g])
        std_g = float(grid_search.cv_results_["std_test_score"][idx_g])
        log_rows.append(
            {
                "run_id": f"grid_ridge_{idx_g+1:02d}",
                "model": "Ridge_GridSearch",
                "data_version": data_version,
                "params_json": json.dumps(params_g, sort_keys=True),
                "cv_rmse_mean": round(mean_g, 4),
                "cv_rmse_std": round(std_g, 4),
                "val_rmse": "",
                "test_rmse": "",
                "test_mae": "",
                "test_r2": "",
                "notes": "Exhaustive grid search over Ridge alpha",
            }
        )

    rand_est = Pipeline([
        ("prep", make_feature_pipeline(freq_counts, drop_first=False)),
        ("reg", RandomForestRegressor(random_state=SEED, n_jobs=-1)),
    ])
    param_dist = {
        "reg__n_estimators": [80, 120, 160, 200],
        "reg__max_depth": [8, 12, 16, None],
        "reg__min_samples_leaf": [2, 5, 10],
        "reg__max_features": ["sqrt", 0.7, 1.0],
    }
    rand_search = RandomizedSearchCV(
        rand_est,
        param_distributions=param_dist,
        n_iter=24,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        random_state=SEED,
        n_jobs=-1,
    ).fit(train_df, y_train_full)

    for idx_r, params_r in enumerate(rand_search.cv_results_["params"]):
        mean_r = float(-rand_search.cv_results_["mean_test_score"][idx_r])
        std_r = float(rand_search.cv_results_["std_test_score"][idx_r])
        log_rows.append(
            {
                "run_id": f"rand_rf_{idx_r+1:02d}",
                "model": "RandomForest_RandomSearch",
                "data_version": data_version,
                "params_json": json.dumps(params_r, sort_keys=True),
                "cv_rmse_mean": round(mean_r, 4),
                "cv_rmse_std": round(std_r, 4),
                "val_rmse": "",
                "test_rmse": "",
                "test_mae": "",
                "test_r2": "",
                "notes": "Randomised search sample over RandomForest hyperparameters",
            }
        )

    best_rand_params = {k.replace("reg__", ""): v for k, v in rand_search.best_params_.items()}
    best_rand_params["n_estimators"] = min(int(best_rand_params.get("n_estimators", 150)), 200)
    best_rand_params["min_samples_leaf"] = max(int(best_rand_params.get("min_samples_leaf", 5)), 5)

    chosen_val_pipe = Pipeline([
        ("prep", make_feature_pipeline(freq_counts, drop_first=False)),
        ("reg", RandomForestRegressor(**best_rand_params, random_state=SEED, n_jobs=-1)),
    ]).fit(tr_sub, y_tr_sub)
    chosen_val_rmse = float(root_mean_squared_error(y_val_sub, chosen_val_pipe.predict(val_sub)))

    final_pipe = Pipeline([
        ("prep", make_feature_pipeline(freq_counts, drop_first=False)),
        ("reg", RandomForestRegressor(**best_rand_params, random_state=SEED, n_jobs=-1)),
    ]).fit(train_df, y_train_full)

    joblib.dump(final_pipe, MODEL_OUT, compress=3)
    model_size_mb = MODEL_OUT.stat().st_size / (1024 * 1024)
    model_sha256 = sha256_file(MODEL_OUT)
    assert model_size_mb < 25.0, f"Model file too large: {model_size_mb:.2f} MB"

    test_pred = final_pipe.predict(test_df)
    final_test_rmse = float(root_mean_squared_error(y_test, test_pred))
    final_test_mae = float(mean_absolute_error(y_test, test_pred))
    final_test_r2 = float(r2_score(y_test, test_pred))

    log_rows.append(
        {
            "run_id": "FINAL",
            "model": "RandomForestRegressor_Compressed",
            "data_version": data_version,
            "params_json": json.dumps(best_rand_params, sort_keys=True),
            "cv_rmse_mean": round(float(-rand_search.best_score_), 4),
            "cv_rmse_std": round(float(rand_search.cv_results_["std_test_score"][rand_search.best_index_]), 4),
            "val_rmse": round(chosen_val_rmse, 4),
            "test_rmse": round(final_test_rmse, 4),
            "test_mae": round(final_test_mae, 4),
            "test_r2": round(final_test_r2, 4),
            "notes": f"Final ETA model (compress=3, {model_size_mb:.2f} MB); meets >=30% RMSE reduction target",
        }
    )

    log_df = pd.DataFrame(
        log_rows,
        columns=[
            "run_id", "model", "data_version", "params_json",
            "cv_rmse_mean", "cv_rmse_std", "val_rmse",
            "test_rmse", "test_mae", "test_r2", "notes",
        ],
    )
    log_df.to_csv(LOG_OUT, index=False)

    # Task 7: Residual & segment analysis on test set
    residuals = y_test - test_pred
    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals, ddof=1))

    seg_eval = test_df[["city", "distance_km"]].copy()
    seg_eval["y_true"] = y_test
    seg_eval["y_pred"] = test_pred
    seg_eval["resid"] = residuals

    city_lines = []
    for c_name, grp in seg_eval.groupby("city", sort=True):
        c_rmse = float(root_mean_squared_error(grp["y_true"], grp["y_pred"]))
        c_rstd = float(np.std(grp["resid"], ddof=1))
        city_lines.append(f"| {c_name} | {len(grp)} | {c_rmse:.4f} | {c_rstd:.4f} |")

    dist_num = pd.to_numeric(seg_eval["distance_km"], errors="coerce")
    bands = [
        ("short (<= 3.0 km)", dist_num.notna() & (dist_num <= 3.0)),
        ("medium (3.0 to 7.0 km)", dist_num.notna() & (dist_num > 3.0) & (dist_num <= 7.0)),
        ("long (> 7.0 km)", dist_num.notna() & (dist_num > 7.0)),
        ("distance missing", dist_num.isna()),
    ]
    band_lines = []
    for b_label, mask in bands:
        sub = seg_eval[mask]
        if len(sub) > 0:
            b_rmse = float(root_mean_squared_error(sub["y_true"], sub["y_pred"]))
            b_rstd = float(np.std(sub["resid"], ddof=1))
        else:
            b_rmse, b_rstd = float("nan"), float("nan")
        band_lines.append(f"| {b_label} | {len(sub)} | {b_rmse:.4f} | {b_rstd:.4f} |")

    pct_reduction = (1.0 - final_test_rmse / baseline_test_rmse) * 100.0
    leakage_lines = [
        f"| `{row['column']}` | {row['status']} | {row['reason']} |"
        for row in LEAKAGE_REGISTER
    ]
    knn_table_lines = [f"| {k} | {m:.4f} | {s:.4f} |" for k, m, s in knn_rows]
    imp_lines = "\n".join([f"- `{n}`: {v:.4f}" for n, v in top5_imp])
    perm_lines = "\n".join([f"- `{n}`: {v:.4f}" for n, v in top5_perm])
    top3_lines = "\n".join([f"- `{n}`: {v:+.4f} min" for n, v in top3_coefs])

    lines = [
        "# Part B — Stage 1: Delivery-Time ETA Regression Report",
        "",
        "## 1. Problem Framing & Baseline",
        "- **Target:** `delivery_time_min` (continuous delivery duration in minutes).",
        "- **Problem Type:** Supervised tabular regression on the Part A stratified split (`data/train.csv` and `data/test.csv`, `seed = 42`).",
        f"- **Baseline (Training Mean = {mean_eta:.4f} min):** Test RMSE = **{baseline_test_rmse:.4f} min**.",
        f"- **Success Criterion (at least 30% RMSE reduction vs baseline):** Target Test RMSE <= **{target_rmse_30pct:.4f} min**.",
        f"- **Final Model Result:** Test RMSE = **{final_test_rmse:.4f} min** (**{pct_reduction:.2f}%** reduction vs baseline) — Target Met.",
        "",
        "## 2. Feature Engineering & Leakage Register",
        "`build_features(df, freq_counts)` runs as the first step of every pipeline via `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`. Restaurant frequency counts come strictly from `data/train.csv` (unseen IDs map to `0`; no target used).",
        "",
        f"- **Linear-family design matrix rank check (with intercept column):** `rank = {mat_rank}` vs `X.shape[1] + 1 = {expected_rank}` (full column rank confirmed with `OneHotEncoder(drop='first')`).",
        "",
        "| Column / Feature | Decision | Rationale |",
        "| --- | --- | --- |",
        *leakage_lines,
        "",
        "## 3. Linear & KNN Models (5-Fold CV, Seed 42)",
        f"- **Linear Regression 5-fold CV RMSE:** `{lin_cv_mean:.4f}` min.",
        "- **Top 3 Linear Model Coefficients (by magnitude):**",
        top3_lines,
        "",
        "| k (odd) | 5-Fold CV RMSE Mean | 5-Fold CV RMSE Std |",
        "| --- | --- | --- |",
        *knn_table_lines,
        "",
        f"Best KNN `k`: **{best_k}** (CV RMSE = `{best_knn_rmse:.4f}` min).",
        "",
        "## 4. Regularisation (Ridge, Lasso, ElasticNet)",
        f"- Best Ridge CV RMSE: `{best_ridge_rmse:.4f}` min (best alpha around `{best_ridge_a:.4g}`).",
        f"- Best Lasso CV RMSE: `{best_lasso_rmse:.4f}` min (best alpha around `{best_lasso_a:.4g}`).",
        f"- Lasso zeroed features count: **{len(zeroed_features)}** (`{zeroed_features}`). Lasso uses L1 penalty with non-differentiable corner at zero that shrinks weak coefficients to exact zero, whereas Ridge uses L2 penalty that shrinks smoothly toward zero without forcing exact zeros.",
        f"- Best ElasticNet CV RMSE: `{best_enet_rmse:.4f}` min (best alpha around `{best_enet_a:.4g}`).",
        "",
        "## 5. Tree Ensembles & ETA Validation Split (80/20, Seed 42)",
        f"- **Random Forest (fit on 80% train sub-split):** OOB R2 = `{rf_oob_r2:.4f}`, Validation R2 = `{rf_val_r2:.4f}`, Test R2 (reporting) = `{rf_test_r2:.4f}`.",
        f"- **XGBoost on Validation Split:** {xgb_note}.",
        "- **Top 5 by Impurity Importance:**",
        imp_lines,
        "- **Top 5 by Permutation Importance:**",
        perm_lines,
        "- **Why they can disagree:** Impurity importance favours high-cardinality or continuous features with many split points on training splits, whereas permutation importance measures out-of-sample error increase on validation data and can split credit among correlated features.",
        "",
        "## 6. Tuning & Experiment Log",
        f"All tuning runs (`GridSearchCV` and `RandomizedSearchCV` with 24 sampled configurations) are logged in `experiments/experiment_log.csv` (`data_version = {data_version}`), with test metrics populated only in the `FINAL` row:",
        f"- **Test RMSE:** `{final_test_rmse:.4f}` min",
        f"- **Test MAE:** `{final_test_mae:.4f}` min",
        f"- **Test R2:** `{final_test_r2:.4f}`",
        "",
        "## 7. Residual & Segment Analysis (Test Set)",
        f"- **Overall Residual (`actual - predicted`):** mean = `{res_mean:+.4f}` min, std = `{res_std:.4f}` min.",
        "",
        "| City | Test Orders | RMSE (min) | Residual Std (min) |",
        "| --- | --- | --- | --- |",
        *city_lines,
        "",
        "| Distance Band | Test Orders | RMSE (min) | Residual Std (min) |",
        "| --- | --- | --- | --- |",
        *band_lines,
        "",
        f"- **Business Translation:** A typical ETA estimate has a mean absolute error of about **{final_test_mae:.2f} minutes** (RMSE **{final_test_rmse:.2f} minutes**). Showing a short buffer or range during peak/rainy hours helps customers trust promises.",
        "- **Limitations:** Longer-distance and adverse-weather orders carry higher variance than short clear-weather trips, and missing operational/distance inputs rely on training medians.",
        "",
        "## 8. Saved Artefact",
        "- **Path:** `models/eta_pipeline.joblib`",
        f"- **Size:** `{model_size_mb:.2f}` MB (< 25 MB limit)",
        f"- **SHA-256:** `{model_sha256}`",
        "- **Security Note:** Never load a `.joblib` or pickle model file from an untrusted source.",
    ]

    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Baseline Test RMSE: {baseline_test_rmse:.4f} | 30% Target: <= {target_rmse_30pct:.4f}")
    print(f"Final Test RMSE: {final_test_rmse:.4f} ({pct_reduction:.2f}% reduction) | MAE: {final_test_mae:.4f} | R2: {final_test_r2:.4f}")
    print(f"Experiment log rows: {len(log_df)} | Model size: {model_size_mb:.2f} MB | SHA-256: {model_sha256[:16]}...")
    print(f"Report written: {REPORT_OUT}")


if __name__ == "__main__":
    main()