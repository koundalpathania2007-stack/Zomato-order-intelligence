from __future__ import annotations

import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from src.features import (
    CATEGORICAL_BASE_COLS,
    LEAKAGE_REGISTER,
    NUMERIC_BASE_COLS,
    build_features,
    compute_restaurant_freq,
)

SEED = 42
TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
MODEL_OUT = Path("models/cancel_pipeline.joblib")
THRESH_OUT = Path("models/cancel_threshold.json")
REPORT_OUT = Path("reports/partB_cancel_risk.md")

COST_FN = 120.0
COST_FP = 15.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_preprocessor(drop_first: bool = True) -> ColumnTransformer:
    ohe_kwargs: dict = {"handle_unknown": "ignore"}
    if drop_first:
        ohe_kwargs["drop"] = "first"
    try:
        ohe = OneHotEncoder(sparse_output=False, **ohe_kwargs)
    except TypeError:
        ohe = OneHotEncoder(sparse=False, **ohe_kwargs)

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", ohe),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_BASE_COLS),
            ("cat", cat_pipe, CATEGORICAL_BASE_COLS),
        ],
        remainder="drop",
    )


def make_cancel_pipeline(freq_counts: dict[int, int], estimator, drop_first: bool = True) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", make_preprocessor(drop_first=drop_first)),
            ("clf", estimator),
        ]
    )


def cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = COST_FN * float(fn) + COST_FP * float(fp)
    return (total_cost / max(len(y_true), 1)) * 1000.0


def get_feature_names_after_feat(feat_step, prep_step, sample_df: pd.DataFrame) -> list[str]:
    built = feat_step.transform(sample_df)
    try:
        return list(prep_step.get_feature_names_out())
    except Exception:
        arr = prep_step.transform(built)
        return [f"f_{i}" for i in range(arr.shape[1])]


def main() -> None:
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    data_version = sha256_file(TRAIN_PATH)

    y_train = train_df["cancelled"].to_numpy(dtype=int)
    y_test = test_df["cancelled"].to_numpy(dtype=int)

    n_tr_pos, n_tr_neg = int((y_train == 1).sum()), int((y_train == 0).sum())
    n_te_pos, n_te_neg = int((y_test == 1).sum()), int((y_test == 0).sum())
    dummy_acc = float((y_test == 0).mean())
    no_skill_pr_auc = float(y_train.mean())

    leak_cols = ["refund_issued", "delivery_time_min"]
    leak_imp = SimpleImputer(strategy="median")
    leak_clf = LogisticRegression(max_iter=1000, random_state=SEED)
    leak_clf.fit(leak_imp.fit_transform(train_df[leak_cols]), y_train)
    leak_test_proba = leak_clf.predict_proba(leak_imp.transform(test_df[leak_cols]))[:, 1]
    leak_test_roc_auc = float(roc_auc_score(y_test, leak_test_proba))

    freq_counts = compute_restaurant_freq(train_df)

    lr_def_pipe = make_cancel_pipeline(
        freq_counts,
        LogisticRegression(max_iter=1000, random_state=SEED),
        drop_first=True,
    ).fit(train_df, y_train)
    proba_te_def = lr_def_pipe.predict_proba(test_df)[:, 1]
    pred_te_def = (proba_te_def >= 0.5).astype(int)

    tn_d, fp_d, fn_d, tp_d = confusion_matrix(y_test, pred_te_def, labels=[0, 1]).ravel()
    hand_prec = tp_d / (tp_d + fp_d) if (tp_d + fp_d) > 0 else 0.0
    hand_rec = tp_d / (tp_d + fn_d) if (tp_d + fn_d) > 0 else 0.0
    hand_f1 = (2 * hand_prec * hand_rec / (hand_prec + hand_rec)) if (hand_prec + hand_rec) > 0 else 0.0

    lib_prec = float(precision_score(y_test, pred_te_def, zero_division=0))
    lib_rec = float(recall_score(y_test, pred_te_def, zero_division=0))
    lib_f1 = float(f1_score(y_test, pred_te_def, zero_division=0))
    assert np.isclose(hand_prec, lib_prec, atol=1e-9)
    assert np.isclose(hand_rec, lib_rec, atol=1e-9)
    assert np.isclose(hand_f1, lib_f1, atol=1e-9)

    sample5_rows = [
        f"| {i} | `{proba_te_def[i]:.4f}` | `{int(pred_te_def[i])}` | `{(proba_te_def[i] - pred_te_def[i]):+.4f}` |"
        for i in range(5)
    ]

    lr_bal_pipe = make_cancel_pipeline(
        freq_counts,
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        drop_first=True,
    ).fit(train_df, y_train)
    proba_te_bal = lr_bal_pipe.predict_proba(test_df)[:, 1]
    pred_te_bal = (proba_te_bal >= 0.5).astype(int)
    bal_prec = float(precision_score(y_test, pred_te_bal, zero_division=0))
    bal_rec = float(recall_score(y_test, pred_te_bal, zero_division=0))
    bal_f1 = float(f1_score(y_test, pred_te_bal, zero_division=0))
    bal_cm = confusion_matrix(y_test, pred_te_bal, labels=[0, 1]).ravel()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    neg_pos_ratio = float(n_tr_neg / max(n_tr_pos, 1))

    has_imblearn = False
    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        has_imblearn = True
    except Exception:
        has_imblearn = False

    specs: list[tuple[str, str, object]] = [
        (
            "LR_Default",
            "LogisticRegression(default)",
            make_cancel_pipeline(freq_counts, LogisticRegression(max_iter=1000, random_state=SEED), drop_first=True),
        ),
        (
            "LR_Balanced",
            "LogisticRegression(class_weight='balanced')",
            make_cancel_pipeline(freq_counts, LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED), drop_first=True),
        ),
    ]

    if has_imblearn:
        smote_est = ImbPipeline(
            steps=[
                ("smote", SMOTE(random_state=SEED)),
                ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]
        )
        specs.append(
            (
                "LR_SMOTE",
                "imblearn Pipeline(SMOTE + LogisticRegression)",
                make_cancel_pipeline(freq_counts, smote_est, drop_first=True),
            )
        )
    else:
        specs.append(
            (
                "LR_SMOTE_Fallback",
                "LogisticRegression(class_weight='balanced', imblearn fallback)",
                make_cancel_pipeline(freq_counts, LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED), drop_first=True),
            )
        )

    specs.append(
        (
            "RF_Balanced",
            "RandomForestClassifier(class_weight='balanced')",
            make_cancel_pipeline(
                freq_counts,
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=12,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=SEED,
                ),
                drop_first=False,
            ),
        )
    )

    try:
        import xgboost as xgb
        xgb_clf = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=neg_pos_ratio,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
        )
        specs.append(
            (
                "XGB_ScalePosWeight",
                f"XGBClassifier(scale_pos_weight={neg_pos_ratio:.2f})",
                make_cancel_pipeline(freq_counts, xgb_clf, drop_first=False),
            )
        )
    except Exception:
        specs.append(
            (
                "RF_Fallback_XGB",
                "RandomForestClassifier(balanced, xgboost fallback)",
                make_cancel_pipeline(
                    freq_counts,
                    RandomForestClassifier(n_estimators=150, max_depth=12, class_weight="balanced", n_jobs=-1, random_state=SEED),
                    drop_first=False,
                ),
            )
        )

    cv_summary = []
    for code, desc, pipe_template in specs:
        fold_precs, fold_recs, fold_f1s, fold_pr_aucs, fold_roc_aucs = [], [], [], [], []
        oof_probs = np.zeros(len(train_df), dtype=float)
        for tr_idx, va_idx in skf.split(train_df, y_train):
            m = clone(pipe_template)
            m.fit(train_df.iloc[tr_idx], y_train[tr_idx])
            p_va = m.predict_proba(train_df.iloc[va_idx])[:, 1]
            oof_probs[va_idx] = p_va
            pred_va = (p_va >= 0.5).astype(int)
            fold_precs.append(precision_score(y_train[va_idx], pred_va, zero_division=0))
            fold_recs.append(recall_score(y_train[va_idx], pred_va, zero_division=0))
            fold_f1s.append(f1_score(y_train[va_idx], pred_va, zero_division=0))
            fold_pr_aucs.append(average_precision_score(y_train[va_idx], p_va))
            fold_roc_aucs.append(roc_auc_score(y_train[va_idx], p_va))
        cv_summary.append(
            {
                "code": code,
                "desc": desc,
                "pipe_template": pipe_template,
                "oof_probs": oof_probs,
                "prec_mean": float(np.mean(fold_precs)),
                "rec_mean": float(np.mean(fold_recs)),
                "f1_mean": float(np.mean(fold_f1s)),
                "pr_auc_mean": float(np.mean(fold_pr_aucs)),
                "pr_auc_std": float(np.std(fold_pr_aucs, ddof=1)),
                "roc_auc_mean": float(np.mean(fold_roc_aucs)),
            }
        )

    cv_sorted = sorted(cv_summary, key=lambda r: r["pr_auc_mean"], reverse=True)
    best_approach = cv_sorted[0]
    second_approach = cv_sorted[1]
    near_tie = abs(best_approach["pr_auc_mean"] - second_approach["pr_auc_mean"]) < best_approach["pr_auc_std"]

    feat_only_pipe = FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)
    prep_tree = make_preprocessor(drop_first=False)
    X_tr_tree = prep_tree.fit_transform(feat_only_pipe.transform(train_df))
    X_te_tree = prep_tree.transform(feat_only_pipe.transform(test_df))
    tree_feat_names = get_feature_names_after_feat(feat_only_pipe, prep_tree, train_df)

    dt_full = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(X_tr_tree, y_train)
    dt_full_tr_pr = float(average_precision_score(y_train, dt_full.predict_proba(X_tr_tree)[:, 1]))
    dt_full_te_pr = float(average_precision_score(y_test, dt_full.predict_proba(X_te_tree)[:, 1]))

    p1 = float(np.mean(y_train == 1))
    p0 = float(np.mean(y_train == 0))
    manual_root_gini = 1.0 - (p0 ** 2 + p1 ** 2)
    lib_root_gini = float(dt_full.tree_.impurity[0])
    assert abs(manual_root_gini - lib_root_gini) < 1e-9

    dt_pruned = DecisionTreeClassifier(
        criterion="gini", max_depth=4, min_samples_leaf=25, random_state=SEED
    ).fit(X_tr_tree, y_train)
    dt_pruned_tr_pr = float(average_precision_score(y_train, dt_pruned.predict_proba(X_tr_tree)[:, 1]))
    dt_pruned_te_pr = float(average_precision_score(y_test, dt_pruned.predict_proba(X_te_tree)[:, 1]))
    pruned_rules_txt = export_text(dt_pruned, feature_names=tree_feat_names, max_depth=4)

    oof_best_probs = best_approach["oof_probs"]
    thresholds = np.round(np.arange(0.05, 0.9501, 0.01), 4)
    best_thresh = 0.50
    best_oof_cost = float("inf")
    for th in thresholds:
        c_val = cost_per_1000(y_train, (oof_best_probs >= th).astype(int))
        if c_val < best_oof_cost - 1e-12:
            best_oof_cost = c_val
            best_thresh = float(th)

    THRESH_OUT.write_text(
        json.dumps(
            {
                "chosen_model": best_approach["code"],
                "threshold": round(best_thresh, 4),
                "oof_cost_inr_per_1000": round(best_oof_cost, 2),
                "cost_fn_inr": COST_FN,
                "cost_fp_inr": COST_FP,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    final_pipe = clone(best_approach["pipe_template"]).fit(train_df, y_train)
    joblib.dump(final_pipe, MODEL_OUT, compress=3)
    model_size_mb = MODEL_OUT.stat().st_size / (1024 * 1024)
    assert model_size_mb < 25.0

    test_probs = final_pipe.predict_proba(test_df)[:, 1]
    pred_te_opt = (test_probs >= best_thresh).astype(int)
    pred_te_050 = (test_probs >= 0.50).astype(int)

    cost_te_opt = cost_per_1000(y_test, pred_te_opt)
    rec_te_opt = float(recall_score(y_test, pred_te_opt, zero_division=0))
    prec_te_opt = float(precision_score(y_test, pred_te_opt, zero_division=0))
    cm_te_opt = confusion_matrix(y_test, pred_te_opt, labels=[0, 1]).ravel()

    cost_te_050 = cost_per_1000(y_test, pred_te_050)
    rec_te_050 = float(recall_score(y_test, pred_te_050, zero_division=0))
    prec_te_050 = float(precision_score(y_test, pred_te_050, zero_division=0))
    cm_te_050 = confusion_matrix(y_test, pred_te_050, labels=[0, 1]).ravel()

    shap_section_lines = []
    try:
        import shap
        import xgboost as xgb

        xgb_pipe = make_cancel_pipeline(
            freq_counts,
            xgb.XGBClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=neg_pos_ratio,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=-1,
            ),
            drop_first=False,
        ).fit(train_df, y_train)

        f_step = xgb_pipe.named_steps["features"]
        p_step = xgb_pipe.named_steps["preprocess"]
        c_step = xgb_pipe.named_steps["clf"]

        X_te_xgb = p_step.transform(f_step.transform(test_df))
        X_te_xgb_dense = X_te_xgb.toarray() if hasattr(X_te_xgb, "toarray") else np.asarray(X_te_xgb)
        xgb_feat_names = get_feature_names_after_feat(f_step, p_step, test_df)

        explainer = shap.TreeExplainer(c_step)
        shap_vals = explainer.shap_values(X_te_xgb_dense)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
        shap_vals = np.asarray(shap_vals, dtype=float)

        base_val = explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = float(np.asarray(base_val).reshape(-1)[-1])
        else:
            base_val = float(base_val)

        raw_margins = c_step.get_booster().predict(xgb.DMatrix(X_te_xgb_dense), output_margin=True)
        raw_margins = np.asarray(raw_margins, dtype=float).reshape(-1)

        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
        top5_shap_idx = np.argsort(mean_abs_shap)[::-1][:5]
        shap_section_lines.append("### Top 5 Features by Mean |SHAP|")
        shap_section_lines.append("| Feature | Mean |SHAP| |")
        shap_section_lines.append("| --- | --- |")
        for idx_s in top5_shap_idx:
            shap_section_lines.append(f"| `{xgb_feat_names[idx_s]}` | {mean_abs_shap[idx_s]:.4f} |")

        order_probs_for_pick = c_step.predict_proba(X_te_xgb_dense)[:, 1]
        sorted_indices = np.argsort(order_probs_for_pick)
        chosen_three = [
            ("Highest Risk", int(sorted_indices[-1])),
            ("Near Median Risk", int(sorted_indices[len(sorted_indices) // 2])),
            ("Lowest Risk", int(sorted_indices[0])),
        ]

        shap_section_lines.append("")
        shap_section_lines.append("### Three Test Orders Explanation & Additivity Check")
        for label_o, row_i in chosen_three:
            sv_row = shap_vals[row_i]
            lhs_margin = base_val + float(np.sum(sv_row))
            rhs_margin = float(raw_margins[row_i])
            assert abs(lhs_margin - rhs_margin) < 1e-4
            top3_o = np.argsort(np.abs(sv_row))[::-1][:3]
            contrib_str = ", ".join([f"`{xgb_feat_names[j]}` ({sv_row[j]:+.4f})" for j in top3_o])
            prob_o = float(order_probs_for_pick[row_i])
            shap_section_lines.append(
                f"- **{label_o} (Test Row {row_i}, P(cancel)={prob_o:.3f}):** Base `{base_val:+.4f}`, Top 3 contributions: {contrib_str}; Additivity check `{lhs_margin:+.4f}` vs raw margin `{rhs_margin:+.4f}` (PASSED). Operations view: estimated cancellation risk is `{prob_o:.1%}`, driven primarily by {contrib_str}."
            )
    except Exception as exc:
        shap_section_lines.append(f"- SHAP explanation note: {exc}")

    cv_table_lines = [
        f"| {r['code']} | {r['desc']} | {r['prec_mean']:.4f} | {r['rec_mean']:.4f} | {r['f1_mean']:.4f} | {r['pr_auc_mean']:.4f} | {r['pr_auc_std']:.4f} | {r['roc_auc_mean']:.4f} |"
        for r in cv_summary
    ]
    leak_table_lines = [
        f"| `{row['column']}` | {row['status']} | {row['reason']} |"
        for row in LEAKAGE_REGISTER
    ] + [
        "| `refund_issued` | Excluded (Leaky) | Post-outcome field set after cancellation/delivery; causes severe target leakage. |",
        "| `delivery_time_min` | Excluded (Leaky) | Actual delivery duration is only observed after delivery completes, not at order creation time. |",
    ]

    gap_unpruned = dt_full_tr_pr - dt_full_te_pr
    gap_pruned = dt_pruned_tr_pr - dt_pruned_te_pr

    lines = [
        "# Part B — Stage 2: Cancellation-Risk Classifier Report",
        "",
        "## 1. Framing & Imbalance Diagnostics",
        "- **Positive Class:** `cancelled == 1` (order cancelled before completion).",
        f"- **Training Set Counts:** `cancelled=1`: **{n_tr_pos}**, `cancelled=0`: **{n_tr_neg}** (positive rate = `{no_skill_pr_auc:.4f}`).",
        f"- **Test Set Counts:** `cancelled=1`: **{n_te_pos}**, `cancelled=0`: **{n_te_neg}**.",
        f"- **Never-Cancelled Dummy Accuracy (Test):** `{dummy_acc:.4f}`.",
        f"- **No-Skill Precision-Recall AUC (Train Positive Rate):** `{no_skill_pr_auc:.4f}`.",
        "- **Why Accuracy/ROC-AUC Mislead & Why PR-AUC Is Preferred:** With ~6.5% cancellations, predicting zero for every order gives ~93.5% accuracy while missing all cancellations, and ROC-AUC can look optimistic because true negatives dominate. Precision-Recall AUC focuses directly on positive-class precision and recall where business intervention matters most.",
        "",
        "## 2. Leakage Audit",
        f"- **Leakage Demonstration (plain LogisticRegression with `refund_issued` and `delivery_time_min` on test set):** Test ROC-AUC = **{leak_test_roc_auc:.4f}**.",
        "- Both `refund_issued` and `delivery_time_min` are post-order or outcome-dependent columns unavailable at order creation time, so both are removed from all modelling and evaluation steps below.",
        "",
        "| Column | Decision | Rationale |",
        "| --- | --- | --- |",
        *leak_table_lines,
        "",
        "## 3. Logistic Regression (Default vs Class-Weighted)",
        f"- **Default LogisticRegression (threshold 0.50, Test Set):** Confusion Matrix `[TN, FP, FN, TP]` = `[{tn_d}, {fp_d}, {fn_d}, {tp_d}]`, Precision = `{lib_prec:.4f}` (hand-checked `{hand_prec:.4f}`), Recall = `{lib_rec:.4f}` (hand-checked `{hand_rec:.4f}`), F1 = `{lib_f1:.4f}` (hand-checked `{hand_f1:.4f}`).",
        "",
        "| Test Row | Predicted Prob | Class Pred (@0.5) | Prob Minus Class |",
        "| --- | --- | --- | --- |",
        *sample5_rows,
        "",
        f"- **Class-Weighted LogisticRegression (`class_weight='balanced'`, threshold 0.50, Test Set):** Confusion Matrix `[TN, FP, FN, TP]` = `[{bal_cm[0]}, {bal_cm[1]}, {bal_cm[2]}, {bal_cm[3]}]`, Precision = `{bal_prec:.4f}`, Recall = `{bal_rec:.4f}`, F1 = `{bal_f1:.4f}`.",
        "",
        "## 4. Stratified 5-Fold Cross-Validation Comparison (Seed 42)",
        "| Approach | Pipeline / Estimator | Prec Mean | Rec Mean | F1 Mean | PR-AUC Mean | PR-AUC Std | ROC-AUC Mean |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *cv_table_lines,
        "",
        f"- **Selected Model by Mean CV PR-AUC:** **{best_approach['code']}** (PR-AUC mean = `{best_approach['pr_auc_mean']:.4f}`, std = `{best_approach['pr_auc_std']:.4f}`).",
        f"- **Near-Tie Check:** Second-best is `{second_approach['code']}` (`{second_approach['pr_auc_mean']:.4f}`); difference is `{abs(best_approach['pr_auc_mean'] - second_approach['pr_auc_mean']):.4f}` vs fold std `{best_approach['pr_auc_std']:.4f}` ({'near-tie observed, still selected strictly by highest mean CV PR-AUC' if near_tie else 'clear separation'}).",
        "",
        "## 5. Interpretable Decision Tree & Pruning",
        f"- **Root Gini Impurity Verification:** Manual `1 - sum(p^2)` = `{manual_root_gini:.8f}` vs scikit-learn root impurity = `{lib_root_gini:.8f}` (exact match within `1e-9`).",
        f"- **Unpruned Decision Tree:** Train PR-AUC = `{dt_full_tr_pr:.4f}`, Test PR-AUC = `{dt_full_te_pr:.4f}`, Train-Test Gap = `{gap_unpruned:+.4f}`.",
        f"- **Pruned Decision Tree (`max_depth=4, min_samples_leaf=25`):** Train PR-AUC = `{dt_pruned_tr_pr:.4f}`, Test PR-AUC = `{dt_pruned_te_pr:.4f}`, Train-Test Gap = `{gap_pruned:+.4f}`.",
        "",
        "```text",
        pruned_rules_txt.strip(),
        "```",
        "",
        "## 6. Cost-Optimal Threshold Tuning",
        f"- **Chosen Threshold (from Training Out-of-Fold Probabilities):** **`{best_thresh:.2f}`** (OOF expected cost = `INR {best_oof_cost:.2f}` per 1,000 orders; FN = INR 120, FP = INR 15). Saved to `models/cancel_threshold.json`.",
        "",
        "| Threshold (Test Set) | Cost (INR / 1,000 orders) | Recall | Precision | Confusion Matrix `[TN, FP, FN, TP]` |",
        "| --- | --- | --- | --- | --- |",
        f"| Chosen `{best_thresh:.2f}` | `INR {cost_te_opt:.2f}` | `{rec_te_opt:.4f}` | `{prec_te_opt:.4f}` | `[{cm_te_opt[0]}, {cm_te_opt[1]}, {cm_te_opt[2]}, {cm_te_opt[3]}]` |",
        f"| Default `0.50` | `INR {cost_te_050:.2f}` | `{rec_te_050:.4f}` | `{prec_te_050:.4f}` | `[{cm_te_050[0]}, {cm_te_050[1]}, {cm_te_050[2]}, {cm_te_050[3]}]` |",
        "",
        "## 7. SHAP Explanations",
        *shap_section_lines,
        "",
        "## 8. Saved Artefact",
        f"- **Pipeline Path:** `models/cancel_pipeline.joblib` (`{model_size_mb:.2f}` MB < 25 MB limit, `data_version = {data_version}`), starting with `FunctionTransformer(build_features, kw_args={{'freq_counts': freq_counts}})`.",
        "- **Threshold Path:** `models/cancel_threshold.json`.",
    ]

    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Dummy Acc: {dummy_acc:.4f} | No-Skill PR-AUC: {no_skill_pr_auc:.4f} | Leak ROC-AUC: {leak_test_roc_auc:.4f}")
    print(f"Best 5-Fold CV Model: {best_approach['code']} (PR-AUC: {best_approach['pr_auc_mean']:.4f} +/- {best_approach['pr_auc_std']:.4f})")
    print(f"Chosen Threshold: {best_thresh:.2f} | Test Cost @ Chosen: INR {cost_te_opt:.2f}/1k vs @ 0.50: INR {cost_te_050:.2f}/1k")
    print(f"Saved model size: {model_size_mb:.2f} MB | Report written: {REPORT_OUT}")


if __name__ == "__main__":
    main()
