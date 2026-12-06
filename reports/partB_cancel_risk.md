# Part B — Stage 2: Cancellation-Risk Classifier Report

## 1. Framing & Imbalance Diagnostics
- **Positive Class:** `cancelled == 1` (order cancelled before completion).
- **Training Set Counts:** `cancelled=1`: **626**, `cancelled=0`: **8942** (positive rate = `0.0654`).
- **Test Set Counts:** `cancelled=1`: **157**, `cancelled=0`: **2235**.
- **Never-Cancelled Dummy Accuracy (Test):** `0.9344`.
- **No-Skill Precision-Recall AUC (Train Positive Rate):** `0.0654`.
- **Why Accuracy/ROC-AUC Mislead & Why PR-AUC Is Preferred:** With ~6.5% cancellations, predicting zero for every order gives ~93.5% accuracy while missing all cancellations, and ROC-AUC can look optimistic because true negatives dominate. Precision-Recall AUC focuses directly on positive-class precision and recall where business intervention matters most.

## 2. Leakage Audit
- **Leakage Demonstration (plain LogisticRegression with `refund_issued` and `delivery_time_min` on test set):** Test ROC-AUC = **0.9975**.
- Both `refund_issued` and `delivery_time_min` are post-order or outcome-dependent columns unavailable at order creation time, so both are removed from all modelling and evaluation steps below.

| Column | Decision | Rationale |
| --- | --- | --- |
| `order_id` | Excluded | Row identifier with no predictive signal; keeping it risks memorisation/overfitting. |
| `cancelled` | Excluded | Separate target for Part B Stage 2; not an input feature for ETA regression. |
| `refund_issued` | Excluded | Post-outcome column recorded after order completion/cancellation (target leakage). |
| `delivery_time_min` | Target | Regression target variable; never included in input features. |
| `prep_time_min` | Kept (operational estimate) | Treated as a known kitchen prep estimate at order/dispatch time; imputed from train median when missing. |
| `rider_load` | Kept (operational estimate) | Treated as active rider load snapshot available at assignment/ETA time; imputed from train median when missing. |
| `refund_issued` | Excluded (Leaky) | Post-outcome field set after cancellation/delivery; causes severe target leakage. |
| `delivery_time_min` | Excluded (Leaky) | Actual delivery duration is only observed after delivery completes, not at order creation time. |

## 3. Logistic Regression (Default vs Class-Weighted)
- **Default LogisticRegression (threshold 0.50, Test Set):** Confusion Matrix `[TN, FP, FN, TP]` = `[2228, 7, 144, 13]`, Precision = `0.6500` (hand-checked `0.6500`), Recall = `0.0828` (hand-checked `0.0828`), F1 = `0.1469` (hand-checked `0.1469`).

| Test Row | Predicted Prob | Class Pred (@0.5) | Prob Minus Class |
| --- | --- | --- | --- |
| 0 | `0.0195` | `0` | `+0.0195` |
| 1 | `0.2047` | `0` | `+0.2047` |
| 2 | `0.0116` | `0` | `+0.0116` |
| 3 | `0.0072` | `0` | `+0.0072` |
| 4 | `0.5317` | `1` | `-0.4683` |

- **Class-Weighted LogisticRegression (`class_weight='balanced'`, threshold 0.50, Test Set):** Confusion Matrix `[TN, FP, FN, TP]` = `[1656, 579, 42, 115]`, Precision = `0.1657`, Recall = `0.7325`, F1 = `0.2703`.

## 4. Stratified 5-Fold Cross-Validation Comparison (Seed 42)
| Approach | Pipeline / Estimator | Prec Mean | Rec Mean | F1 Mean | PR-AUC Mean | PR-AUC Std | ROC-AUC Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LR_Default | LogisticRegression(default) | 0.5052 | 0.0495 | 0.0896 | 0.2632 | 0.0391 | 0.7795 |
| LR_Balanced | LogisticRegression(class_weight='balanced') | 0.1526 | 0.6854 | 0.2495 | 0.2496 | 0.0331 | 0.7769 |
| LR_SMOTE_Fallback | LogisticRegression(class_weight='balanced', imblearn fallback) | 0.1526 | 0.6854 | 0.2495 | 0.2496 | 0.0331 | 0.7769 |
| RF_Balanced | RandomForestClassifier(class_weight='balanced') | 0.2205 | 0.4154 | 0.2875 | 0.2441 | 0.0418 | 0.7672 |
| RF_Fallback_XGB | RandomForestClassifier(balanced, xgboost fallback) | 0.2763 | 0.2700 | 0.2723 | 0.2243 | 0.0261 | 0.7567 |

- **Selected Model by Mean CV PR-AUC:** **LR_Default** (PR-AUC mean = `0.2632`, std = `0.0391`).
- **Near-Tie Check:** Second-best is `LR_Balanced` (`0.2496`); difference is `0.0136` vs fold std `0.0391` (near-tie observed, still selected strictly by highest mean CV PR-AUC).

## 5. Interpretable Decision Tree & Pruning
- **Root Gini Impurity Verification:** Manual `1 - sum(p^2)` = `0.12229161` vs scikit-learn root impurity = `0.12229161` (exact match within `1e-9`).
- **Unpruned Decision Tree:** Train PR-AUC = `1.0000`, Test PR-AUC = `0.0766`, Train-Test Gap = `+0.9234`.
- **Pruned Decision Tree (`max_depth=4, min_samples_leaf=25`):** Train PR-AUC = `0.2136`, Test PR-AUC = `0.2102`, Train-Test Gap = `+0.0034`.

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.27
|   |   |   |--- cat__rest_cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__rest_cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0
```

## 6. Cost-Optimal Threshold Tuning
- **Chosen Threshold (from Training Out-of-Fold Probabilities):** **`0.13`** (OOF expected cost = `INR 5693.98` per 1,000 orders; FN = INR 120, FP = INR 15). Saved to `models/cancel_threshold.json`.

| Threshold (Test Set) | Cost (INR / 1,000 orders) | Recall | Precision | Confusion Matrix `[TN, FP, FN, TP]` |
| --- | --- | --- | --- | --- |
| Chosen `0.13` | `INR 5311.45` | `0.5096` | `0.2572` | `[2004, 231, 77, 80]` |
| Default `0.50` | `INR 7267.98` | `0.0828` | `0.6500` | `[2228, 7, 144, 13]` |

## 7. SHAP Explanations
- SHAP explanation note: No module named 'shap'

## 8. Saved Artefact
- **Pipeline Path:** `models/cancel_pipeline.joblib` (`0.00` MB < 25 MB limit, `data_version = 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`), starting with `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`.
- **Threshold Path:** `models/cancel_threshold.json`.
