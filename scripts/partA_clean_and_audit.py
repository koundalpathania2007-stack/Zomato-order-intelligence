import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (
    clean_orders,
    count_missing_cells,
    flag_outliers,
    impute_train_test,
    load_raw_orders,
    validate_cleaned_orders,
)

SEED = 42


def md_table(headers, rows):
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def main():
    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("data").mkdir(parents=True, exist_ok=True)

    # Tasks 2 & 3: Load raw, count defects, clean, assert
    raw_df = load_raw_orders("data/orders.csv")
    n_exact_dups = int(raw_df.duplicated().sum())
    dedup = raw_df.drop_duplicates(keep="first")
    n_weather_na = int((dedup["weather"].astype(str).str.strip() == "NA").sum())
    n_empty_num = int(dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
    n_dmy_dates = int(dedup["order_ts"].astype(str).str.contains("/", regex=False).sum())
    n_inr_str = int(dedup["order_value_inr"].astype(str).str.contains("INR", regex=False).sum())
    clean_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
    n_dirty_city = int((~dedup["city"].astype(str).isin(clean_cities)).sum())
    n_zero_items = int((pd.to_numeric(dedup["items"], errors="coerce") == 0).sum())
    n_neg_dist = int((pd.to_numeric(dedup["distance_km"], errors="coerce") < 0).sum())

    cleaned_df, audit_log = clean_orders(raw_df)
    validate_cleaned_orders(cleaned_df)
    print(f"Cleaned row count: {len(cleaned_df)}")

    # Task 4: Stratified 80/20 split (seed=42), outlier flags, train-only imputation
    train_raw, test_raw = train_test_split(
        cleaned_df, test_size=0.20, random_state=SEED, stratify=cleaned_df["cancelled"]
    )
    train_raw = train_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)

    train_f, test_f, out_stats = flag_outliers(train_raw, test_raw)
    train_f.to_csv("data/train.csv", index=False)
    test_f.to_csv("data/test.csv", index=False)

    audit_log.append({
        "step": "Task 4a: Stratified Split (80/20, seed=42) & IQR Outlier Flagging",
        "rows": f"{len(train_f)} train / {len(test_f)} test",
        "missing_cells": f"{count_missing_cells(train_f)} train / {count_missing_cells(test_f)} test",
        "notes": (
            f"Train-only fences [{out_stats['lower_fence']:.2f}, {out_stats['upper_fence']:.2f}]; "
            f"flagged {out_stats['train_flagged']} train, {out_stats['test_flagged']} test (rows kept)"
        ),
    })

    train_imp, test_imp, imp_stats = impute_train_test(train_f, test_f)
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)

    audit_log.append({
        "step": "Task 4b: Train-Only Imputation (Medians & Weather Mode)",
        "rows": f"{len(train_imp)} train / {len(test_imp)} test",
        "missing_cells": "0 train / 0 test",
        "notes": (
            f"Medians: dist={imp_stats['medians']['distance_km']:.2f}, "
            f"prep={imp_stats['medians']['prep_time_min']:.2f}, "
            f"load={imp_stats['medians']['rider_load']:.2f}; weather='{imp_stats['weather_mode']}'"
        ),
    })
    print(f"Split saved -> train: {len(train_imp)}, test: {len(test_imp)}")

    # Task 5: Left-join imputed train with restaurants & customers
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv").drop(columns=["city"])
    merged = train_imp.merge(restaurants, on="restaurant_id", how="left", indicator="merge_restaurant")
    merged = merged.merge(customers, on="customer_id", how="left", indicator="merge_customer")
    assert (merged["merge_restaurant"] != "left_only").all(), "Unmatched restaurant_id!"
    assert (merged["merge_customer"] != "left_only").all(), "Unmatched customer_id!"

    pd_cw = (
        merged.groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .sort_values(["city", "weather"])
        .reset_index(drop=True)
    )
    pd_over60 = (
        merged.assign(over_60=(merged["delivery_time_min"] > 60).astype(float) * 100.0)
        .groupby("city", as_index=False)["over_60"]
        .mean()
        .sort_values("city")
        .reset_index(drop=True)
    )

    # Task 6: Vectorised NumPy verification (no Python loops over rows)
    cities = sorted(merged["city"].unique().tolist())
    weathers = sorted(merged["weather"].unique().tolist())
    dt_arr = merged["delivery_time_min"].to_numpy(dtype=float)
    city_arr = merged["city"].to_numpy()
    weather_arr = merged["weather"].to_numpy()

    city_mask = city_arr[None, :] == np.array(cities)[:, None]
    over60_mask = (dt_arr > 60.0)[None, :]
    np_pct_over60 = 100.0 * (city_mask & over60_mask).sum(axis=1) / city_mask.sum(axis=1)

    weather_mask = weather_arr[None, :] == np.array(weathers)[:, None]
    cw_mask = city_mask[:, None, :] & weather_mask[None, :, :]
    np_cw_mean = (cw_mask * dt_arr[None, None, :]).sum(axis=2) / cw_mask.sum(axis=2)

    pd_over60_vec = pd_over60.set_index("city").loc[cities, "over_60"].to_numpy()
    pd_cw_mat = pd_cw.pivot(index="city", columns="weather", values="mean_delivery_time_min").loc[cities, weathers].to_numpy()

    max_diff = max(
        float(np.max(np.abs(np_pct_over60 - pd_over60_vec))),
        float(np.max(np.abs(np_cw_mean - pd_cw_mat))),
    )
    assert max_diff < 1e-6, f"NumPy vs pandas mismatch: {max_diff}"
    print(f"NumPy vs pandas max abs diff: {max_diff:.2e} (< 1e-6 PASSED)")

    # Task 7: Exploratory Analysis (training set only)
    skew_dt_raw = float(train_imp["delivery_time_min"].skew())
    skew_dt_log = float(np.log1p(train_imp["delivery_time_min"]).skew())
    skew_val_raw = float(train_imp["order_value_inr"].skew())
    skew_val_log = float(np.log1p(train_imp["order_value_inr"]).skew())

    corr_cols = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr", "promo_used"]
    c_series = train_imp[corr_cols].corrwith(train_imp["delivery_time_min"])
    top3_corr = list(c_series.reindex(c_series.abs().sort_values(ascending=False).index).items())[:3]

    # Task 8: Hypothesis Tests (imputed training set only)
    alpha = 0.05
    clear_all = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"]
    rain_all = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"]
    w_clr, p_clr = stats.shapiro(clear_all.sample(500, random_state=SEED))
    w_rn, p_rn = stats.shapiro(rain_all.sample(500, random_state=SEED))
    both_normal = (p_clr > alpha) and (p_rn > alpha)

    if both_normal:
        t1_name, (t1_stat, t1_p) = "Independent two-sample t-test", stats.ttest_ind(clear_all, rain_all, equal_var=False)
        t1_just = f"Both Shapiro-Wilk p-values exceed {alpha} (clear p={p_clr:.4g}, rain p={p_rn:.4g}), supporting a parametric t-test."
        t2_name, (t2_stat, t2_p) = "One-way ANOVA", stats.f_oneway(*[train_imp.loc[train_imp["city"] == c, "delivery_time_min"] for c in cities])
    else:
        t1_name, (t1_stat, t1_p) = "Mann-Whitney U test", stats.mannwhitneyu(clear_all, rain_all, alternative="two-sided")
        t1_just = f"Shapiro-Wilk rejects normality at alpha={alpha} (clear W={w_clr:.4f}, p={p_clr:.4g}; rain W={w_rn:.4f}, p={p_rn:.4g}), so non-parametric Mann-Whitney U is used."
        t2_name, (t2_stat, t2_p) = "Kruskal-Wallis H test", stats.kruskal(*[train_imp.loc[train_imp["city"] == c, "delivery_time_min"] for c in cities])

    obs_ct = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2_stat, chi2_p, chi2_dof, exp_arr = stats.chi2_contingency(obs_ct)
    exp_ct = pd.DataFrame(exp_arr, index=obs_ct.index, columns=obs_ct.columns)

    n_tr = len(train_imp)
    mean_dt = float(train_imp["delivery_time_min"].mean())
    std_dt = float(train_imp["delivery_time_min"].std(ddof=1))
    ci_low = mean_dt - 1.96 * std_dt / np.sqrt(n_tr)
    ci_high = mean_dt + 1.96 * std_dt / np.sqrt(n_tr)
    print(f"Hypothesis tests done -> Test1 p={t1_p:.4e} | Test2 p={t2_p:.4e} | Chi2 p={chi2_p:.4e} | CI=[{ci_low:.2f}, {ci_high:.2f}]")

    # Build Markdown tables for reports/partA_data_audit.md
    t1_dec = "Reject H0: Rain significantly increases delivery time vs clear weather, so ETA estimates must incorporate weather buffers." if t1_p < alpha else "Fail to reject H0: No statistically significant difference in delivery time between clear and rain weather."
    t2_dec = "Reject H0: Delivery times differ significantly across cities, warranting city-specific operational modelling." if t2_p < alpha else "Fail to reject H0: Delivery times do not differ significantly across the five cities, so baseline SLAs can remain uniform."
    t3_dec = "Reject H0: Payment mode and cancellation are statistically dependent, making payment mode a useful predictive signal." if chi2_p < alpha else "Fail to reject H0: No statistically significant association between payment mode and cancellation."

    report = "\n".join([
        "# Part A: Data Foundation and Statistical Audit\n",
        f"> **Leakage-Prevention Policy:** The 80/20 stratified train/test split (`seed={SEED}`, stratified on `cancelled`) occurred before any outlier fences, imputation medians/modes, EDA stats, or hypothesis tests. Every statistic below was computed strictly on `data/train.csv` / `data/train_imputed.csv`.\n",
        "## 1. Cleaning Step Audit Log (Tasks 2, 3 & 4)\n",
        f"All post-cleaning assertions passed. **Cleaned row count: {len(cleaned_df)}**.\n",
        md_table(["Step", "Row Count", "Missing Cells (4 Tracked Cols)", "Notes"], [[r["step"], r["rows"], r["missing_cells"], r["notes"]] for r in audit_log]),
        "\n## 2. Merged Training Summary & NumPy Verification (Tasks 5 & 6)\n",
        "Left joins with `restaurants.csv` (`indicator='merge_restaurant'`) and `customers.csv` (`indicator='merge_customer'`, `customers.city` dropped) produced **0 unmatched rows**.\n",
        "### 2.1 Mean Delivery Time, Order Count & Cancellation Rate by City and Weather\n",
        md_table(["City", "Weather", "Mean Delivery Time (min)", "Order Count", "Cancellation Rate"], [[r["city"], r["weather"], f"{r['mean_delivery_time_min']:.4f}", int(r["order_count"]), f"{r['cancellation_rate']:.4f}"] for _, r in pd_cw.iterrows()]),
        "\n### 2.2 Per-City Percentage of Orders with `delivery_time_min > 60` (Pandas vs NumPy)\n",
        md_table(["City", "Pandas (% > 60)", "NumPy (% > 60)", "Abs Diff"], [[c, f"{pd_over60_vec[i]:.4f}%", f"{np_pct_over60[i]:.4f}%", f"{abs(pd_over60_vec[i] - np_pct_over60[i]):.2e}"] for i, c in enumerate(cities)]),
        "\n### 2.3 NumPy 5 x 3 Mean Delivery Time Matrix (City x Weather)\n",
        md_table(["City"] + weathers, [[c] + [f"{np_cw_mean[i, j]:.4f}" for j in range(len(weathers))] for i, c in enumerate(cities)]),
        f"\n* **Max absolute difference (Pandas vs NumPy):** `{max_diff:.2e}` (Assertion `< 1e-6`: **PASSED**).\n",
        "## 3. Exploratory Analysis on Training Set (Task 7)\n",
        "### 3.1 Skewness Before and After `log1p` Transform\n",
        md_table(["Feature", "Raw Skewness", "Post-log1p Skewness"], [["delivery_time_min", f"{skew_dt_raw:.4f}", f"{skew_dt_log:.4f}"], ["order_value_inr", f"{skew_val_raw:.4f}", f"{skew_val_log:.4f}"]]),
        "\n### 3.2 Top 3 Features Most Correlated with `delivery_time_min`\n",
        md_table(["Rank", "Feature", "Pearson r"], [[i, f, f"{v:.4f}"] for i, (f, v) in enumerate(top3_corr, 1)]),
        "\n### 3.3 Data Quality Dimensions\n",
        md_table(["Dimension", "Concrete Defect Found", "Affected Rows / Cells", "Cleaning Step"], [
            ["Accuracy", f"Zero items ({n_zero_items}) and negative distance_km ({n_neg_dist})", f"{n_zero_items + n_neg_dist} rows", "Cleaning Step 4"],
            ["Completeness", f"Missing numeric cells ({n_empty_num}) and literal 'NA' in weather ({n_weather_na})", f"{n_empty_num + n_weather_na} cells", "Cleaning Step 2 & Task 4b"],
            ["Consistency", f"Exact duplicates ({n_exact_dups}), DD/MM/YYYY dates ({n_dmy_dates}), dirty cities ({n_dirty_city}), INR text ({n_inr_str})", f"{n_exact_dups} dup + {n_dmy_dates} dates + {n_dirty_city} cities + {n_inr_str} values", "Cleaning Steps 1, 2 & 3"],
            ["Timeliness", "All order_ts values fall within 2026-01-01 00:00 to 2026-04-30 23:59", "None found, 0 rows", "Verified in Step 3 & Task 3"],
        ]),
        "\n## 4. Hypothesis Tests on Imputed Training Set (Task 8, alpha = 0.05)\n",
        f"### Test (i): Delivery Time — Clear vs Rain\n* **Normality (Shapiro-Wilk, n=500 each):** Clear W={w_clr:.4f} (p={p_clr:.4g}); Rain W={w_rn:.4f} (p={p_rn:.4g}). {t1_just}\n* **H0:** Delivery time distribution is equal in clear and rain weather.\n* **H1:** Delivery time distribution differs between clear and rain weather.\n* **Test:** {t1_name} | **Stat:** `{t1_stat:.4f}` | **p-value:** `{t1_p:.4e}` | **alpha:** `0.05`\n* **Decision:** {t1_dec}\n",
        f"### Test (ii): Delivery Time Across Five Cities\n* **H0:** Delivery time distribution is equal across all five cities.\n* **H1:** At least one city differs in delivery time distribution.\n* **Test:** {t2_name} | **Stat:** `{t2_stat:.4f}` | **p-value:** `{t2_p:.4e}` | **alpha:** `0.05`\n* **Decision:** {t2_dec}\n",
        f"### Test (iii): Independence of `payment_mode` and `cancelled`\n* **H0:** `payment_mode` and `cancelled` are independent.\n* **H1:** `payment_mode` and `cancelled` are associated.\n* **Test:** Chi-Square (df={chi2_dof}) | **Stat:** `{chi2_stat:.4f}` | **p-value:** `{chi2_p:.4e}` | **alpha:** `0.05`\n* **Decision:** {t3_dec}\n* **Causation Caveat:** Statistical dependence in observational data does not prove payment mode causes cancellation, because unobserved confounders (such as lower customer commitment on COD orders) may drive both.\n",
        "**Observed Frequencies:**\n" + md_table(["Payment Mode", "Not Cancelled (0)", "Cancelled (1)", "Total"], [[idx, int(obs_ct.loc[idx, 0]), int(obs_ct.loc[idx, 1]), int(obs_ct.loc[idx].sum())] for idx in obs_ct.index]),
        "\n**Expected Frequencies:**\n" + md_table(["Payment Mode", "Not Cancelled (0)", "Cancelled (1)", "Total"], [[idx, f"{exp_ct.loc[idx, 0]:.2f}", f"{exp_ct.loc[idx, 1]:.2f}", f"{exp_ct.loc[idx].sum():.2f}"] for idx in exp_ct.index]),
        f"\n### Test (iv): 95% Confidence Interval & Error Types\n* **Stats:** n = {n_tr}, x-bar = {mean_dt:.4f} min, s = {std_dt:.4f} min\n* **95% CI:** **`[{ci_low:.4f}, {ci_high:.4f}]` minutes**\n* **Interpretation:** Under repeated random sampling of {n_tr} orders from the same process, 95% of intervals built this way would contain the true population mean delivery time.\n* **Type I & Type II Errors (Test i):** A Type I error concludes rain slows delivery when it does not (causing unnecessarily inflated ETAs), whereas a Type II error misses a real rain delay (causing late deliveries and unhappy customers).\n",
    ])

    Path("reports/partA_data_audit.md").write_text(report, encoding="utf-8")
    print("Report written: reports/partA_data_audit.md")


if __name__ == "__main__":
    main()