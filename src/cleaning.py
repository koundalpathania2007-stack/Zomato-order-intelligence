import numpy as np
import pandas as pd

MISSING_TRACK_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def count_missing_cells(df: pd.DataFrame) -> int:
    """Count total missing cells across the 4 tracked columns."""
    return int(df[MISSING_TRACK_COLS].isna().sum().sum())


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load raw orders.csv while keeping literal 'NA' as text until Step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def clean_orders(df: pd.DataFrame):
    """
    Apply the four required cleaning steps in exact order and log row/missing counts.
    Returns (cleaned_df, audit_log_list).
    """
    data = df.copy()
    audit_log = []

    audit_log.append({
        "step": "Raw data (orders.csv)",
        "rows": len(data),
        "missing_cells": count_missing_cells(data),
        "notes": "Loaded with keep_default_na=False, na_values=['']"
    })

    # Step 1: Remove exact duplicate rows (keep first)
    before_dup = len(data)
    data = data.drop_duplicates(keep="first").reset_index(drop=True)
    audit_log.append({
        "step": "Cleaning Step 1: Remove exact duplicates",
        "rows": len(data),
        "missing_cells": count_missing_cells(data),
        "notes": f"Removed {before_dup - len(data)} exact duplicate rows"
    })

    # Step 2: Standardise strings (city whitespace/case/Bangalore->Bengaluru; weather 'NA'->NaN)
    data["city"] = (
        data["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    data["weather"] = data["weather"].map(
        lambda x: np.nan if pd.isna(x) or str(x).strip() == "NA" else str(x).strip()
    )
    audit_log.append({
        "step": "Cleaning Step 2: Standardise strings & weather 'NA'",
        "rows": len(data),
        "missing_cells": count_missing_cells(data),
        "notes": "Standardised city names; converted literal 'NA' in weather to NaN"
    })

    # Step 3: Correct types (order_value_inr -> float; order_ts -> explicit 2-format datetime)
    data["order_value_inr"] = (
        data["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    ts_iso = pd.to_datetime(data["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
    ts_dmy = pd.to_datetime(data["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    data["order_ts"] = ts_iso.fillna(ts_dmy)

    numeric_cols = [
        "items", "distance_km", "prep_time_min", "rider_load",
        "promo_used", "delivery_time_min", "cancelled", "refund_issued"
    ]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    audit_log.append({
        "step": "Cleaning Step 3: Correct types (order_value_inr & order_ts)",
        "rows": len(data),
        "missing_cells": count_missing_cells(data),
        "notes": "Parsed INR strings to float and order_ts with two explicit format strings"
    })

    # Step 4: Remove impossible values (items == 0 and negative distance_km)
    before_imp = len(data)
    valid_items = data["items"] >= 1
    valid_dist = data["distance_km"].isna() | (data["distance_km"] > 0)
    data = data[valid_items & valid_dist].reset_index(drop=True)
    audit_log.append({
        "step": "Cleaning Step 4: Remove impossible values",
        "rows": len(data),
        "missing_cells": count_missing_cells(data),
        "notes": f"Removed {before_imp - len(data)} rows (items==0 or distance_km<0); NaNs & extreme baskets intact"
    })

    return data, audit_log


def validate_cleaned_orders(df: pd.DataFrame) -> None:
    """Task 3 assertions: fail loudly if any post-cleaning invariant breaks."""
    assert df.duplicated().sum() == 0, "Assertion failed: Duplicate rows still exist!"
    assert set(df["city"].unique()) == EXPECTED_CITIES, (
        f"Assertion failed: Unexpected cities {set(df['city'].unique())}"
    )
    assert (df["items"] >= 1).all(), "Assertion failed: Found items < 1!"
    assert (df["distance_km"].dropna() > 0).all(), "Assertion failed: Found non-positive distance_km!"
    assert df["order_ts"].notna().all(), "Assertion failed: Unparsed order_ts values found!"
    assert (df["order_ts"] >= pd.Timestamp("2026-01-01 00:00")).all(), (
        "Assertion failed: order_ts earlier than 2026-01-01 00:00!"
    )
    assert (df["order_ts"] <= pd.Timestamp("2026-04-30 23:59")).all(), (
        "Assertion failed: order_ts later than 2026-04-30 23:59!"
    )
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), (
        "Assertion failed: order_value_inr is not numeric!"
    )


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """
    Task 4(a): Compute IQR fences on train['order_value_inr'] only,
    flag outliers in both train and test without removing or capping them.
    """
    tr = train.copy()
    te = test.copy()

    q1 = float(tr["order_value_inr"].quantile(0.25))
    q3 = float(tr["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    tr["is_value_outlier"] = (
        (tr["order_value_inr"] < lower_fence) | (tr["order_value_inr"] > upper_fence)
    ).astype(int)
    te["is_value_outlier"] = (
        (te["order_value_inr"] < lower_fence) | (te["order_value_inr"] > upper_fence)
    ).astype(int)

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "train_flagged": int(tr["is_value_outlier"].sum()),
        "test_flagged": int(te["is_value_outlier"].sum()),
    }
    return tr, te, stats


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """
    Task 4(b): Fit medians (numeric) and mode (weather) on train only,
    apply to both train and test.
    """
    tr = train.copy()
    te = test.copy()

    num_cols = ["distance_km", "prep_time_min", "rider_load"]
    medians = {col: float(tr[col].median()) for col in num_cols}
    weather_mode = str(tr["weather"].mode()[0])

    for col, med in medians.items():
        tr[col] = tr[col].fillna(med)
        te[col] = te[col].fillna(med)

    tr["weather"] = tr["weather"].fillna(weather_mode)
    te["weather"] = te["weather"].fillna(weather_mode)

    assert tr.isna().sum().sum() == 0, "Assertion failed: train_imputed still has missing values!"
    assert te.isna().sum().sum() == 0, "Assertion failed: test_imputed still has missing values!"

    stats = {
        "medians": medians,
        "weather_mode": weather_mode,
        "train_missing_after": int(tr.isna().sum().sum()),
        "test_missing_after": int(te.isna().sum().sum()),
    }
    return tr, te, stats
    