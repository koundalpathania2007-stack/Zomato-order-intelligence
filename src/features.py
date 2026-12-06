from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


LEAKAGE_REGISTER = [
    {
        "column": "order_id",
        "status": "Excluded",
        "reason": "Row identifier with no predictive signal; keeping it risks memorisation/overfitting.",
    },
    {
        "column": "cancelled",
        "status": "Excluded",
        "reason": "Separate target for Part B Stage 2; not an input feature for ETA regression.",
    },
    {
        "column": "refund_issued",
        "status": "Excluded",
        "reason": "Post-outcome column recorded after order completion/cancellation (target leakage).",
    },
    {
        "column": "delivery_time_min",
        "status": "Target",
        "reason": "Regression target variable; never included in input features.",
    },
    {
        "column": "prep_time_min",
        "status": "Kept (operational estimate)",
        "reason": "Treated as a known kitchen prep estimate at order/dispatch time; imputed from train median when missing.",
    },
    {
        "column": "rider_load",
        "status": "Kept (operational estimate)",
        "reason": "Treated as active rider load snapshot available at assignment/ETA time; imputed from train median when missing.",
    },
]

NUMERIC_BASE_COLS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "dist_x_rain",
    "rest_rating",
    "rest_avg_prep_min",
    "rest_price_tier",
]

CATEGORICAL_BASE_COLS = [
    "city",
    "weather",
    "payment_mode",
    "dist_band",
    "rest_cuisine",
]


def compute_restaurant_freq(train_df: pd.DataFrame) -> dict[int, int]:
    """Compute training-set order counts per restaurant_id (no target used)."""
    counts = train_df["restaurant_id"].astype(int).value_counts().to_dict()
    return {int(k): int(v) for k, v in counts.items()}


def build_features(df: pd.DataFrame, freq_counts: dict[int, int] | None = None) -> pd.DataFrame:
    """
    Transform orders DataFrame into model input features:
      (a) left-join restaurants.csv metadata
      (b) extract hour and peak-hour indicator (19 to 21 inclusive) from order_ts
      (c) cyclical sin/cos encoding of hour (period 24)
      (d) frequency-encode restaurant_id using training freq_counts (0 if unseen)
      (e) interaction feature (distance_km * is_rain) and binned distance feature (dist_band)
    """
    out = df.copy()
    freq_map = freq_counts or {}

    rest_path = Path("data/restaurants.csv")
    if rest_path.exists():
        rest = pd.read_csv(rest_path)[
            ["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]
        ].rename(
            columns={
                "cuisine": "rest_cuisine",
                "rating": "rest_rating",
                "avg_prep_min": "rest_avg_prep_min",
                "price_tier": "rest_price_tier",
            }
        )
        out["restaurant_id"] = out["restaurant_id"].astype(int)
        out = out.merge(rest, on="restaurant_id", how="left")
    else:
        out["rest_cuisine"] = "unknown"
        out["rest_rating"] = np.nan
        out["rest_avg_prep_min"] = np.nan
        out["rest_price_tier"] = np.nan

    ts = pd.to_datetime(out["order_ts"], errors="coerce")
    hour = ts.dt.hour.fillna(0).astype(int)
    out["hour"] = hour
    out["is_peak_hour"] = hour.between(19, 21, inclusive="both").astype(int)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    out["restaurant_freq"] = (
        out["restaurant_id"].astype(int).map(freq_map).fillna(0).astype(int)
    )

    weather_str = out["weather"].astype(str).str.lower()
    is_rain = weather_str.isin(["rain", "heavy_rain"]).astype(float)
    dist_num = pd.to_numeric(out["distance_km"], errors="coerce")
    out["dist_x_rain"] = dist_num * is_rain

    out["dist_band"] = pd.cut(
        dist_num,
        bins=[-np.inf, 3.0, 7.0, np.inf],
        labels=["short", "medium", "long"],
    ).astype(object)
    out.loc[dist_num.isna(), "dist_band"] = "missing"
    out["dist_band"] = out["dist_band"].astype(str)

    keep_cols = [c for c in NUMERIC_BASE_COLS + CATEGORICAL_BASE_COLS if c in out.columns]
    return out[keep_cols]


def make_preprocessor(drop_first: bool = True) -> ColumnTransformer:
    """Build ColumnTransformer for numeric and categorical features."""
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


def make_feature_pipeline(
    freq_counts: dict[int, int],
    drop_first: bool = True,
) -> Pipeline:
    """Create pipeline starting with FunctionTransformer(build_features, kw_args=...)."""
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
        ]
    )


def get_eta_val_split(
    train_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Single 80/20 split of training set (seed 42) reused across Stage 1."""
    return train_test_split(train_df, test_size=test_size, random_state=random_state)