import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 2026

def train_delivery_eta():
    data_path = Path("data/orders_cleaned.csv")
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned dataset...")
    df = pd.read_csv(data_path)

    # Filter completed orders only (using correct 'cancelled' column)
    completed_orders = df[df["cancelled"] == 0].copy()
    completed_orders = completed_orders.dropna(subset=["delivery_time_min"])

    # Features and Target
    numeric_features = ["distance_km", "prep_time_min", "rider_load", "order_value_inr", "items"]
    categorical_features = ["city", "weather"]
    target = "delivery_time_min"

    X = completed_orders[numeric_features + categorical_features]
    y = completed_orders[target]

    # Deterministic Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    # Preprocessing Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        ]
    )

    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(random_state=SEED, n_estimators=100, max_depth=4))
    ])

    print("Training Delivery ETA Regressor (Gradient Boosting)...")
    model_pipeline.fit(X_train, y_train)

    # Predictions & Evaluation
    preds = model_pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n--- Model Evaluation (Delivery ETA) ---")
    print(f"MAE  : {mae:.2f} minutes")
    print(f"RMSE : {rmse:.2f} minutes")
    print(f"R^2  : {r2:.4f}")

    # Save model artifact
    artifact_path = models_dir / "eta_model.joblib"
    joblib.dump(model_pipeline, artifact_path)
    print(f"\nModel saved successfully at: {artifact_path}")

if __name__ == "__main__":
    train_delivery_eta()