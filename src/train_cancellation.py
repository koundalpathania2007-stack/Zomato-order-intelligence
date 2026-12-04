import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

SEED = 2026

def train_cancellation_model():
    data_path = Path("data/orders_cleaned.csv")
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned dataset...")
    df = pd.read_csv(data_path)

    # Features and Target (target is 'cancelled')
    numeric_features = ["distance_km", "prep_time_min", "rider_load", "order_value_inr", "items"]
    categorical_features = ["city", "weather"]
    target = "cancelled"

    X = df[numeric_features + categorical_features]
    y = df[target]

    # Stratified Train-Test Split (Deterministic)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    # Preprocessing Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        ]
    )

    # Classification Pipeline with Balanced Class Weights
    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            class_weight="balanced",
            random_state=SEED
        ))
    ])

    print("Training Order Cancellation Classifier (Random Forest)...")
    model_pipeline.fit(X_train, y_train)

    # Predictions & Probabilities
    y_pred = model_pipeline.predict(X_test)
    y_proba = model_pipeline.predict_proba(X_test)[:, 1]

    # Evaluation
    roc_auc = roc_auc_score(y_test, y_proba)
    print("\n--- Model Evaluation (Order Cancellation) ---")
    print(f"ROC-AUC Score: {roc_auc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save model artifact
    artifact_path = models_dir / "cancellation_model.joblib"
    joblib.dump(model_pipeline, artifact_path)
    print(f"\nModel saved successfully at: {artifact_path}")

if __name__ == "__main__":
    train_cancellation_model()
    