"""
ML Training Asset.

Responsible for training the machine learning model.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from dagster import asset, AssetExecutionContext, Output
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


@asset(
    group_name="ml_training",
    description="Train ML model on engineered features",
    compute_kind="sklearn",
    metadata={
        "stage": "ml_training",
        "owner": "ml-team",
    },
)
def ml_training(context: AssetExecutionContext, features: pd.DataFrame) -> Output[str]:
    """
    Train a machine learning model.

    Steps:
    1. Prepare feature matrix X and target vector y
    2. Split into train/test sets
    3. Train model with preprocessing pipeline
    4. Evaluate on test set
    5. Save model to disk
    """
    context.log.info("Training ML model...")

    # Prepare data
    feature_cols = [c for c in features.columns if c not in ["id", "target"]]
    X = features[feature_cols].values
    y = features["target"].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Create sklearn pipeline
    model_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
        )),
    ])

    # Train
    context.log.info(f"Training on {len(X_train)} samples...")
    model_pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = model_pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    # Cross-validation
    cv_scores = cross_val_score(model_pipeline, X_train, y_train, cv=5, scoring="r2")

    context.log.info(f"Model trained: R²={r2:.4f}, RMSE={rmse:.2f}")

    # Save model
    model_dir = Path("data/standard_pipeline/models")
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump({
            "pipeline": model_pipeline,
            "feature_names": feature_cols,
            "metrics": {
                "r2_score": r2,
                "rmse": rmse,
                "mae": mae,
                "cv_mean_r2": float(np.mean(cv_scores)),
                "cv_std_r2": float(np.std(cv_scores)),
            },
        }, f)

    return Output(
        str(model_path),
        metadata={
            "model_type": "GradientBoostingRegressor",
            "r2_score": float(r2),
            "rmse": float(rmse),
            "mae": float(mae),
            "cv_mean_r2": float(np.mean(cv_scores)),
            "cv_std_r2": float(np.std(cv_scores)),
            "n_features": len(feature_cols),
            "n_train_samples": len(X_train),
            "n_test_samples": len(X_test),
            "model_path": str(model_path),
        },
    )
