"""
ML Inference Asset.

Responsible for generating predictions using the trained model.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from dagster import asset, AssetExecutionContext, Output, MetadataValue


@asset(
    group_name="ml_inference",
    description="Generate predictions using trained model",
    compute_kind="sklearn",
    metadata={
        "stage": "ml_inference",
        "owner": "ml-team",
    },
)
def ml_inference(
    context: AssetExecutionContext,
    features: pd.DataFrame,
    ml_training: str,
) -> Output[pd.DataFrame]:
    """
    Generate predictions using the trained model.

    Steps:
    1. Load trained model from disk
    2. Prepare feature matrix
    3. Generate predictions
    4. Calculate prediction errors (if actuals available)
    5. Save predictions to disk
    """
    context.log.info("Generating predictions...")

    # Load model
    model_path = ml_training
    with open(model_path, "rb") as f:
        model_data = pickle.load(f)

    pipeline = model_data["pipeline"]
    feature_names = model_data["feature_names"]

    # Prepare features
    X = features[feature_names].values

    # Generate predictions
    predictions = pipeline.predict(X)
    predictions = np.clip(predictions, 0, 100)  # Clip to valid range

    # Create result dataframe
    result = features[["id", "target"]].copy()
    result["predicted"] = predictions
    result["error"] = abs(result["target"] - result["predicted"])

    # Calculate statistics
    mean_pred = float(predictions.mean())
    std_pred = float(predictions.std())
    mean_error = float(result["error"].mean())

    context.log.info(
        f"Generated {len(predictions)} predictions "
        f"(mean={mean_pred:.2f}, std={std_pred:.2f}, mean_error={mean_error:.2f})"
    )

    # Save predictions
    output_dir = Path("data/standard_pipeline/predictions")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "predictions.parquet"
    result.to_parquet(output_path)

    return Output(
        result,
        metadata={
            "num_predictions": len(predictions),
            "mean_predicted": mean_pred,
            "std_predicted": std_pred,
            "min_predicted": float(predictions.min()),
            "max_predicted": float(predictions.max()),
            "mean_error": mean_error,
            "output_path": str(output_path),
            "preview": MetadataValue.md(result.head(10).to_markdown()),
        },
    )
