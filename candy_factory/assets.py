"""
Dagster Asset Factory for the Candy Factory pipeline.

Implements an elegant factory pattern to generate data engineering,
feature engineering, ML training, and inference assets for each candy type.
"""

from datetime import datetime
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pandas as pd
from dagster import (
    asset,
    AssetExecutionContext,
    AssetIn,
    MetadataValue,
    Output,
    AssetKey,
    multi_asset,
    AssetSpec,
)

from .config import CandyType, CandyConfig, CANDY_CONFIGS, get_config
from .models import BatchRecord, BatchDataset, PredictionResult
from .ml import CandyMLPipeline, create_pipeline


# =============================================================================
# DATA GENERATION UTILITIES
# =============================================================================


def generate_batch_data(
    config: CandyConfig,
    n_samples: int = 500,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Generate synthetic batch data for a candy type.

    Creates realistic production data with quality scores based on
    ingredient and process parameter optimization.
    """
    rng = np.random.default_rng(seed)

    records = []
    base_date = datetime.now()

    for i in range(n_samples):
        # Generate ingredient values
        ingredients = {}
        for ing in config.ingredients:
            values = ing.generate_values(1, seed=seed + i if seed else None)
            ingredients[ing.name] = float(values[0])

        # Generate process parameters
        process_params = {}
        for proc in config.process_params:
            values = proc.generate_values(1, seed=seed + i + 1000 if seed else None)
            process_params[proc.name] = float(values[0])

        # Calculate quality score
        all_values = {**ingredients, **process_params}
        quality = config.calculate_quality_score(all_values)

        # Create batch record
        record = BatchRecord(
            batch_id=f"{config.candy_type.value}_{i:04d}_{uuid.uuid4().hex[:6]}",
            candy_type=config.candy_type,
            production_date=base_date,
            quality_score=quality,
            ingredients=ingredients,
            process_params=process_params,
        )
        records.append(record)

    dataset = BatchDataset(candy_type=config.candy_type, records=records)
    return dataset.to_dataframe()


def clean_batch_data(df: pd.DataFrame, config: CandyConfig) -> pd.DataFrame:
    """
    Clean and validate batch data.

    - Removes outliers using IQR method
    - Validates ingredient ranges
    - Handles missing values
    """
    result = df.copy()

    # Remove rows with missing quality scores
    result = result.dropna(subset=["quality_score"])

    # IQR-based outlier removal for quality score
    q1 = result["quality_score"].quantile(0.25)
    q3 = result["quality_score"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    result = result[(result["quality_score"] >= lower) & (result["quality_score"] <= upper)]

    # Clip ingredient values to valid ranges
    for ing in config.ingredients:
        if ing.name in result.columns:
            result[ing.name] = result[ing.name].clip(ing.min_value, ing.max_value)

    # Clip process parameters to valid ranges
    for proc in config.process_params:
        if proc.name in result.columns:
            result[proc.name] = result[proc.name].clip(proc.min_value, proc.max_value)

    return result.reset_index(drop=True)


# =============================================================================
# ASSET FACTORY
# =============================================================================


def build_candy_assets(candy_type: CandyType):
    """
    Factory function that generates all pipeline assets for a candy type.

    Creates the following assets:
    1. {candy}_raw_data - Data Engineering: Generate synthetic batch data
    2. {candy}_cleaned_data - Data Engineering: Clean and validate data
    3. {candy}_features - Feature Engineering: Create ML features
    4. {candy}_model - ML Training: Train quality prediction model
    5. {candy}_predictions - ML Inference: Generate quality predictions

    All assets are materializable via the Dagster UI.
    """
    config = get_config(candy_type)
    candy_name = candy_type.value
    group = candy_name

    # =========================================================================
    # ASSET 1: Raw Data Generation (Data Engineering)
    # =========================================================================

    @asset(
        name=f"{candy_name}_raw_data",
        group_name=group,
        description=f"Generate synthetic production batch data for {config.display_name}",
        compute_kind="python",
        metadata={
            "candy_type": candy_name,
            "stage": "data_engineering",
        },
    )
    def raw_data(context: AssetExecutionContext) -> Output[pd.DataFrame]:
        """Generate raw batch data with ingredients and process parameters."""
        context.log.info(f"Generating raw data for {config.display_name}...")

        df = generate_batch_data(config, n_samples=500, seed=42)

        context.log.info(f"Generated {len(df)} batch records")

        return Output(
            df,
            metadata={
                "num_records": len(df),
                "num_columns": len(df.columns),
                "columns": list(df.columns),
                "mean_quality": float(df["quality_score"].mean()),
                "std_quality": float(df["quality_score"].std()),
                "preview": MetadataValue.md(df.head(5).to_markdown()),
            },
        )

    # =========================================================================
    # ASSET 2: Cleaned Data (Data Engineering)
    # =========================================================================

    @asset(
        name=f"{candy_name}_cleaned_data",
        group_name=group,
        description=f"Clean and validate batch data for {config.display_name}",
        compute_kind="python",
        ins={"raw_data": AssetIn(key=AssetKey(f"{candy_name}_raw_data"))},
        metadata={
            "candy_type": candy_name,
            "stage": "data_engineering",
        },
    )
    def cleaned_data(context: AssetExecutionContext, raw_data: pd.DataFrame) -> Output[pd.DataFrame]:
        """Clean data by removing outliers and validating ranges."""
        context.log.info(f"Cleaning data for {config.display_name}...")

        df = clean_batch_data(raw_data, config)

        removed = len(raw_data) - len(df)
        context.log.info(f"Cleaned data: {len(raw_data)} -> {len(df)} records ({removed} removed)")

        return Output(
            df,
            metadata={
                "num_records": len(df),
                "records_removed": removed,
                "removal_rate": f"{100 * removed / len(raw_data):.1f}%",
                "mean_quality": float(df["quality_score"].mean()),
                "std_quality": float(df["quality_score"].std()),
            },
        )

    # =========================================================================
    # ASSET 3: Engineered Features (Feature Engineering)
    # =========================================================================

    @asset(
        name=f"{candy_name}_features",
        group_name=group,
        description=f"Engineer ML features for {config.display_name}",
        compute_kind="python",
        ins={"cleaned_data": AssetIn(key=AssetKey(f"{candy_name}_cleaned_data"))},
        metadata={
            "candy_type": candy_name,
            "stage": "feature_engineering",
        },
    )
    def features(context: AssetExecutionContext, cleaned_data: pd.DataFrame) -> Output[pd.DataFrame]:
        """Create engineered features including ratios and deviation metrics."""
        context.log.info(f"Engineering features for {config.display_name}...")

        pipeline = create_pipeline(candy_type)
        df = pipeline.engineer_features(cleaned_data)

        new_features = set(df.columns) - set(cleaned_data.columns)
        context.log.info(f"Created {len(new_features)} new features")

        return Output(
            df,
            metadata={
                "num_records": len(df),
                "total_features": len(df.columns),
                "new_features": len(new_features),
                "new_feature_names": sorted(list(new_features)),
            },
        )

    # =========================================================================
    # ASSET 4: Trained Model (ML Training)
    # =========================================================================

    @asset(
        name=f"{candy_name}_model",
        group_name=group,
        description=f"Train quality prediction model for {config.display_name}",
        compute_kind="sklearn",
        ins={"features": AssetIn(key=AssetKey(f"{candy_name}_features"))},
        metadata={
            "candy_type": candy_name,
            "stage": "ml_training",
        },
    )
    def model(context: AssetExecutionContext, features: pd.DataFrame) -> Output[str]:
        """Train sklearn GradientBoosting model with cross-validation."""
        context.log.info(f"Training model for {config.display_name}...")

        pipeline = create_pipeline(candy_type)
        metrics = pipeline.train(features)

        # Save model
        model_dir = Path("data/models") / candy_name
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "model.pkl"

        trained_model = pipeline.save(model_path)

        context.log.info(f"Model trained: R2={metrics.r2_score:.4f}, RMSE={metrics.rmse:.2f}")

        # Get feature importance
        importance = pipeline.get_feature_importance()
        top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]

        return Output(
            str(model_path),
            metadata={
                "model_type": "GradientBoostingRegressor",
                "r2_score": metrics.r2_score,
                "rmse": metrics.rmse,
                "mae": metrics.mae,
                "cv_mean_r2": metrics.cv_mean_r2,
                "cv_std_r2": metrics.cv_std_r2,
                "n_features": metrics.n_features,
                "n_train_samples": metrics.n_samples_train,
                "n_test_samples": metrics.n_samples_test,
                "is_good_model": metrics.is_good_model,
                "top_features": MetadataValue.json(dict(top_features)),
                "model_path": str(model_path),
            },
        )

    # =========================================================================
    # ASSET 5: Predictions (ML Inference)
    # =========================================================================

    @asset(
        name=f"{candy_name}_predictions",
        group_name=group,
        description=f"Generate quality predictions for {config.display_name}",
        compute_kind="sklearn",
        ins={
            "features": AssetIn(key=AssetKey(f"{candy_name}_features")),
            "model_path": AssetIn(key=AssetKey(f"{candy_name}_model")),
        },
        metadata={
            "candy_type": candy_name,
            "stage": "ml_inference",
        },
    )
    def predictions(
        context: AssetExecutionContext,
        features: pd.DataFrame,
        model_path: str,
    ) -> Output[pd.DataFrame]:
        """Generate predictions using trained model."""
        context.log.info(f"Generating predictions for {config.display_name}...")

        # Load model and predict
        pipeline = CandyMLPipeline.load(model_path)
        preds = pipeline.predict(features)

        # Add predictions to dataframe
        result = features.copy()
        result["predicted_quality"] = preds
        result["prediction_error"] = abs(result["quality_score"] - result["predicted_quality"])

        # Calculate summary stats
        summary = PredictionResult.from_predictions(preds, candy_type)

        context.log.info(
            f"Generated {summary.n_predictions} predictions "
            f"(mean={summary.mean_predicted_quality:.2f}, std={summary.std_predicted_quality:.2f})"
        )

        # Save predictions
        output_dir = Path("data/predictions") / candy_name
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "predictions.parquet"
        result.to_parquet(output_path)

        return Output(
            result,
            metadata={
                "num_predictions": summary.n_predictions,
                "mean_predicted_quality": summary.mean_predicted_quality,
                "std_predicted_quality": summary.std_predicted_quality,
                "min_predicted_quality": summary.min_predicted_quality,
                "max_predicted_quality": summary.max_predicted_quality,
                "mean_prediction_error": float(result["prediction_error"].mean()),
                "output_path": str(output_path),
            },
        )

    return [raw_data, cleaned_data, features, model, predictions]


# =============================================================================
# GENERATE ALL ASSETS
# =============================================================================

# Generate assets for all candy types using the factory
CHOCOLATE_ASSETS = build_candy_assets(CandyType.CHOCOLATE)
GUMMY_ASSETS = build_candy_assets(CandyType.GUMMY)
HARDCANDY_ASSETS = build_candy_assets(CandyType.HARDCANDY)


# =============================================================================
# SUMMARY ASSET
# =============================================================================

@asset(
    group_name="summary",
    description="Aggregate quality metrics across all candy types",
    compute_kind="python",
    ins={
        "chocolate_predictions": AssetIn(key=AssetKey("chocolate_predictions")),
        "gummy_predictions": AssetIn(key=AssetKey("gummy_predictions")),
        "hardcandy_predictions": AssetIn(key=AssetKey("hardcandy_predictions")),
    },
)
def quality_summary(
    context: AssetExecutionContext,
    chocolate_predictions: pd.DataFrame,
    gummy_predictions: pd.DataFrame,
    hardcandy_predictions: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Create cross-candy quality comparison summary."""
    context.log.info("Generating quality summary across all candies...")

    def summarize(df: pd.DataFrame, name: str) -> dict:
        return {
            "candy_type": name,
            "num_batches": len(df),
            "mean_quality": float(df["predicted_quality"].mean()),
            "std_quality": float(df["predicted_quality"].std()),
            "mean_error": float(df["prediction_error"].mean()),
        }

    summary = {
        "chocolate": summarize(chocolate_predictions, "chocolate"),
        "gummy": summarize(gummy_predictions, "gummy"),
        "hardcandy": summarize(hardcandy_predictions, "hardcandy"),
    }

    # Find best performing candy type
    best = max(summary.items(), key=lambda x: x[1]["mean_quality"])

    return Output(
        summary,
        metadata={
            "num_candy_types": 3,
            "best_quality_candy": best[0],
            "best_mean_quality": best[1]["mean_quality"],
            "summary": MetadataValue.json(summary),
        },
    )
