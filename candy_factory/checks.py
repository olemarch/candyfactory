"""
Asset Checks for the Candy Factory pipeline.

Provides data quality validation for each stage of the pipeline.
All checks are materializable via the Dagster UI.
"""

import numpy as np
import pandas as pd
from dagster import (
    asset_check,
    AssetCheckResult,
    AssetCheckSeverity,
    AssetKey,
)

from .config import CandyType, CANDY_CONFIGS


def build_candy_checks(candy_type: CandyType):
    """
    Factory function to generate asset checks for a candy type.

    Creates checks for:
    1. Raw data quality
    2. Cleaned data quality
    3. Feature validity
    4. Model performance
    5. Prediction validity
    """
    config = CANDY_CONFIGS[candy_type]
    candy_name = candy_type.value

    # =========================================================================
    # CHECK 1: Raw Data Quality
    # =========================================================================

    @asset_check(
        asset=AssetKey(f"{candy_name}_raw_data"),
        name=f"{candy_name}_raw_data_quality",
        description=f"Validate raw data quality for {config.display_name}",
    )
    def check_raw_data(raw_data: pd.DataFrame) -> AssetCheckResult:
        """Validate raw batch data meets quality standards."""
        issues = []

        # Check required columns exist
        required = ["batch_id", "quality_score", "production_date", "candy_type"]
        missing = [c for c in required if c not in raw_data.columns]
        if missing:
            issues.append(f"Missing columns: {missing}")

        # Check for nulls in quality score
        if "quality_score" in raw_data.columns:
            null_count = raw_data["quality_score"].isna().sum()
            if null_count > 0:
                issues.append(f"Found {null_count} null quality scores")

            # Check quality score range
            min_q = raw_data["quality_score"].min()
            max_q = raw_data["quality_score"].max()
            if min_q < 0:
                issues.append(f"Quality scores below 0: min={min_q:.2f}")
            if max_q > 100:
                issues.append(f"Quality scores above 100: max={max_q:.2f}")

        # Check for duplicate batch IDs
        if "batch_id" in raw_data.columns:
            n_unique = raw_data["batch_id"].nunique()
            if n_unique != len(raw_data):
                issues.append(f"Duplicate batch IDs: {len(raw_data) - n_unique} duplicates")

        passed = len(issues) == 0

        return AssetCheckResult(
            passed=passed,
            severity=AssetCheckSeverity.ERROR if not passed else AssetCheckSeverity.WARN,
            metadata={
                "num_records": len(raw_data),
                "num_issues": len(issues),
                "issues": ", ".join(issues) if issues else "None",
            },
            description=f"Raw data check: {'PASSED' if passed else 'FAILED'}",
        )

    # =========================================================================
    # CHECK 2: Cleaned Data Quality
    # =========================================================================

    @asset_check(
        asset=AssetKey(f"{candy_name}_cleaned_data"),
        name=f"{candy_name}_cleaned_data_quality",
        description=f"Validate cleaned data quality for {config.display_name}",
    )
    def check_cleaned_data(cleaned_data: pd.DataFrame) -> AssetCheckResult:
        """Validate cleaned data is properly processed."""
        issues = []

        # Check no nulls remain
        null_count = cleaned_data.isna().sum().sum()
        if null_count > 0:
            issues.append(f"Found {null_count} null values after cleaning")

        # Check data loss isn't excessive (max 30%)
        # Assume original was ~500 records
        if len(cleaned_data) < 350:
            loss_pct = (500 - len(cleaned_data)) / 500 * 100
            issues.append(f"Excessive data loss: {loss_pct:.1f}%")

        # Validate ingredient ranges
        for ing in config.ingredients:
            if ing.name in cleaned_data.columns:
                min_val = cleaned_data[ing.name].min()
                max_val = cleaned_data[ing.name].max()
                if min_val < ing.min_value - 0.1:
                    issues.append(f"{ing.name} below min: {min_val:.2f} < {ing.min_value}")
                if max_val > ing.max_value + 0.1:
                    issues.append(f"{ing.name} above max: {max_val:.2f} > {ing.max_value}")

        passed = len(issues) == 0

        return AssetCheckResult(
            passed=passed,
            severity=AssetCheckSeverity.WARN,
            metadata={
                "num_records": len(cleaned_data),
                "null_count": int(null_count),
                "num_issues": len(issues),
            },
            description=f"Cleaned data check: {'PASSED' if passed else 'FAILED'}",
        )

    # =========================================================================
    # CHECK 3: Feature Validity
    # =========================================================================

    @asset_check(
        asset=AssetKey(f"{candy_name}_features"),
        name=f"{candy_name}_features_validity",
        description=f"Validate engineered features for {config.display_name}",
    )
    def check_features(features: pd.DataFrame) -> AssetCheckResult:
        """Validate feature engineering produced valid features."""
        issues = []

        # Check for infinite values
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if np.any(np.isinf(features[col])):
                inf_count = np.isinf(features[col]).sum()
                issues.append(f"Found {inf_count} infinite values in {col}")

            if features[col].isna().any():
                nan_count = features[col].isna().sum()
                issues.append(f"Found {nan_count} NaN values in {col}")

        # Check that new features were created
        base_cols = len(config.ingredients) + len(config.process_params) + 4  # +4 for metadata
        if len(features.columns) <= base_cols:
            issues.append("No new features created")

        # Check for zero-variance features
        low_var = []
        for col in numeric_cols:
            if features[col].std() < 1e-6:
                low_var.append(col)
        if low_var:
            issues.append(f"Zero-variance features: {len(low_var)}")

        passed = len(issues) == 0

        return AssetCheckResult(
            passed=passed,
            severity=AssetCheckSeverity.WARN,
            metadata={
                "num_features": len(features.columns),
                "numeric_features": len(numeric_cols),
                "low_variance_count": len(low_var),
            },
            description=f"Feature validity check: {'PASSED' if passed else 'FAILED'}",
        )

    # =========================================================================
    # CHECK 4: Model Performance
    # =========================================================================

    @asset_check(
        asset=AssetKey(f"{candy_name}_model"),
        name=f"{candy_name}_model_performance",
        description=f"Validate model performance for {config.display_name}",
    )
    def check_model(model_path: str) -> AssetCheckResult:
        """Validate trained model meets minimum performance thresholds."""
        from .ml import CandyMLPipeline

        issues = []

        try:
            pipeline = CandyMLPipeline.load(model_path)
            metrics = pipeline.metrics

            # Check R² (minimum 0.5)
            if metrics.r2_score < 0.5:
                issues.append(f"R² below threshold: {metrics.r2_score:.4f} < 0.5")

            # Check RMSE (maximum 15 on 0-100 scale)
            if metrics.rmse > 15.0:
                issues.append(f"RMSE too high: {metrics.rmse:.2f} > 15.0")

            # Check CV consistency
            if metrics.cv_std_r2 and metrics.cv_std_r2 > 0.15:
                issues.append(f"High CV variance: std={metrics.cv_std_r2:.4f}")

            passed = len(issues) == 0

            return AssetCheckResult(
                passed=passed,
                severity=AssetCheckSeverity.ERROR if not passed else AssetCheckSeverity.WARN,
                metadata={
                    "r2_score": metrics.r2_score,
                    "rmse": metrics.rmse,
                    "mae": metrics.mae,
                    "cv_mean_r2": metrics.cv_mean_r2,
                    "is_good_model": metrics.is_good_model,
                },
                description=f"Model performance check: {'PASSED' if passed else 'FAILED'}",
            )

        except Exception as e:
            return AssetCheckResult(
                passed=False,
                severity=AssetCheckSeverity.ERROR,
                metadata={"error": str(e)},
                description=f"Failed to load model: {e}",
            )

    # =========================================================================
    # CHECK 5: Prediction Validity
    # =========================================================================

    @asset_check(
        asset=AssetKey(f"{candy_name}_predictions"),
        name=f"{candy_name}_predictions_validity",
        description=f"Validate predictions for {config.display_name}",
    )
    def check_predictions(predictions: pd.DataFrame) -> AssetCheckResult:
        """Validate predictions are reasonable and valid."""
        issues = []

        if "predicted_quality" not in predictions.columns:
            return AssetCheckResult(
                passed=False,
                severity=AssetCheckSeverity.ERROR,
                metadata={},
                description="Missing predicted_quality column",
            )

        preds = predictions["predicted_quality"]

        # Check range
        min_pred = preds.min()
        max_pred = preds.max()
        if min_pred < 0:
            issues.append(f"Predictions below 0: min={min_pred:.2f}")
        if max_pred > 100:
            issues.append(f"Predictions above 100: max={max_pred:.2f}")

        # Check diversity
        n_unique = preds.nunique()
        if n_unique < 5:
            issues.append(f"Low diversity: only {n_unique} unique values")

        # Check reasonable distribution
        mean_pred = preds.mean()
        std_pred = preds.std()

        if mean_pred < 40 or mean_pred > 95:
            issues.append(f"Unusual mean: {mean_pred:.2f}")

        if std_pred < 2:
            issues.append(f"Low variance: std={std_pred:.2f}")
        elif std_pred > 25:
            issues.append(f"High variance: std={std_pred:.2f}")

        # Check prediction error if actual values available
        if "prediction_error" in predictions.columns:
            mean_error = predictions["prediction_error"].mean()
            if mean_error > 10:
                issues.append(f"High mean error: {mean_error:.2f}")

        passed = len(issues) == 0

        return AssetCheckResult(
            passed=passed,
            severity=AssetCheckSeverity.WARN,
            metadata={
                "num_predictions": len(preds),
                "mean_prediction": float(mean_pred),
                "std_prediction": float(std_pred),
                "min_prediction": float(min_pred),
                "max_prediction": float(max_pred),
            },
            description=f"Prediction validity check: {'PASSED' if passed else 'FAILED'}",
        )

    return [
        check_raw_data,
        check_cleaned_data,
        check_features,
        check_model,
        check_predictions,
    ]


# Generate checks for all candy types
CHOCOLATE_CHECKS = build_candy_checks(CandyType.CHOCOLATE)
GUMMY_CHECKS = build_candy_checks(CandyType.GUMMY)
HARDCANDY_CHECKS = build_candy_checks(CandyType.HARDCANDY)

# Combine all checks
ALL_CHECKS = CHOCOLATE_CHECKS + GUMMY_CHECKS + HARDCANDY_CHECKS
