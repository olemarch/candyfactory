"""
Features Asset.

Responsible for feature engineering and data transformation.
"""

import numpy as np
import pandas as pd
from dagster import asset, AssetExecutionContext, Output, MetadataValue


@asset(
    group_name="feature_engineering",
    description="Engineer features for ML model training",
    compute_kind="python",
    metadata={
        "stage": "feature_engineering",
        "owner": "ml-team",
    },
)
def features(context: AssetExecutionContext, raw_data: pd.DataFrame) -> Output[pd.DataFrame]:
    """
    Transform raw data into ML-ready features.

    Feature engineering steps:
    1. Handle missing values
    2. Create derived features
    3. Encode categorical variables
    4. Normalize/scale numeric features
    """
    context.log.info("Engineering features...")

    df = raw_data.copy()

    # Handle missing values
    df = df.dropna()

    # Create derived features
    df["feature_ab_ratio"] = df["feature_a"] / (df["feature_b"] + 1e-6)
    df["feature_ab_product"] = df["feature_a"] * df["feature_b"]
    df["feature_a_squared"] = df["feature_a"] ** 2
    df["feature_c_log"] = np.log1p(df["feature_c"])

    # One-hot encode categorical
    category_dummies = pd.get_dummies(df["category"], prefix="cat")
    df = pd.concat([df, category_dummies], axis=1)
    df = df.drop(columns=["category"])

    # Calculate feature statistics
    feature_cols = [c for c in df.columns if c not in ["id", "target"]]

    context.log.info(f"Created {len(feature_cols)} features from {len(raw_data.columns)} columns")

    return Output(
        df,
        metadata={
            "num_samples": len(df),
            "num_features": len(feature_cols),
            "feature_names": MetadataValue.json(feature_cols),
            "samples_dropped": len(raw_data) - len(df),
            "preview": MetadataValue.md(df.head(5).to_markdown()),
        },
    )
