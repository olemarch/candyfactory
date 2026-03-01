"""
Raw Data Asset.

Responsible for data ingestion or generation.
This is the entry point of the pipeline.
"""

import numpy as np
import pandas as pd
from dagster import asset, AssetExecutionContext, Output, MetadataValue


@asset(
    group_name="data_engineering",
    description="Generate or ingest raw data for ML pipeline",
    compute_kind="python",
    metadata={
        "stage": "data_engineering",
        "owner": "data-team",
    },
)
def raw_data(context: AssetExecutionContext) -> Output[pd.DataFrame]:
    """
    Generate synthetic raw data for the ML pipeline.

    In production, replace this with actual data ingestion:
    - Database queries
    - API calls
    - File reads (CSV, Parquet, etc.)
    """
    context.log.info("Generating raw data...")

    np.random.seed(42)
    n_samples = 1000

    # Generate synthetic features
    df = pd.DataFrame({
        "id": [f"sample_{i:04d}" for i in range(n_samples)],
        "feature_a": np.random.normal(50, 10, n_samples),
        "feature_b": np.random.normal(100, 25, n_samples),
        "feature_c": np.random.uniform(0, 1, n_samples),
        "category": np.random.choice(["A", "B", "C"], n_samples),
        "target": np.random.normal(75, 15, n_samples),
    })

    # Clip target to reasonable range
    df["target"] = df["target"].clip(0, 100)

    context.log.info(f"Generated {len(df)} samples with {len(df.columns)} columns")

    return Output(
        df,
        metadata={
            "num_samples": len(df),
            "num_features": len(df.columns) - 2,  # Exclude id and target
            "columns": MetadataValue.json(list(df.columns)),
            "target_mean": float(df["target"].mean()),
            "target_std": float(df["target"].std()),
            "preview": MetadataValue.md(df.head(5).to_markdown()),
        },
    )
