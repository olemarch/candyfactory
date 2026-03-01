"""
Standard Pipeline Jobs Module.

Defines all jobs for the standard ML pipeline.
"""

from dagster import define_asset_job, AssetSelection


# Full pipeline job - runs all stages
full_pipeline = define_asset_job(
    name="full_pipeline",
    description="Run the complete ML pipeline: raw_data -> features -> training -> inference",
)

# Training only job
training_pipeline = define_asset_job(
    name="training_pipeline",
    selection=AssetSelection.groups("data_engineering", "feature_engineering", "ml_training"),
    description="Run data processing and model training only",
)

# Inference only job (assumes model exists)
inference_pipeline = define_asset_job(
    name="inference_pipeline",
    selection=AssetSelection.groups("ml_inference"),
    description="Run inference only using existing model",
)

# Export all jobs
ALL_JOBS = [full_pipeline, training_pipeline, inference_pipeline]

__all__ = [
    "full_pipeline",
    "training_pipeline",
    "inference_pipeline",
    "ALL_JOBS",
]
