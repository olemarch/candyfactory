"""
Standard ML Pipeline - Dagster Template

A clean, minimal ML pipeline template with four core stages:
1. raw_data - Data ingestion/generation
2. features - Feature engineering
3. ml_training - Model training
4. ml_inference - Predictions

Use this as a starting template for new ML pipelines.
"""

from .definitions import defs

__all__ = ["defs"]
