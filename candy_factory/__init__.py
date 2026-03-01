"""
Candy Factory - Dagster Asset Pipeline

A production-grade ML pipeline for candy quality prediction using:
- Dagster for orchestration
- Pydantic for data validation
- sklearn for ML models

Three candy types supported:
- Chocolate
- Gummy
- Hard Candy

Pipeline stages:
1. Data Engineering: Generate and clean batch data
2. Feature Engineering: Create ML features
3. ML Training: Train quality prediction models
4. ML Inference: Generate quality predictions
"""

from dagster import (
    Definitions,
    load_assets_from_modules,
    define_asset_job,
    AssetSelection,
    ScheduleDefinition,
)

from . import assets
from .checks import ALL_CHECKS
from .config import CandyType

# Load all assets from the assets module
all_assets = load_assets_from_modules([assets])

# Asset checks for data quality validation
all_checks = ALL_CHECKS

# Generate jobs dynamically for each candy type
candy_jobs = [
    define_asset_job(
        name=f"{candy.value}_pipeline",
        selection=AssetSelection.groups(candy.value),
        description=f"Complete ML pipeline for {candy.value} production",
    )
    for candy in CandyType
]

# Full pipeline job - runs all candy types
all_candies_job = define_asset_job(
    name="all_candies_pipeline",
    description="Run complete pipeline for all candy types",
)

# Summary job - aggregates results
summary_job = define_asset_job(
    name="quality_summary_job",
    selection=AssetSelection.groups("summary"),
    description="Generate cross-candy quality summary",
)

# Schedules
daily_chocolate_schedule = ScheduleDefinition(
    job=candy_jobs[0],  # chocolate_pipeline
    cron_schedule="0 9 * * *",  # 9 AM daily
    description="Daily chocolate quality pipeline",
)

weekly_full_schedule = ScheduleDefinition(
    job=all_candies_job,
    cron_schedule="0 2 * * 0",  # 2 AM every Sunday
    description="Weekly full pipeline for all candies",
)

# Dagster Definitions - the entry point for the Dagster UI
defs = Definitions(
    assets=all_assets,
    asset_checks=all_checks,
    jobs=[*candy_jobs, all_candies_job, summary_job],
    schedules=[daily_chocolate_schedule, weekly_full_schedule],
)

# Exports for programmatic access
__all__ = [
    "defs",
    "CandyType",
    "all_assets",
    "candy_jobs",
]
