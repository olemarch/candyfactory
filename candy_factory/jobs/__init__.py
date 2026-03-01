"""
Candy Factory Jobs Module.

Defines all jobs for the candy factory pipeline.
"""

from dagster import define_asset_job, AssetSelection

from ..config import CandyType


# Generate jobs dynamically for each candy type
candy_jobs = [
    define_asset_job(
        name=f"{candy.value}_pipeline",
        selection=AssetSelection.groups(candy.value),
        description=f"Complete ML pipeline for {candy.value} production",
    )
    for candy in CandyType
]

# Unpack for easy access
chocolate_pipeline = candy_jobs[0]
gummy_pipeline = candy_jobs[1]
hardcandy_pipeline = candy_jobs[2]

# Full pipeline job - runs all candy types
all_candies_pipeline = define_asset_job(
    name="all_candies_pipeline",
    description="Run complete pipeline for all candy types",
)

# Summary job - aggregates results
quality_summary_job = define_asset_job(
    name="quality_summary_job",
    selection=AssetSelection.groups("summary"),
    description="Generate cross-candy quality summary",
)

# Export all jobs
ALL_JOBS = [*candy_jobs, all_candies_pipeline, quality_summary_job]

__all__ = [
    "candy_jobs",
    "chocolate_pipeline",
    "gummy_pipeline",
    "hardcandy_pipeline",
    "all_candies_pipeline",
    "quality_summary_job",
    "ALL_JOBS",
]
