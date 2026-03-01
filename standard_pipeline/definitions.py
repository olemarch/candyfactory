"""
Standard Pipeline Dagster Definitions.

Assembles all components into a single Definitions object.
"""

from dagster import Definitions, load_assets_from_modules

from . import assets
from .jobs import ALL_JOBS
from .schedules import ALL_SCHEDULES
from .resources import DEFAULT_RESOURCES


def create_definitions() -> Definitions:
    """
    Create and return the Dagster Definitions object.

    Components:
    - Assets: raw_data, features, ml_training, ml_inference
    - Jobs: full_pipeline, training_pipeline, inference_pipeline
    - Schedules: daily and weekly schedules
    - Resources: file storage
    """
    all_assets = load_assets_from_modules([assets])

    return Definitions(
        assets=all_assets,
        jobs=ALL_JOBS,
        schedules=ALL_SCHEDULES,
        resources=DEFAULT_RESOURCES,
    )


# Create the definitions object
defs = create_definitions()
