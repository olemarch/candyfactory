"""
Candy Factory Dagster Definitions.

This module assembles all components (assets, checks, jobs, schedules, resources)
into a single Definitions object for Dagster.
"""

from dagster import Definitions, load_assets_from_modules

from . import assets
from .checks import ALL_CHECKS
from .jobs import ALL_JOBS
from .schedules import ALL_SCHEDULES
from .resources import DEFAULT_RESOURCES


def create_definitions() -> Definitions:
    """
    Create and return the Dagster Definitions object.

    This factory function assembles all pipeline components:
    - Assets: Data engineering, feature engineering, ML training, inference
    - Asset Checks: Data quality validation at each stage
    - Jobs: Individual and combined pipeline jobs
    - Schedules: Automated pipeline execution
    - Resources: Shared resources (file storage, etc.)
    """
    # Load all assets from the assets module
    all_assets = load_assets_from_modules([assets])

    return Definitions(
        assets=all_assets,
        asset_checks=ALL_CHECKS,
        jobs=ALL_JOBS,
        schedules=ALL_SCHEDULES,
        resources=DEFAULT_RESOURCES,
    )


# Create the definitions object
defs = create_definitions()
