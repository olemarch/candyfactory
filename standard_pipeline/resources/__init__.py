"""
Standard Pipeline Resources Module.

Defines shared resources for the standard ML pipeline.
"""

from dagster import resource, Field, StringSource
from pathlib import Path


@resource(
    config_schema={
        "base_path": Field(
            StringSource,
            default_value="data/standard_pipeline",
            description="Base path for data storage",
        ),
    },
    description="File storage resource for models and predictions",
)
def file_storage(context):
    """Resource for managing file storage paths."""
    base_path = Path(context.resource_config["base_path"])
    base_path.mkdir(parents=True, exist_ok=True)

    return {
        "base_path": base_path,
        "models_path": base_path / "models",
        "predictions_path": base_path / "predictions",
    }


# Default resources
DEFAULT_RESOURCES = {
    "file_storage": file_storage,
}

__all__ = [
    "file_storage",
    "DEFAULT_RESOURCES",
]
