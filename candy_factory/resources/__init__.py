"""
Candy Factory Resources Module.

Defines shared resources for the candy factory pipeline.
Resources can include database connections, API clients, file storage, etc.
"""

from dagster import resource, Field, StringSource
from pathlib import Path


@resource(
    config_schema={
        "base_path": Field(
            StringSource,
            default_value="data",
            description="Base path for data storage",
        ),
    },
    description="File storage resource for models and predictions",
)
def file_storage_resource(context):
    """Resource for managing file storage paths."""
    base_path = Path(context.resource_config["base_path"])

    return {
        "base_path": base_path,
        "models_path": base_path / "models",
        "predictions_path": base_path / "predictions",
    }


# Default resources for the pipeline
DEFAULT_RESOURCES = {
    "file_storage": file_storage_resource,
}

__all__ = [
    "file_storage_resource",
    "DEFAULT_RESOURCES",
]
