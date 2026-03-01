"""
Standard Pipeline Schedules Module.

Defines all schedules for the standard ML pipeline.
"""

from dagster import ScheduleDefinition

from ..jobs import full_pipeline, training_pipeline


# Daily full pipeline
daily_pipeline_schedule = ScheduleDefinition(
    job=full_pipeline,
    cron_schedule="0 6 * * *",  # 6 AM daily
    description="Daily full ML pipeline run",
)

# Weekly retraining
weekly_training_schedule = ScheduleDefinition(
    job=training_pipeline,
    cron_schedule="0 3 * * 0",  # 3 AM every Sunday
    description="Weekly model retraining",
)

# Export all schedules
ALL_SCHEDULES = [daily_pipeline_schedule, weekly_training_schedule]

__all__ = [
    "daily_pipeline_schedule",
    "weekly_training_schedule",
    "ALL_SCHEDULES",
]
