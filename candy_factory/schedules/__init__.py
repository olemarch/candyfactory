"""
Candy Factory Schedules Module.

Defines all schedules for the candy factory pipeline.
"""

from dagster import ScheduleDefinition

from ..jobs import chocolate_pipeline, all_candies_pipeline


# Daily chocolate schedule
daily_chocolate_schedule = ScheduleDefinition(
    job=chocolate_pipeline,
    cron_schedule="0 9 * * *",  # 9 AM daily
    description="Daily chocolate quality pipeline",
)

# Weekly full pipeline schedule
weekly_full_schedule = ScheduleDefinition(
    job=all_candies_pipeline,
    cron_schedule="0 2 * * 0",  # 2 AM every Sunday
    description="Weekly full pipeline for all candies",
)

# Export all schedules
ALL_SCHEDULES = [daily_chocolate_schedule, weekly_full_schedule]

__all__ = [
    "daily_chocolate_schedule",
    "weekly_full_schedule",
    "ALL_SCHEDULES",
]
