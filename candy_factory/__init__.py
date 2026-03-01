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

Project Structure:
- assets/      - Asset definitions (factory pattern)
- checks/      - Asset quality checks
- jobs/        - Job definitions
- schedules/   - Schedule definitions
- resources/   - Shared resources
- config.py    - Candy configurations
- models.py    - Pydantic data models
- ml.py        - sklearn ML pipeline
"""

from .definitions import defs
from .config import CandyType

__all__ = [
    "defs",
    "CandyType",
]
