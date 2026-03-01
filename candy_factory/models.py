"""
Pydantic data models for the Candy Factory pipeline.

Provides validated data structures for batch data, features, and predictions.
Uses Python 3.12+ type syntax.
"""

from datetime import datetime
from typing import Any, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from .config import CANDY_CONFIGS, CandyType


class BatchRecord(BaseModel):
    """A single candy production batch record."""
    batch_id: str
    candy_type: CandyType
    production_date: datetime
    quality_score: float = Field(ge=0, le=100)
    ingredients: dict[str, float]
    process_params: dict[str, float]

    @field_validator("quality_score")
    @classmethod
    def validate_quality(cls, v: float) -> float:
        return round(v, 2)

    def to_flat_dict(self) -> dict[str, Any]:
        """Flatten to a dictionary suitable for DataFrame."""
        flat = {
            "batch_id": self.batch_id,
            "candy_type": self.candy_type.value,
            "production_date": self.production_date,
            "quality_score": self.quality_score,
        }
        flat.update(self.ingredients)
        flat.update(self.process_params)
        return flat


class BatchDataset(BaseModel):
    """A collection of batch records for a candy type."""
    candy_type: CandyType
    records: list[BatchRecord]
    generated_at: datetime = Field(default_factory=datetime.now)

    @property
    def size(self) -> int:
        return len(self.records)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to pandas DataFrame."""
        return pd.DataFrame([r.to_flat_dict() for r in self.records])

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, candy_type: CandyType) -> Self:
        """Create from pandas DataFrame."""
        config = CANDY_CONFIGS[candy_type]
        ingredient_names = [i.name for i in config.ingredients]
        process_names = [p.name for p in config.process_params]

        records = []
        for _, row in df.iterrows():
            records.append(BatchRecord(
                batch_id=row["batch_id"],
                candy_type=candy_type,
                production_date=row["production_date"],
                quality_score=row["quality_score"],
                ingredients={k: row[k] for k in ingredient_names if k in row},
                process_params={k: row[k] for k in process_names if k in row},
            ))
        return cls(candy_type=candy_type, records=records)


class FeatureSet(BaseModel):
    """Engineered features ready for ML training."""
    candy_type: CandyType
    feature_names: list[str]
    n_samples: int
    n_features: int
    target_column: str = "quality_score"

    # Store data as dict for Pydantic compatibility
    _data: pd.DataFrame | None = None

    model_config = {"arbitrary_types_allowed": True}

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, candy_type: CandyType) -> Self:
        """Create from engineered features DataFrame."""
        feature_names = [c for c in df.columns if c not in ["batch_id", "candy_type", "production_date", "quality_score"]]
        instance = cls(
            candy_type=candy_type,
            feature_names=feature_names,
            n_samples=len(df),
            n_features=len(feature_names),
        )
        instance._data = df
        return instance

    def get_X_y(self) -> tuple[np.ndarray, np.ndarray]:
        """Get feature matrix X and target vector y."""
        if self._data is None:
            raise ValueError("No data loaded")
        X = self._data[self.feature_names].values
        y = self._data[self.target_column].values
        return X, y

    def to_dataframe(self) -> pd.DataFrame:
        """Get underlying DataFrame."""
        if self._data is None:
            raise ValueError("No data loaded")
        return self._data


class ModelMetrics(BaseModel):
    """ML model performance metrics."""
    r2_score: float = Field(ge=-1, le=1)
    rmse: float = Field(ge=0)
    mae: float = Field(ge=0)
    cv_mean_r2: float | None = None
    cv_std_r2: float | None = None
    n_features: int
    n_samples_train: int
    n_samples_test: int

    @property
    def is_good_model(self) -> bool:
        """Check if model meets minimum quality thresholds."""
        return self.r2_score >= 0.5 and self.rmse <= 15.0


class TrainedModel(BaseModel):
    """Metadata about a trained model."""
    candy_type: CandyType
    model_path: str
    model_type: str = "GradientBoostingRegressor"
    feature_names: list[str]
    metrics: ModelMetrics
    trained_at: datetime = Field(default_factory=datetime.now)


class PredictionResult(BaseModel):
    """Prediction results for a batch dataset."""
    candy_type: CandyType
    n_predictions: int
    mean_predicted_quality: float
    std_predicted_quality: float
    min_predicted_quality: float
    max_predicted_quality: float

    @classmethod
    def from_predictions(cls, predictions: np.ndarray, candy_type: CandyType) -> Self:
        """Create from prediction array."""
        return cls(
            candy_type=candy_type,
            n_predictions=len(predictions),
            mean_predicted_quality=float(np.mean(predictions)),
            std_predicted_quality=float(np.std(predictions)),
            min_predicted_quality=float(np.min(predictions)),
            max_predicted_quality=float(np.max(predictions)),
        )
