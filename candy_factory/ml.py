"""
Machine Learning module for the Candy Factory pipeline.

Uses sklearn for model training, feature engineering, and inference.
Python 3.12+ with modern type syntax.
"""

import pickle
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .config import CANDY_CONFIGS, CandyType
from .models import ModelMetrics, TrainedModel


class CandyMLPipeline:
    """
    sklearn-based ML pipeline for candy quality prediction.

    Handles feature engineering, training, and inference with proper validation.
    """

    def __init__(self, candy_type: CandyType, random_state: int = 42):
        self.candy_type = candy_type
        self.config = CANDY_CONFIGS[candy_type]
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.feature_names: list[str] = []
        self.metrics: ModelMetrics | None = None

    def _create_full_pipeline(self) -> Pipeline:
        """Create the complete sklearn pipeline with preprocessing and model."""
        return Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)),
            ("model", GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                min_samples_split=5,
                min_samples_leaf=3,
                random_state=self.random_state,
            ))
        ])

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer additional features from raw data.

        Creates ratio features, interaction terms, and derived metrics.
        """
        result = df.copy()
        config = self.config

        # Get ingredient and process param names
        ingredient_names = [i.name for i in config.ingredients]
        process_names = [p.name for p in config.process_params]

        # Create ratio features between key ingredients
        for i, ing1 in enumerate(ingredient_names[:-1]):
            for ing2 in ingredient_names[i + 1:]:
                if ing1 in result.columns and ing2 in result.columns:
                    denominator = result[ing2].replace(0, 0.001)  # Avoid division by zero
                    result[f"{ing1}_to_{ing2}_ratio"] = result[ing1] / denominator

        # Create deviation from optimal features
        for ing in config.ingredients:
            if ing.name in result.columns:
                result[f"{ing.name}_deviation"] = abs(result[ing.name] - ing.optimal)

        for proc in config.process_params:
            if proc.name in result.columns:
                result[f"{proc.name}_deviation"] = abs(result[proc.name] - proc.optimal)

        # Log transforms for skewed features
        for col in ingredient_names:
            if col in result.columns and (result[col] > 0).all():
                result[f"{col}_log"] = np.log1p(result[col])

        return result

    def train(
        self,
        df: pd.DataFrame,
        target_col: str = "quality_score",
        test_size: float = 0.2,
    ) -> ModelMetrics:
        """
        Train the ML pipeline on provided data.

        Returns model metrics including R2, RMSE, MAE, and cross-validation scores.
        """
        # Identify feature columns (exclude metadata and target)
        exclude_cols = {"batch_id", "candy_type", "production_date", target_col}
        self.feature_names = [c for c in df.columns if c not in exclude_cols]

        X = df[self.feature_names].values
        y = df[target_col].values

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )

        # Create and fit pipeline
        self.pipeline = self._create_full_pipeline()
        self.pipeline.fit(X_train, y_train)

        # Evaluate on test set
        y_pred = self.pipeline.predict(X_test)

        # Cross-validation on training data
        cv_scores = cross_val_score(
            self.pipeline, X_train, y_train, cv=5, scoring="r2"
        )

        # Calculate metrics
        self.metrics = ModelMetrics(
            r2_score=float(r2_score(y_test, y_pred)),
            rmse=float(np.sqrt(mean_squared_error(y_test, y_pred))),
            mae=float(mean_absolute_error(y_test, y_pred)),
            cv_mean_r2=float(np.mean(cv_scores)),
            cv_std_r2=float(np.std(cv_scores)),
            n_features=len(self.feature_names),
            n_samples_train=len(X_train),
            n_samples_test=len(X_test),
        )

        return self.metrics

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data."""
        if self.pipeline is None:
            raise ValueError("Model not trained. Call train() first.")

        X = df[self.feature_names].values
        predictions = self.pipeline.predict(X)

        # Clip predictions to valid range
        return np.clip(predictions, 0, 100)

    def save(self, path: str | Path) -> TrainedModel:
        """Save the trained pipeline to disk."""
        if self.pipeline is None or self.metrics is None:
            raise ValueError("Model not trained. Call train() first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as f:
            pickle.dump({
                "pipeline": self.pipeline,
                "feature_names": self.feature_names,
                "candy_type": self.candy_type,
                "metrics": self.metrics.model_dump(),
            }, f)

        return TrainedModel(
            candy_type=self.candy_type,
            model_path=str(path),
            model_type="GradientBoostingRegressor",
            feature_names=self.feature_names,
            metrics=self.metrics,
        )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Load a trained pipeline from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)

        instance = cls(candy_type=data["candy_type"])
        instance.pipeline = data["pipeline"]
        instance.feature_names = data["feature_names"]
        instance.metrics = ModelMetrics(**data["metrics"])

        return instance

    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance from the model."""
        if self.pipeline is None:
            raise ValueError("Model not trained.")

        # Get the model from pipeline
        model = self.pipeline.named_steps["model"]

        # Feature names after polynomial expansion are complex,
        # so we return the base importances
        importances = model.feature_importances_

        # Map back to approximate feature contributions
        n_base = len(self.feature_names)
        base_importance = importances[:n_base] if len(importances) >= n_base else importances

        return dict(zip(self.feature_names[:len(base_importance)], base_importance.tolist()))


def create_pipeline(candy_type: CandyType, random_state: int = 42) -> CandyMLPipeline:
    """Factory function to create a new ML pipeline for a candy type."""
    return CandyMLPipeline(candy_type=candy_type, random_state=random_state)
