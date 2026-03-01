"""
Pydantic configuration models for the Candy Factory pipeline.

Defines candy types, ingredient specifications, and ML configurations.
Uses Python 3.12+ type syntax.
"""

from enum import StrEnum

import numpy as np
from pydantic import BaseModel, Field, field_validator


# Type alias for candy config registry (Python 3.12+ syntax)
type CandyConfigRegistry = dict["CandyType", "CandyConfig"]


class CandyType(StrEnum):
    """Supported candy types in the factory."""
    CHOCOLATE = "chocolate"
    GUMMY = "gummy"
    HARDCANDY = "hardcandy"


class IngredientSpec(BaseModel):
    """Specification for a candy ingredient with valid ranges."""
    name: str
    min_value: float
    max_value: float
    optimal: float
    unit: str = "%"
    weight: float = Field(default=1.0, description="Weight in quality calculation")

    @field_validator("optimal")
    @classmethod
    def optimal_in_range(cls, v: float, info) -> float:
        data = info.data
        if "min_value" in data and "max_value" in data:
            if not data["min_value"] <= v <= data["max_value"]:
                raise ValueError("Optimal must be within min/max range")
        return v

    def generate_values(self, n: int, seed: int | None = None) -> np.ndarray:
        """Generate n random values within valid range, centered around optimal."""
        rng = np.random.default_rng(seed)
        # Use truncated normal distribution centered at optimal
        std = (self.max_value - self.min_value) / 6
        values = rng.normal(self.optimal, std, n)
        return np.clip(values, self.min_value, self.max_value)


class ProcessSpec(BaseModel):
    """Specification for a process parameter."""
    name: str
    min_value: float
    max_value: float
    optimal: float
    unit: str = ""

    def generate_values(self, n: int, seed: int | None = None) -> np.ndarray:
        """Generate n random values within valid range."""
        rng = np.random.default_rng(seed)
        std = (self.max_value - self.min_value) / 6
        values = rng.normal(self.optimal, std, n)
        return np.clip(values, self.min_value, self.max_value)


class CandyConfig(BaseModel):
    """Complete configuration for a candy type."""
    candy_type: CandyType
    display_name: str
    ingredients: list[IngredientSpec]
    process_params: list[ProcessSpec]
    quality_weights: dict[str, float] = Field(default_factory=dict)

    @property
    def feature_names(self) -> list[str]:
        """Get all feature names (ingredients + process params)."""
        return [i.name for i in self.ingredients] + [p.name for p in self.process_params]

    def calculate_quality_score(self, values: dict[str, float]) -> float:
        """Calculate quality score based on ingredient/process values."""
        score = 100.0

        # Penalize deviation from optimal for ingredients
        for ing in self.ingredients:
            if ing.name in values:
                deviation = abs(values[ing.name] - ing.optimal)
                max_deviation = ing.max_value - ing.min_value
                penalty = (deviation / max_deviation) * 20 * ing.weight
                score -= penalty

        # Penalize deviation from optimal for process params
        for proc in self.process_params:
            if proc.name in values:
                deviation = abs(values[proc.name] - proc.optimal)
                max_deviation = proc.max_value - proc.min_value
                penalty = (deviation / max_deviation) * 15
                score -= penalty

        # Add some noise for realism
        noise = np.random.normal(0, 3)
        return float(np.clip(score + noise, 0, 100))


# =============================================================================
# CANDY CONFIGURATIONS
# =============================================================================

CHOCOLATE_CONFIG = CandyConfig(
    candy_type=CandyType.CHOCOLATE,
    display_name="Chocolate",
    ingredients=[
        IngredientSpec(name="cocoa_powder", min_value=20, max_value=85, optimal=55, weight=1.5),
        IngredientSpec(name="cocoa_butter", min_value=15, max_value=40, optimal=28, weight=1.2),
        IngredientSpec(name="sugar", min_value=15, max_value=50, optimal=30, weight=1.0),
        IngredientSpec(name="milk_powder", min_value=0, max_value=25, optimal=12, weight=0.8),
        IngredientSpec(name="vanilla", min_value=0.1, max_value=2, optimal=0.8, weight=0.5),
        IngredientSpec(name="lecithin", min_value=0.1, max_value=1, optimal=0.4, weight=0.3),
    ],
    process_params=[
        ProcessSpec(name="temperature", min_value=28, max_value=50, optimal=32, unit="C"),
        ProcessSpec(name="conching_time", min_value=12, max_value=72, optimal=36, unit="hours"),
        ProcessSpec(name="particle_size", min_value=15, max_value=35, optimal=20, unit="microns"),
    ],
)

GUMMY_CONFIG = CandyConfig(
    candy_type=CandyType.GUMMY,
    display_name="Gummy",
    ingredients=[
        IngredientSpec(name="gelatin", min_value=5, max_value=15, optimal=8, weight=1.5),
        IngredientSpec(name="corn_syrup", min_value=20, max_value=45, optimal=35, weight=1.0),
        IngredientSpec(name="sugar", min_value=25, max_value=50, optimal=38, weight=1.0),
        IngredientSpec(name="citric_acid", min_value=0.5, max_value=3, optimal=1.5, weight=0.8),
        IngredientSpec(name="fruit_juice", min_value=5, max_value=25, optimal=15, weight=1.2),
        IngredientSpec(name="flavoring", min_value=0.5, max_value=3, optimal=1.5, weight=0.6),
    ],
    process_params=[
        ProcessSpec(name="cooking_temp", min_value=100, max_value=130, optimal=115, unit="C"),
        ProcessSpec(name="cooking_time", min_value=15, max_value=45, optimal=30, unit="minutes"),
        ProcessSpec(name="cooling_time", min_value=30, max_value=90, optimal=60, unit="minutes"),
        ProcessSpec(name="humidity", min_value=30, max_value=60, optimal=45, unit="%"),
    ],
)

HARDCANDY_CONFIG = CandyConfig(
    candy_type=CandyType.HARDCANDY,
    display_name="Hard Candy",
    ingredients=[
        IngredientSpec(name="sugar", min_value=60, max_value=80, optimal=70, weight=1.5),
        IngredientSpec(name="corn_syrup", min_value=15, max_value=35, optimal=25, weight=1.2),
        IngredientSpec(name="citric_acid", min_value=0.2, max_value=2, optimal=0.8, weight=0.8),
        IngredientSpec(name="flavoring", min_value=0.3, max_value=2, optimal=1, weight=0.7),
        IngredientSpec(name="coloring", min_value=0.01, max_value=0.5, optimal=0.1, weight=0.3),
    ],
    process_params=[
        ProcessSpec(name="cooking_temp", min_value=140, max_value=160, optimal=150, unit="C"),
        ProcessSpec(name="cooking_time", min_value=8, max_value=20, optimal=12, unit="minutes"),
        ProcessSpec(name="cooling_rate", min_value=2, max_value=8, optimal=5, unit="C/min"),
        ProcessSpec(name="moisture_final", min_value=0.5, max_value=3, optimal=1.5, unit="%"),
    ],
)

# Registry mapping candy types to their configurations
CANDY_CONFIGS: CandyConfigRegistry = {
    CandyType.CHOCOLATE: CHOCOLATE_CONFIG,
    CandyType.GUMMY: GUMMY_CONFIG,
    CandyType.HARDCANDY: HARDCANDY_CONFIG,
}


def get_config(candy_type: CandyType) -> CandyConfig:
    """Get configuration for a candy type."""
    return CANDY_CONFIGS[candy_type]
