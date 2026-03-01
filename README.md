# Candy Factory - Dagster ML Pipeline

A production-grade asset factory pipeline for candy quality prediction using Dagster, Pydantic, and scikit-learn.

**Requires Python 3.12+** - Uses modern type syntax (`type` statements, `Self`, `StrEnum`).

## Features

- **Asset Factory Pattern**: Dynamically generates assets for each candy type
- **Pydantic Validation**: Strong data validation at every stage
- **sklearn ML**: GradientBoosting models with cross-validation
- **Full Materialization**: All 16 assets materializable via Dagster UI

## Candy Types

| Type | Ingredients | Process Params |
|------|-------------|----------------|
| Chocolate | cocoa_powder, cocoa_butter, sugar, milk_powder, vanilla, lecithin | temperature, conching_time, particle_size |
| Gummy | gelatin, corn_syrup, sugar, citric_acid, fruit_juice, flavoring | cooking_temp, cooking_time, cooling_time, humidity |
| Hard Candy | sugar, corn_syrup, citric_acid, flavoring, coloring | cooking_temp, cooking_time, cooling_rate, moisture_final |

## Pipeline Stages

```
Raw Data → Cleaned Data → Features → Model → Predictions
   ↓           ↓            ↓         ↓          ↓
  Data      Data        Feature      ML        ML
  Eng.      Eng.        Eng.      Training  Inference
```

### Assets (per candy type)

1. `{candy}_raw_data` - Generate synthetic production batch data
2. `{candy}_cleaned_data` - Clean, validate, remove outliers
3. `{candy}_features` - Engineer ML features (ratios, deviations, logs)
4. `{candy}_model` - Train GradientBoosting model
5. `{candy}_predictions` - Generate quality predictions

Plus: `quality_summary` - Cross-candy comparison

## Quick Start

```bash
# Activate virtual environment (Python 3.12+)
source venv/bin/activate

# Install package
pip install -e .

# Start Dagster UI
dagster dev -m candy_factory

# Open http://localhost:3000
```

## Project Structure

```
candy_factory/
├── __init__.py      # Dagster Definitions (jobs, schedules)
├── config.py        # Pydantic candy configurations
├── models.py        # Pydantic data models
├── ml.py            # sklearn ML pipeline
├── assets.py        # Asset factory (builds all assets)
└── checks.py        # Asset quality checks (15 checks)
```

## Configuration

Each candy type has a `CandyConfig` with:

- **Ingredients**: Name, min/max/optimal values, quality weight
- **Process Params**: Name, min/max/optimal values
- **Quality Calculation**: Based on deviation from optimal values

## Model Performance

Typical results (R² > 0.8, RMSE < 5):

| Candy | R² Score | RMSE |
|-------|----------|------|
| Chocolate | 0.84 | 4.24 |
| Gummy | 0.88 | 4.58 |
| Hard Candy | 0.86 | 3.93 |

## Jobs & Schedules

**Jobs:**
- `chocolate_pipeline` - Full chocolate pipeline
- `gummy_pipeline` - Full gummy pipeline
- `hardcandy_pipeline` - Full hard candy pipeline
- `all_candies_pipeline` - All candy types
- `quality_summary_job` - Cross-candy summary

**Schedules:**
- Daily chocolate pipeline (9 AM)
- Weekly full pipeline (Sundays 2 AM)

## Asset Checks

15 quality checks (5 per candy type):
- Raw data quality (nulls, ranges, duplicates)
- Cleaned data quality (data loss, validation)
- Feature validity (infinites, NaNs, variance)
- Model performance (R² > 0.5, RMSE < 15)
- Prediction validity (range, distribution)
