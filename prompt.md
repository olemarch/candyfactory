# Candy Factory ML Pipeline - Generation Prompt

Build a production-grade Dagster ML pipeline called "Candy Factory" for predicting candy quality scores. The project should use modern Python 3.12+ features and follow best practices.

## Requirements

### Tech Stack
- **Orchestration**: Dagster (assets, jobs, schedules, asset checks)
- **ML**: scikit-learn (GradientBoostingRegressor with cross-validation)
- **Data Validation**: Pydantic v2 for all data models
- **Data Processing**: pandas, numpy
- **Output Format**: parquet for predictions, pickle for models
- **Python**: 3.12+ (use `type` statements, `Self`, `StrEnum`)

### Project Structure
```
candy_factory/
├── __init__.py      # Dagster Definitions (jobs, schedules, exports)
├── config.py        # Pydantic candy configurations (ingredients, process params)
├── models.py        # Pydantic data models (BatchRecord, FeatureSet, etc.)
├── ml.py            # sklearn ML pipeline class
├── assets.py        # Asset factory pattern (generates assets per candy type)
└── checks.py        # Asset checks factory (generates checks per candy type)
```

### Candy Types (3 types)
Create configurations for each candy type with specific ingredients and process parameters:

1. **Chocolate**
   - Ingredients: cocoa_powder, cocoa_butter, sugar, milk_powder, vanilla, lecithin
   - Process params: temperature, conching_time, particle_size

2. **Gummy**
   - Ingredients: gelatin, corn_syrup, sugar, citric_acid, fruit_juice, flavoring
   - Process params: cooking_temp, cooking_time, cooling_time, humidity

3. **Hard Candy**
   - Ingredients: sugar, corn_syrup, citric_acid, flavoring, coloring
   - Process params: cooking_temp, cooking_time, cooling_rate, moisture_final

Each ingredient/process param should have: name, min_value, max_value, optimal value, unit, and weight (for quality calculation).

### Pipeline Stages (5 assets per candy type)
Use an **asset factory pattern** - a single function `build_candy_assets(candy_type)` that generates all 5 assets:

```
Raw Data → Cleaned Data → Features → Model → Predictions
```

1. `{candy}_raw_data` - Generate 500 synthetic production batches with quality scores based on deviation from optimal values
2. `{candy}_cleaned_data` - Remove outliers (IQR method), validate ingredient ranges, handle missing values
3. `{candy}_features` - Engineer features: ratio features, deviation-from-optimal, log transforms
4. `{candy}_model` - Train GradientBoostingRegressor with 80/20 split and 5-fold CV. Save to `data/models/{candy}/model.pkl`
5. `{candy}_predictions` - Generate predictions, save to `data/predictions/{candy}/predictions.parquet`

Plus one summary asset:
- `quality_summary` - Aggregate metrics across all candy types, identify best performing candy

### Asset Checks (5 checks per candy type)
Use a **check factory pattern** - `build_candy_checks(candy_type)` generates:

1. Raw data quality - Check for nulls, valid ranges, duplicate batch IDs
2. Cleaned data quality - Verify data loss < 30%, no invalid ranges
3. Feature validity - Check for infinites, NaNs, zero-variance features
4. Model performance - Verify R² > 0.5, RMSE < 15
5. Prediction validity - Check predictions in [0-100], reasonable distribution

### Jobs
- `chocolate_pipeline` - Full pipeline for chocolate only
- `gummy_pipeline` - Full pipeline for gummy only
- `hardcandy_pipeline` - Full pipeline for hard candy only
- `all_candies_pipeline` - Runs all three candy types
- `quality_summary_job` - Cross-candy summary

### Schedules
- Daily chocolate pipeline at 9 AM
- Weekly full pipeline on Sundays at 2 AM

### ML Pipeline Class
Create `CandyMLPipeline` class in ml.py with:
- sklearn Pipeline: SimpleImputer → StandardScaler → PolynomialFeatures (degree=2, interaction_only) → GradientBoostingRegressor
- Methods: `engineer_features()`, `train()`, `predict()`, `save()`, `load()`, `get_feature_importance()`
- Return `ModelMetrics` Pydantic model with: r2_score, rmse, mae, cv_mean_r2, cv_std_r2

### Pydantic Models (models.py)
- `BatchRecord` - Single production batch with ingredients and process params
- `BatchDataset` - Collection of batch records with DataFrame conversion
- `FeatureSet` - Engineered features with X/y extraction
- `ModelMetrics` - ML performance metrics with `is_good_model` property
- `TrainedModel` - Metadata about saved model
- `PredictionResult` - Summary statistics of predictions

### Configuration Models (config.py)
- `CandyType(StrEnum)` - CHOCOLATE, GUMMY, HARDCANDY
- `IngredientSpec` - With validator for optimal in range, `generate_values()` method
- `ProcessSpec` - Similar to IngredientSpec
- `CandyConfig` - Combines ingredients + process params, `calculate_quality_score()` method
- `CANDY_CONFIGS` registry dict mapping CandyType to CandyConfig

### Quality Score Calculation
Quality starts at 100 and is penalized based on:
- Ingredient deviation from optimal: `(deviation / max_deviation) * 20 * weight`
- Process param deviation: `(deviation / max_deviation) * 15`
- Add Gaussian noise (std=3) for realism
- Clip to [0, 100]

### Asset Metadata
Each asset should return `Output` with rich metadata:
- Record counts, column lists
- Quality statistics (mean, std)
- Model metrics (R², RMSE, MAE)
- Feature importance (top 5)
- File paths for saved artifacts

### pyproject.toml
- Package name: candy-factory
- Dependencies: dagster, dagster-webserver, pandas, numpy, scikit-learn, pydantic, pyarrow
- Python >=3.12
- Include dagster module configuration

### README.md
Include:
- Feature overview with bullet points
- Candy types table (ingredients, process params)
- Pipeline stages diagram (ASCII art)
- Quick start instructions (activate venv, pip install -e ., dagster dev)
- Project structure tree
- Model performance table (typical R², RMSE values)
- Jobs and schedules documentation
