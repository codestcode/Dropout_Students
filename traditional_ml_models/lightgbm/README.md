# LightGBM — Binary Student Dropout Model (`Dropout` vs. `Not Dropout`)

## How It Works
- **Algorithm:** 5-fold Stratified CV `LGBMClassifier` (`max_depth=4`, `num_leaves=20`, `learning_rate=0.03`, `reg_alpha=0.5`, `reg_lambda=1.0`, `cat_smooth=25.0`, early stopping `40`).
- **Features:** Accepts the **36 original UCI 697 features** and computes **26 engineered features** (total **62 features**) using fold-specific `course_averages` and `overall_averages`.
- **Categorical Handling:** Native LightGBM categorical splits using each fold's saved `known_categories` (`pd.Categorical`).
- **Target Mapping:** `0 = Not Dropout`, `1 = Dropout` (threshold `0.50`).

## Files
- `model.joblib` — 5 trained fold models + fold preprocessing stats + feature lists + metadata.
- `config.json` — Human-readable hyperparameters, feature names, target mapping, and library versions.
- `predict.py` — Standalone inference module.

## How to Load & Predict
```python
from traditional_ml_models.lightgbm.predict import load_bundle, predict_single

bundle = load_bundle()
result = predict_single(raw_36_feature_dict, bundle)
print(result)
```
