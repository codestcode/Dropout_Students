# CatBoost — Binary Student Dropout Model (`Dropout` vs. `Not Dropout`)

## How It Works
- **Algorithm:** 5-fold Stratified CV `CatBoostClassifier` (`iterations=1000`, `learning_rate=0.035`, `depth=6`, `l2_leaf_reg=6.0`, `one_hot_max_size=10`, `loss_function='Logloss'`, early stopping `50`).
- **Features:** Accepts the **36 original UCI 697 features** and computes **26 engineered features** (total **62 features**) using fold-specific `course_averages` and `overall_averages`.
- **Categorical Handling:** The 9 categorical columns are cast to string (`str`) and handled natively by CatBoost's ordered target statistics and combinations.
- **Target Mapping:** `0 = Not Dropout`, `1 = Dropout` (threshold `0.50`).

## Files
- `model.joblib` — 5 trained fold models + fold preprocessing stats + feature lists + metadata.
- `config.json` — Human-readable hyperparameters, feature names, target mapping, and library versions.
- `predict.py` — Standalone inference module.

## How to Load & Predict
```python
from traditional_ml_models.catboost.predict import load_bundle, predict_single

bundle = load_bundle()
result = predict_single(raw_36_feature_dict, bundle)
print(result)
```
