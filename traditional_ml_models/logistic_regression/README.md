# Logistic Regression — Binary Student Dropout Model (`Dropout` vs. `Not Dropout`)

## How It Works
- **Algorithm:** 5-fold Stratified CV Scikit-learn `Pipeline`:
  - `ColumnTransformer`: `OneHotEncoder(handle_unknown='ignore', min_frequency=10)` on the 9 categorical columns + `StandardScaler()` on the 53 numerical/binary/engineered columns.
  - `LogisticRegression(C=0.25, max_iter=2000, random_state=42)`.
- **Features:** Accepts the **36 original UCI 697 features** and computes **26 engineered features** (total **62 features**) using fold-specific `course_averages` and `overall_averages`.
- **Target Mapping:** `0 = Not Dropout`, `1 = Dropout` (threshold `0.50`).

## Files
- `model.joblib` — 5 trained fold pipelines (with fitted encoders & scalers) + fold course averages + metadata.
- `config.json` — Human-readable hyperparameters, feature names, target mapping, and library versions.
- `predict.py` — Standalone inference module.

## How to Load & Predict
```python
from traditional_ml_models.logistic_regression.predict import load_bundle, predict_single

bundle = load_bundle()
result = predict_single(raw_36_feature_dict, bundle)
print(result)
```
