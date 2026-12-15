# Weighted Ensemble — Binary Student Dropout Model (`Dropout` vs. `Not Dropout`)

## How It Works
Blends the 5-fold averaged dropout probabilities from all **4 trained traditional ML models** using the exact notebook weights:
- **CatBoost:** `0.35`
- **LightGBM:** `0.25`
- **XGBoost:** `0.25`
- **Logistic Regression:** `0.15`

$$\text{P}(\text{Dropout}) = 0.35 \cdot P_{\text{CatBoost}} + 0.25 \cdot P_{\text{LightGBM}} + 0.25 \cdot P_{\text{XGBoost}} + 0.15 \cdot P_{\text{LR}}$$

- **Target Mapping:** `0 = Not Dropout`, `1 = Dropout` (threshold `0.50`).

## Files
- `ensemble_bundle.joblib` — Self-contained bundle holding all 4 component models (20 fold models total), all fold preprocessing stats, exact weights, feature order, and metadata.
- `config.json` — Human-readable weights, component list, feature names, and library versions.
- `predict.py` — Standalone inference module returning both the blended prediction and each component's probability.

## How to Load & Predict
```python
from traditional_ml_models.ensemble.predict import load_bundle, predict_single

bundle = load_bundle()
result = predict_single(raw_36_feature_dict, bundle)
print(result)
```
