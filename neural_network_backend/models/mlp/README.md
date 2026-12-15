# Regularized Tabular MLP — Model Artifact Guide

## Files in This Folder
- `model.pth` — PyTorch checkpoint containing `architecture`, `n_folds` (`5`), `fold_configs` (`input_dim` per fold), and `fold_state_dicts` (5 trained `RegularizedTabularMLP` weight dictionaries).
- `preprocessing.joblib` — Joblib bundle containing `raw_feature_names` (36 columns), `categorical_cols` (9 columns), `target_mapping` (`{0: "Not Dropout", 1: "Dropout"}`), `threshold` (`0.5`), `library_versions`, and `fold_preprocessors` (per-fold `course_averages`, `overall_averages`, fitted `ColumnTransformer` with `OneHotEncoder` + `StandardScaler`, `numeric_cols`, and `engineered_cols`).

## How to Load and Run Inference
```python
from model_loader import ModelRegistry
from services.prediction import predict_mlp

registry = ModelRegistry()
registry.load_all()

# uci_record is a dict with the 36 exact UCI 697 column names
result = predict_mlp(uci_record, registry.get("mlp"))
print(result)
```

## Notes
- Always call `model.eval()` and wrap inference in `torch.no_grad()` so `BatchNorm1d` uses running statistics and `Dropout` is disabled.
- Sigmoid is applied only at inference time because the model was trained with `BCEWithLogitsLoss`.
