# Entity-Embedding Residual Tabular Network — Model Artifact Guide

## Files in This Folder
- `model.pth` — PyTorch checkpoint containing `architecture`, `n_folds` (`5`), `fold_configs` (`embedding_specs`, `num_numeric`, `hidden_dim`, `dropout` per fold), and `fold_state_dicts` (5 trained `EntityEmbeddingTabularResNet` weight dictionaries).
- `preprocessing.joblib` — Joblib bundle containing `raw_feature_names` (36 columns), `categorical_cols` (9 columns), `target_mapping` (`{0: "Not Dropout", 1: "Dropout"}`), `threshold` (`0.5`), `library_versions`, and `fold_preprocessors` (per-fold `course_averages`, `overall_averages`, categorical `vocabs` with `0` reserved for `<UNK>`, fitted `StandardScaler`, `numeric_cols`, and `engineered_cols`).

## How to Load and Run Inference
```python
from model_loader import ModelRegistry
from services.prediction import predict_tabular_resnet

registry = ModelRegistry()
registry.load_all()

# uci_record is a dict with the 36 exact UCI 697 column names
result = predict_tabular_resnet(uci_record, registry.get("tabular_resnet"))
print(result)
```

## Handling Unseen Categories
- Any categorical value not seen during a fold's training is automatically mapped to index `0` (`<UNK>`), preventing out-of-range embedding errors during production inference.
- Any unseen `Course` code falls back to the fold's `overall_averages` during feature engineering.
