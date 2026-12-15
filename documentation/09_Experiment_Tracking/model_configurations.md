# Model Configurations Summary

- **Logistic Regression:** `C=0.25`, `max_iter=2000`, `OneHotEncoder(min_frequency=10)` + `StandardScaler()`, `random_state=42`.
- **LightGBM:** `n_estimators=1000`, `lr=0.03`, `max_depth=4`, `num_leaves=20`, `min_child_samples=20`, `subsample=0.8`, `colsample_bytree=0.7`, `reg_alpha=0.5`, `reg_lambda=1.0`, `cat_smooth=25.0`, early stopping `40`.
- **XGBoost:** `n_estimators=1000`, `lr=0.03`, `max_depth=3`, `min_child_weight=8.0`, `subsample=0.8`, `colsample_bytree=0.6`, `reg_alpha=0.5`, `reg_lambda=1.0`, `gamma=1.0`, `enable_categorical=True`, `tree_method='hist'`, early stopping `40`.
- **CatBoost:** `iterations=1000`, `lr=0.035`, `depth=6`, `l2_leaf_reg=6.0`, `one_hot_max_size=10`, `loss_function='Logloss'`, early stopping `50`.
- **Weighted Ensemble:** `0.35 * CatBoost + 0.25 * LightGBM + 0.25 * XGBoost + 0.15 * Logistic Regression`.
- **Regularized Tabular MLP (PyTorch):** `Linear(in,128)->BN->ReLU->Drop(0.30)->Linear(128,64)->BN->ReLU->Drop(0.20)->Linear(64,1)`, `BCEWithLogitsLoss`, `AdamW(lr=1e-3, wd=1e-4)`, `ReduceLROnPlateau`, batch `64`, early stopping `15`.
- **Entity-Embedding Tabular ResNet (PyTorch):** 9 `nn.Embedding` (`0=<UNK>`) + `StandardScaler` → `Linear(in,128)` → 2× `ResidualBlock(128, SiLU, Drop=0.25)` → `LayerNorm->SiLU->Linear(128,1)`, `BCEWithLogitsLoss`, `AdamW(lr=1e-3, wd=1e-3)`, `CosineAnnealingLR`, batch `64`, early stopping `15`.
