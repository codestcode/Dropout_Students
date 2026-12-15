# Data Leakage Prevention

Strict anti-leakage discipline was enforced throughout all experiments:
1. **Split First:** `train_test_split(..., test_size=0.2, random_state=42, stratify=y_bin)` executes before any transformation.
2. **Fold-Scoped Fitting:** Inside each of the 5 CV folds, `AcademicFeatureBuilder.fit()`, `OneHotEncoder.fit()`, `StandardScaler.fit()`, `known_categories`, and embedding `vocabs` are computed **only on `train_idx`**, never on `val_idx` or `X_test_raw`.
3. **No Test-Set Early Stopping:** All gradient-boosted trees and PyTorch neural networks monitor **only the internal validation fold (`val_idx`)** for early stopping and LR scheduling.
4. **No Pre-Split Resampling:** No oversampling/SMOTE was applied before train/test splitting.
5. **Production Inference:** FastAPI loads saved fold statistics and scalers from disk — it never calls `.fit()` on incoming student requests.
