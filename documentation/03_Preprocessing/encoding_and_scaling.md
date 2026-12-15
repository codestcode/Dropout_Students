# Encoding and Scaling Strategy

| Model Family | Categorical Encoding (9 Columns) | Numerical/Binary Scaling (53 Columns) | Unseen Category Behavior |
| :--- | :--- | :--- | :--- |
| **LightGBM** | Native `pd.Categorical` (training-fold categories) | None required (tree splits are scale-invariant) | Mapped to `NaN` (handled natively) |
| **XGBoost** | Native `pd.Categorical` (`enable_categorical=True`) | None required | Mapped to `NaN` (handled natively) |
| **CatBoost** | String (`str`) via `cat_features` | None required | Handled via CatBoost prior statistics |
| **Logistic Regression** | `OneHotEncoder(handle_unknown='ignore', min_frequency=10)` | `StandardScaler()` | Ignored (all-zero vector) |
| **Regularized Tabular MLP** | `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` | `StandardScaler()` | Ignored (all-zero vector) |
| **Entity-Embedding Tabular ResNet** | Integer vocabulary (`0 = <UNK>`, `1..N = known`) → `nn.Embedding` | `StandardScaler()` | Safely mapped to index `0` (`<UNK>`) |

> **Inference Safety:** All categorical IDs are normalized via `normalize_cat_series()` (converting float-upcast IDs like `9238.0` back to `"9238"`) so inference never mismatches training categories.
