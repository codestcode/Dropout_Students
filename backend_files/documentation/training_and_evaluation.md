# Training Procedure, Evaluation & Model Comparison

## 1. Experimental Setup & Anti-Leakage Protocol
- **Dataset:** UCI ML Repository `id=697` (*Predict Students' Dropout and Academic Success*), **4,424 students**, **36 raw features** (`0` missing values, `0` duplicates).
- **Binary Target:**
  - `0 = Not Dropout` (`Graduate + Enrolled`, 3,003 students — 67.88%)
  - `1 = Dropout` (`Dropout`, 1,421 students — 32.12%)
- **Train/Test Split:** Stratified 80/20 split (`random_state=42`) → **3,539 training** / **885 held-out test** (`601` Not Dropout, `284` Dropout).
- **Cross-Validation:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` inside the 3,539-student training set.
- **Zero Data Leakage:**
  - `AcademicFeatureBuilder` (course-level averages), `OneHotEncoder`, `StandardScaler`, and categorical embedding vocabularies are fitted **strictly inside each training fold**.
  - Early stopping (`patience=15`) and LR schedulers monitor **only the internal validation fold loss** — the 885-student test set is never used during training, tuning, or early stopping.
  - No oversampling was performed before splitting.

---

## 2. Training Configurations

| Setting | Model 1: Regularized Tabular MLP | Model 2: Entity-Embedding Tabular ResNet |
| :--- | :--- | :--- |
| Framework | PyTorch `2.6.0+cpu` | PyTorch `2.6.0+cpu` |
| Loss Function | `BCEWithLogitsLoss()` | `BCEWithLogitsLoss()` |
| Optimizer | `AdamW(lr=0.001, weight_decay=0.0001)` | `AdamW(lr=0.001, weight_decay=0.001)` |
| LR Scheduler | `ReduceLROnPlateau(factor=0.5, patience=5)` | `CosineAnnealingLR(T_max=100, eta_min=1e-5)` |
| Batch Size / Max Epochs | `64` / `100` | `64` / `100` |
| Early Stopping | `patience=15` (Val Loss, best state restored) | `patience=15` (Val Loss, best state restored) |
| Epochs Converged (5 folds) | `18, 20, 21, 21, 24` | `17, 18, 18, 21, 19` |
| Seeds | `42 + fold` (Python, NumPy, PyTorch) | `142 + fold` (Python, NumPy, PyTorch) |
| Decision Threshold | `0.50` (on averaged 5-fold sigmoid probability) | `0.50` (on averaged 5-fold sigmoid probability) |

---

## 3. Complete Performance Comparison (All Models — Identical Split & Features)

| Model | 5-Fold CV Acc | 5-Fold CV AUC | CV Dropout F1 | Test Acc | Test ROC-AUC | Dropout Prec | Dropout Rec | Dropout F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** *(Traditional ML)* | 87.68% | 0.9222 | 0.7955 | **89.49%** | **0.9386** | 87.75% | **78.17%** | **0.8268** |
| **Weighted Ensemble** *(Traditional ML)* | **87.85%** | **0.9249** | **0.7985** | 89.27% | 0.9382 | 87.65% | 77.46% | 0.8224 |
| **Regularized Tabular MLP (PyTorch)** | **87.26%** | **0.9230** | **0.7905** | 88.59% | **0.9368** | 85.88% | **77.11%** | 0.8126 |
| **CatBoost** *(Traditional ML)* | 87.65% | 0.9216 | 0.7928 | 89.04% | 0.9364 | 87.85% | 76.41% | 0.8173 |
| **XGBoost** *(Traditional ML)* | 87.62% | 0.9222 | 0.7959 | 88.93% | 0.9341 | 86.05% | **78.17%** | 0.8192 |
| **Logistic Regression** *(Traditional ML)* | 87.40% | 0.9217 | 0.7900 | 89.15% | 0.9339 | **88.52%** | 76.06% | 0.8182 |
| **Entity-Embedding Tabular ResNet (PyTorch)** | 86.97% | 0.9151 | 0.7865 | **88.81%** | 0.9317 | **86.85%** | 76.76% | **0.8150** |

---

## 4. Detailed Neural Network Results (Held-Out Test Set, `n = 885`)

### Model 1: Regularized Tabular MLP (PyTorch)
- **Not Dropout (`0`, support = 601):** Precision `89.68%`, Recall `94.01%`, F1 `0.9180`
- **Dropout (`1`, support = 284):** Precision `85.88%`, Recall `77.11%`, F1 `0.8126`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):**
  - True Negatives (`Not Dropout` correctly predicted): **565**
  - False Positives (`Not Dropout` flagged as `Dropout`): **36**
  - False Negatives (`Dropout` missed): **65**
  - True Positives (`Dropout` correctly caught): **219**

### Model 2: Entity-Embedding Tabular ResNet (PyTorch)
- **Not Dropout (`0`, support = 601):** Precision `89.59%`, Recall `94.51%`, F1 `0.9198`
- **Dropout (`1`, support = 284):** Precision `86.85%`, Recall `76.76%`, F1 `0.8150`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):**
  - True Negatives (`Not Dropout` correctly predicted): **568**
  - False Positives (`Not Dropout` flagged as `Dropout`): **33**
  - False Negatives (`Dropout` missed): **66**
  - True Positives (`Dropout` correctly caught): **218**

---

## 5. Which Neural Network Performed Better & Why?
Both PyTorch neural networks generalize cleanly (zero overfitting; test accuracy ~88.6–88.8% closely tracks CV accuracy ~87.0–87.3%) and are **competitive with gradient-boosted trees**:
- **Regularized Tabular MLP** is the **stronger overall ranking & cross-validation neural network**:
  - Higher **5-Fold CV Accuracy (`87.26%` vs. `86.97%`)**, higher **5-Fold CV ROC-AUC (`0.9230` vs. `0.9151` — actually surpassing LightGBM, CatBoost, XGBoost, and Logistic Regression on CV AUC!)**, higher **Test ROC-AUC (`0.9368` vs. `0.9317`)**, and slightly higher **Dropout Recall (`77.11%` vs. `76.76%`)**.
- **Entity-Embedding Tabular ResNet** achieved slightly higher **Test Accuracy (`88.81%` vs. `88.59%`)**, **Dropout Precision (`86.85%` vs. `85.88%`)**, and **Dropout F1 (`0.8150` vs. `0.8126`)** at the default `0.50` threshold, with 3 fewer false positives (`33` vs. `36`).
- **Why MLP edged out Tabular ResNet on CV & ROC-AUC:** With 3,539 training rows, the simpler 2-layer MLP has fewer parameters to fit than two 128-dim residual blocks + 9 embedding tables, giving slightly stronger probability ranking (ROC-AUC) across folds. On larger university datasets (50k+ students), entity embeddings typically gain a larger advantage.

---

## 6. Evaluation Plots
Generated directly by `binary_dropout_vs_not_dropout.ipynb` and saved in `documentation/plots/`:
- [nn_loss_curves.png](plots/nn_loss_curves.png) — Training vs. validation BCEWithLogitsLoss across all 5 folds.
- [nn_confusion_matrices.png](plots/nn_confusion_matrices.png) — Side-by-side held-out test confusion matrices.
- [nn_roc_curves.png](plots/nn_roc_curves.png) — ROC curves comparing MLP, Tabular ResNet, and LightGBM.
- [model_comparison.png](plots/model_comparison.png) — Bar chart comparing all 7 models across CV Accuracy, Test Accuracy, Test ROC-AUC, and Dropout F1.

---

## 7. Limitations & Possible Improvements
1. **Ambiguity of `Enrolled` Students:** Merging `Enrolled` (794 mid-degree students) into `Not Dropout` introduces label overlap with `Dropout`, creating a natural accuracy ceiling near ~89–90%.
2. **Recall vs. Precision Trade-off (`threshold = 0.50`):** At `0.50`, both neural networks achieve ~77% Dropout Recall. For an early-warning intervention system, lowering the decision threshold (e.g., to `0.35–0.40` tuned on OOF predictions) or adding `pos_weight` to `BCEWithLogitsLoss` can raise Dropout Recall if advisors prefer catching more at-risk students.
3. **Hybrid Deep + Tree Ensembling:** Because the Regularized Tabular MLP achieved `0.9230` CV ROC-AUC / `0.9368` Test ROC-AUC, blending it with LightGBM/CatBoost could further improve probability calibration.
