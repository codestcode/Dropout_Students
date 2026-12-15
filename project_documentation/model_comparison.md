# Complete Model Comparison — Traditional ML vs. PyTorch Neural Networks

## Experimental Baseline (100% Comparable Across All 7 Models)
All 7 models below were trained and evaluated on the **exact same dataset, target, split, and feature engineering**:
- **Dataset:** UCI ML Repository `id=697` (*Predict Students' Dropout and Academic Success*), **4,424 students**, **36 raw features** (`0` missing values).
- **Binary Target:** `0 = Not Dropout` (`Graduate + Enrolled`, 3,003 students) vs. `1 = Dropout` (1,421 students).
- **Train/Test Split:** Stratified 80/20 (`random_state=42`) → **3,539 train** / **885 held-out test** (`601` Not Dropout, `284` Dropout).
- **Cross-Validation:** 5-fold Stratified CV (`random_state=42`) with `AcademicFeatureBuilder` (36 → **62 features**) fitted strictly inside each training fold.
- **Decision Threshold:** `0.50` on averaged 5-fold Dropout probability.

---

## Unified Performance Comparison Table

| Model | Category | 5-Fold CV Acc | 5-Fold CV AUC | Test Acc | Test ROC-AUC | Dropout Prec | Dropout Rec | Dropout F1 | Not-Dropout F1 | Confusion Matrix `[[TN,FP],[FN,TP]]` | 5-Fold Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | Traditional ML | 87.68% | 0.9222 | **89.49%** | **0.9386** | 87.75% | **78.17%** | **0.8268** | **0.9246** | `[[570, 31], [62, 222]]` | `3.35s` |
| **Weighted Ensemble** | Traditional ML | **87.85%** | **0.9249** | 89.27% | 0.9382 | 87.65% | 77.46% | 0.8224 | 0.9231 | `[[570, 31], [64, 220]]` | `138.75s`* |
| **Regularized Tabular MLP** | Neural Network (PyTorch) | 87.26% | 0.9230 | 88.59% | 0.9368 | 85.88% | 77.11% | 0.8126 | 0.9180 | `[[565, 36], [65, 219]]` | *Not separately timed*** |
| **CatBoost** | Traditional ML | 87.65% | 0.9216 | 89.04% | 0.9364 | 87.85% | 76.41% | 0.8173 | 0.9217 | `[[571, 30], [67, 217]]` | `117.77s` |
| **XGBoost** | Traditional ML | 87.62% | 0.9222 | 88.93% | 0.9341 | 86.05% | **78.17%** | 0.8192 | 0.9202 | `[[565, 36], [62, 222]]` | `16.04s` |
| **Logistic Regression** | Traditional ML | 87.40% | 0.9217 | 89.15% | 0.9339 | **88.52%** | 76.06% | 0.8182 | 0.9227 | `[[573, 28], [68, 216]]` | **`1.59s`** |
| **Entity-Embedding Tabular ResNet** | Neural Network (PyTorch) | 86.97% | 0.9151 | 88.81% | 0.9317 | 86.85% | 76.76% | 0.8150 | 0.9198 | `[[568, 33], [66, 218]]` | *Not separately timed*** |

*\*Weighted Ensemble training time (`138.75s`) is the sum of its 4 component models (`CatBoost + XGBoost + LightGBM + Logistic Regression`).*  
*\*\*The two PyTorch neural networks were trained together inside `binary_dropout_vs_not_dropout.ipynb` (CPU, ~17–24 epochs/fold with early stopping); individual wall-clock timers were not recorded during that notebook run and are intentionally not fabricated.*

---

## Key Takeaways for Defense Presentation
1. **Best Overall Single Model:** **LightGBM** achieved the highest held-out **Test Accuracy (`89.49%`)**, **Test ROC-AUC (`0.9386`)**, **Dropout Recall (`78.17%`)**, and **Dropout F1 (`0.8268`)** in just **`3.35s`** of total 5-fold training time.
2. **Best Cross-Validation Stability:** **Weighted Ensemble** (`0.35 CatBoost + 0.25 LightGBM + 0.25 XGBoost + 0.15 LR`) achieved the highest **5-Fold CV Accuracy (`87.85%`)** and **5-Fold CV ROC-AUC (`0.9249`)**.
3. **Strong Neural Network Competitiveness:**
   - **Regularized Tabular MLP** achieved `0.9230` 5-Fold CV ROC-AUC (surpassing all 4 individual traditional ML models on CV AUC!) and `0.9368` Test ROC-AUC.
   - **Entity-Embedding Tabular ResNet** achieved `88.81%` Test Accuracy and `0.8150` Dropout F1, with native `<UNK>` handling for unseen categorical codes.
4. **Other Notebooks in Workspace (Not Directly Comparable — Different Target Definitions):**
   - `project.ipynb`: **3-class** (`Dropout`, `Enrolled`, `Graduate`) → `78.42%` Test Accuracy (10-fold CV ensemble).
   - `binary_dropout_vs_graduate.ipynb`: **Binary on confirmed outcomes only** (`3,630` students, excluding `794` `Enrolled`) → `93.80%` Test Accuracy (`0.9763` ROC-AUC).

---

## Related Plots
- [nn_loss_curves.png](../neural_network_backend/documentation/plots/nn_loss_curves.png)
- [nn_confusion_matrices.png](../neural_network_backend/documentation/plots/nn_confusion_matrices.png)
- [nn_roc_curves.png](../neural_network_backend/documentation/plots/nn_roc_curves.png)
- [model_comparison.png](../neural_network_backend/documentation/plots/model_comparison.png)
