# Data Quality Analysis

## Automated Quality Audit (Verified Programmatically)
- **Missing Values:** `0` across all 36 features and the target column. No imputation is required on the training dataset.
- **Duplicate Rows:** `0` exact duplicate student records.
- **Data Types:** All 36 features are stored numerically (`int64` or `float64`), but **9 columns are nominal categorical codes** (e.g., `Course = 9238`, `Application mode = 17`) that must **not** be treated as continuous numbers.
- **Class Imbalance:** `Not Dropout` (`3,003`, `67.88%`) vs. `Dropout` (`1,421`, `32.12%`) — a moderate **2.11 : 1** ratio handled via stratified splitting, stratified 5-fold CV, and evaluation with Precision, Recall, F1, and ROC-AUC (not accuracy alone).

![Class Imbalance](../10_Visualizations/dataset/class_imbalance.png)
