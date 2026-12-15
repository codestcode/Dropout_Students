# Logistic Regression

## Configuration
- **Pipeline:** `ColumnTransformer(OneHotEncoder(handle_unknown='ignore', min_frequency=10), StandardScaler())` → `LogisticRegression(C=0.25, max_iter=2000, random_state=42)`
- **Validation:** 5-fold Stratified CV (`random_state=42`), 5-fold total training time: **`1.06s`**.

## Evaluation Results (Held-Out Test Set, `n = 885`)
- **5-Fold CV Accuracy:** `87.40%` | **CV ROC-AUC:** `0.9217`
- **Test Accuracy:** `89.15%` | **Test ROC-AUC:** `0.9339`
- **Dropout Class:** Precision `88.52%` *(highest precision of all 7 models)*, Recall `76.06%`, F1 `0.8182`
- **Confusion Matrix:** `[[573, 28], [68, 216]]`

![Logistic Regression Confusion Matrix](../10_Visualizations/traditional_ml/cm_logistic_regression.png)
