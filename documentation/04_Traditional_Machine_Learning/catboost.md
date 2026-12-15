# CatBoost

## Configuration
- **Model:** `CatBoostClassifier(iterations=1000, learning_rate=0.035, depth=6, l2_leaf_reg=6.0, one_hot_max_size=10, loss_function='Logloss', random_seed=42)` with native `cat_features` and early stopping (`50` rounds).
- **5-Fold Total Training Time:** **`95.85s`**.

## Evaluation Results (Held-Out Test Set, `n = 885`)
- **5-Fold CV Accuracy:** `87.65%` | **CV ROC-AUC:** `0.9216`
- **Test Accuracy:** `89.04%` | **Test ROC-AUC:** `0.9364`
- **Dropout Class:** Precision `87.85%`, Recall `76.41%`, F1 `0.8173`
- **Confusion Matrix:** `[[571, 30], [67, 217]]`

![CatBoost Confusion Matrix](../10_Visualizations/traditional_ml/cm_catboost.png)
