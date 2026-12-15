# LightGBM (Best Overall Model)

## Configuration
- **Model:** `LGBMClassifier(n_estimators=1000, learning_rate=0.03, max_depth=4, num_leaves=20, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=1.0, cat_smooth=25.0, random_state=42)` with early stopping (`40` rounds on val fold).
- **5-Fold Total Training Time:** **`2.16s`**.

## Evaluation Results (Held-Out Test Set, `n = 885`)
- **5-Fold CV Accuracy:** `87.68%` | **CV ROC-AUC:** `0.9222`
- **Test Accuracy:** **`89.49%`** *(Highest)* | **Test ROC-AUC:** **`0.9386`** *(Highest)*
- **Dropout Class:** Precision `87.75%`, Recall **`78.17%`** *(Tied Highest)*, F1 **`0.8268`** *(Highest)*
- **Confusion Matrix:** `[[570, 31], [62, 222]]`

![LightGBM Confusion Matrix](../10_Visualizations/traditional_ml/cm_lightgbm.png)
![Tree Feature Importance](../10_Visualizations/traditional_ml/tree_feature_importance.png)
