# XGBoost

## Configuration
- **Model:** `XGBClassifier(n_estimators=1000, learning_rate=0.03, max_depth=3, min_child_weight=8.0, subsample=0.8, colsample_bytree=0.6, reg_alpha=0.5, reg_lambda=1.0, gamma=1.0, max_cat_to_onehot=4, enable_categorical=True, eval_metric='logloss', early_stopping_rounds=40, tree_method='hist', random_state=42)`.
- **5-Fold Total Training Time:** **`14.53s`**.

## Evaluation Results (Held-Out Test Set, `n = 885`)
- **5-Fold CV Accuracy:** `87.62%` | **CV ROC-AUC:** `0.9222`
- **Test Accuracy:** `88.93%` | **Test ROC-AUC:** `0.9341`
- **Dropout Class:** Precision `86.05%`, Recall **`78.17%`** *(Tied Highest)*, F1 `0.8192`
- **Confusion Matrix:** `[[565, 36], [62, 222]]`

![XGBoost Confusion Matrix](../10_Visualizations/traditional_ml/cm_xgboost.png)
