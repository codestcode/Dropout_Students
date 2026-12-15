# Weighted Ensemble (Traditional ML)

## Blending Formula
Combines the 5-fold averaged probabilities of all 4 traditional ML models:
$$P(\text{Dropout}) = 0.35 \cdot P_{\text{CatBoost}} + 0.25 \cdot P_{\text{LightGBM}} + 0.25 \cdot P_{\text{XGBoost}} + 0.15 \cdot P_{\text{Logistic Regression}}$$

## Evaluation Results (Held-Out Test Set, `n = 885`)
- **5-Fold CV Accuracy:** **`87.85%`** *(Highest CV)* | **CV ROC-AUC:** **`0.9249`** *(Highest CV)*
- **Test Accuracy:** `89.27%` | **Test ROC-AUC:** `0.9382`
- **Dropout Class:** Precision `87.65%`, Recall `77.46%`, F1 `0.8224`
- **Confusion Matrix:** `[[570, 31], [64, 220]]`

![Weighted Ensemble Confusion Matrix](../10_Visualizations/traditional_ml/cm_weighted_ensemble.png)
![Traditional ML ROC Curves](../10_Visualizations/traditional_ml/traditional_roc_curves.png)
![Traditional ML PR Curves](../10_Visualizations/traditional_ml/traditional_pr_curves.png)
