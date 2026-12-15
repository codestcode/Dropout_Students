# Complete 7-Model Comparison

| Model | Category | 5-Fold CV Acc | 5-Fold CV AUC | Test Acc | Test ROC-AUC | Dropout Prec | Dropout Rec | Dropout F1 | Not-Dropout F1 | Confusion Matrix | 5-Fold Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | Traditional ML | 87.68% | 0.9222 | 89.49% | 0.9386 | 87.75% | 78.17% | 0.8268 | 0.9246 | `[[570, 31], [62, 222]]` | 2.16s |
| **Weighted Ensemble** | Traditional ML | 87.85% | 0.9249 | 89.27% | 0.9382 | 87.65% | 77.46% | 0.8224 | 0.9231 | `[[570, 31], [64, 220]]` | 113.60s |
| **CatBoost** | Traditional ML | 87.65% | 0.9216 | 89.04% | 0.9364 | 87.85% | 76.41% | 0.8173 | 0.9217 | `[[571, 30], [67, 217]]` | 95.85s |
| **XGBoost** | Traditional ML | 87.62% | 0.9222 | 88.93% | 0.9341 | 86.05% | 78.17% | 0.8192 | 0.9202 | `[[565, 36], [62, 222]]` | 14.53s |
| **Logistic Regression** | Traditional ML | 87.40% | 0.9217 | 89.15% | 0.9339 | 88.52% | 76.06% | 0.8182 | 0.9227 | `[[573, 28], [68, 216]]` | 1.06s |
| **Regularized Tabular MLP** | Neural Network (PyTorch) | 87.26% | 0.9230 | 88.59% | 0.9368 | 85.88% | 77.11% | 0.8126 | 0.9180 | `[[565, 36], [65, 219]]` | 25.75s |
| **Entity-Embedding Tabular ResNet** | Neural Network (PyTorch) | 86.97% | 0.9151 | 88.81% | 0.9317 | 86.85% | 76.76% | 0.8150 | 0.9198 | `[[568, 33], [66, 218]]` | 44.91s |

### Metric Comparisons
![Metric Comparisons](../10_Visualizations/model_comparison/metric_comparisons.png)

### Combined ROC & Precision-Recall Curves
![Combined ROC Curve](../10_Visualizations/model_comparison/combined_roc_curve.png)
![Combined PR Curve](../10_Visualizations/model_comparison/combined_pr_curve.png)

### Model Comparison Heatmap & Weighted Ranking
![Model Comparison Heatmap](../10_Visualizations/model_comparison/model_comparison_heatmap.png)
![Final Model Ranking](../10_Visualizations/model_comparison/final_model_ranking.png)
