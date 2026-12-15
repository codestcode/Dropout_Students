# Final Model Selection

## Multi-Criteria Ranking Formula
$$\text{Composite Score} = 0.35 \cdot \text{Test ROC-AUC} + 0.30 \cdot \text{Dropout F1} + 0.20 \cdot \text{Test Acc} + 0.15 \cdot \text{CV Acc}$$

## Primary Selected Model: **5-Fold LightGBM**
- **Composite Score:** **`0.8871`** (#1 overall)
- **Why:** Leads on held-out Test Accuracy (`89.49%`), ROC-AUC (`0.9386`), Dropout Recall (`78.17%`), and Dropout F1 (`0.8268`), trains in `2.16s`, and serves in milliseconds with a single lightweight dependency.

## Deployed Multi-Model Suite in FastAPI
To support live comparison during the graduation defense, the FastAPI backend serves **4 verified models** under one API:
1. `POST /predict/lightgbm` *(Primary production recommendation)*
2. `POST /predict/ensemble` *(Highest 5-Fold CV Accuracy)*
3. `POST /predict/mlp` *(Best NN on ROC-AUC & CV)*
4. `POST /predict/tabular-resnet` *(Best NN on Test Accuracy & Dropout F1)*
