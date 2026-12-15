# Neural Network 1: Regularized Tabular MLP (PyTorch)

## Architecture
`Input (OneHotEncoder[9] + StandardScaler[53]) → Linear(in → 128) → BatchNorm1d → ReLU → Dropout(0.30) → Linear(128 → 64) → BatchNorm1d → ReLU → Dropout(0.20) → Linear(64 → 1)`

- **Loss:** `BCEWithLogitsLoss()` (sigmoid applied only at inference).
- **Optimizer & Scheduler:** `AdamW(lr=0.001, weight_decay=0.0001)` + `ReduceLROnPlateau(factor=0.5, patience=5)`.
- **Early Stopping:** `patience=15` monitoring internal validation fold loss; 5-fold total training time: **`25.75s`**.

## Evaluation Results (Held-Out Test Set, `n = 885`)
- **5-Fold CV Accuracy:** `87.26%` | **CV ROC-AUC:** `0.9230` *(Surpasses all 4 individual traditional ML models on CV AUC)*
- **Test Accuracy:** `88.59%` | **Test ROC-AUC:** `0.9368`
- **Dropout Class:** Precision `85.88%`, Recall `77.11%`, F1 `0.8126`
- **Confusion Matrix:** `[[565, 36], [65, 219]]`

![MLP Loss Curves](../10_Visualizations/neural_networks/mlp_loss_curves.png)
![NN Architecture Diagrams](../10_Visualizations/neural_networks/nn_architecture_diagrams.png)
![NN Confusion Matrices](../10_Visualizations/neural_networks/nn_confusion_matrices.png)
