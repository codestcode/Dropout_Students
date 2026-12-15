# Neural Network 2: Entity-Embedding Residual Tabular Network (PyTorch)

## Architecture
- **Entity Embeddings:** 9 dedicated `nn.Embedding` layers for the 9 categorical features (`0` reserved for `<UNK>` unseen categories; `emb_dim = min(16, max(4, (n_cats+1)//2))`).
- **Numerical Stream:** `StandardScaler()` on the 53 numerical/binary engineered features.
- **Residual Backbone:** Concatenation → `Linear(total_dim → 128)` → **2 Residual Blocks** (`BatchNorm1d → SiLU → Dropout(0.25) → Linear(128) → BatchNorm1d → SiLU → Dropout(0.25) → Linear(128) + Skip`) → `LayerNorm(128) → SiLU → Linear(128 → 1)`.
- **Loss & Optimization:** `BCEWithLogitsLoss()`, `AdamW(lr=0.001, weight_decay=0.001)`, `CosineAnnealingLR(T_max=100)`, Early Stopping (`patience=15`); 5-fold total training time: **`44.91s`**.

## Evaluation Results (Held-Out Test Set, `n = 885`)
- **5-Fold CV Accuracy:** `86.97%` | **CV ROC-AUC:** `0.9151`
- **Test Accuracy:** `88.81%` | **Test ROC-AUC:** `0.9317`
- **Dropout Class:** Precision `86.85%`, Recall `76.76%`, F1 `0.8150`
- **Confusion Matrix:** `[[568, 33], [66, 218]]`

![ResNet Loss Curves](../10_Visualizations/neural_networks/resnet_loss_curves.png)
![NN ROC Curves](../10_Visualizations/neural_networks/nn_roc_curves.png)
![NN PR Curves](../10_Visualizations/neural_networks/nn_pr_curves.png)
