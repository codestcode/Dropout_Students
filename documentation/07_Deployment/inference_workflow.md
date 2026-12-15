# Inference Workflow

1. **Request Validation:** Next.js sends a 36-field JSON payload to `POST /predict/{model}`; Pydantic validates types and ranges (returning HTTP `422` on invalid input).
2. **Column Mapping:** `StudentFeaturesRequest.to_uci_record()` maps `snake_case` keys to the exact 36 UCI 697 column names (including `'Nacionality'`).
3. **Fold-Wise Feature Engineering:** For each of the 5 folds, `build_engineered_features()` computes all 26 derived features using that fold's saved `course_averages` and `overall_averages` (never refitting).
4. **Model-Specific Preprocessing:** Applies each fold's saved `known_categories` / `OneHotEncoder` / `StandardScaler` / embedding `vocabs`.
5. **5-Fold Probability Averaging:** Runs inference (`model.eval()` + `torch.no_grad()` for PyTorch; `predict_proba[:, 1]` for trees), averages the 5 probabilities, applies `threshold = 0.50`, and returns the JSON response.
