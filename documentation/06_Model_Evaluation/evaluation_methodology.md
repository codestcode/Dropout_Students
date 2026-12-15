# Evaluation Methodology

- **Holdout Test Set:** 20% stratified split (`885` students: `601` Not Dropout, `284` Dropout) locked away until final evaluation.
- **5-Fold Stratified Cross-Validation:** Out-of-fold (OOF) predictions across all `3,539` training students provide an unbiased generalization estimate.
- **Probability Averaging:** For every model, test-set probability is the mean of its 5 fold models' predicted probabilities, thresholded at `0.50`.
- **Note on SHAP:** `shap` is not installed in the local Python 3.13 environment, so tree interpretability is provided via native 5-fold averaged feature importances (LightGBM, XGBoost, CatBoost) rather than fabricated SHAP plots.
