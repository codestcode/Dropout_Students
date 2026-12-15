# Future Work

1. **Threshold & Cost-Sensitive Optimization:** Tune probability thresholds on OOF predictions for configurable advisor alert tiers (`Low / Medium / High` risk).
2. **Per-Student Explainability (SHAP):** Integrate TreeSHAP explanations into the FastAPI response so Next.js displays the top 3 reasons why a specific student was flagged.
3. **Hybrid Tree + Neural Stacking:** Combine LightGBM, CatBoost, and Regularized Tabular MLP in a calibrated stacking ensemble.
4. **Multi-Checkpoint Longitudinal Models:** Train separate models for Admission-time (before Sem 1), End-of-Sem-1, and End-of-Sem-2 checkpoints.
