# Limitations

1. **Dataset Size & Geographic Scope:** 4,424 students from one Portuguese university limits direct transferability without local retraining.
2. **Unobserved External Factors:** Non-academic causes of withdrawal (health, family, employment) are absent from institutional records, explaining most False Negatives.
3. **Label Noise in `Enrolled`:** Treating currently enrolled students as `Not Dropout` inevitably includes some students who will withdraw in Year 2 or Year 3.
4. **SHAP Not Installed Locally:** Local Python 3.13 environment lacks `shap`, so tree interpretability relies on native gain/split importances.
