# Metrics Explanation

- **Accuracy:** Fraction of all predictions that are correct. Can appear inflated on imbalanced data.
- **Dropout Precision:** Of all students flagged as `Dropout`, what fraction actually dropped out? High precision avoids overwhelming advisors with false alarms.
- **Dropout Recall (Sensitivity):** Of all students who truly dropped out, what fraction did the model catch? Critical for early intervention.
- **Dropout F1-Score:** Harmonic mean of Dropout Precision and Dropout Recall.
- **ROC-AUC:** Probability that a randomly chosen true Dropout receives a higher risk score than a randomly chosen Not-Dropout — threshold-independent ranking quality.
- **Average Precision (PR-AUC):** Area under the Precision-Recall curve, especially informative under class imbalance.
