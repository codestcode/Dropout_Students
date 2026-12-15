# Error Analysis (False Positives & False Negatives)

## Misclassification Breakdown on Held-Out Test Set (`n = 885`)
- **LightGBM:** `31` False Positives (false alarms) and `62` False Negatives (missed dropouts) — total `93` errors (`10.51%`).
- **Regularized Tabular MLP:** `36` False Positives and `65` False Negatives — total `101` errors (`11.41%`).
- **Entity-Embedding Tabular ResNet:** `33` False Positives and `66` False Negatives — total `99` errors (`11.19%`).

## Why Do False Negatives Happen?
Error profiling in `project_full_experiments.ipynb` shows that **Missed Dropouts (FN)** have substantially higher Semester 1 & 2 approved courses and up-to-date tuition compared to **Caught Dropouts (TP)** — meaning these students withdrew despite decent early academic records (e.g., due to personal, medical, or external life events not captured in institutional data). Conversely, **False Positives (FP)** are largely struggling `Enrolled` students whose grades closely resemble dropouts.

![Error Analysis FP vs FN](../10_Visualizations/model_comparison/error_analysis_fp_fn.png)
