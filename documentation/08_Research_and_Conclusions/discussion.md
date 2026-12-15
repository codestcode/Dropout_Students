# Discussion

- **Trade-Off Between Precision and Recall:** At `threshold = 0.50`, all 7 models achieve high Dropout Precision (`85.9%–88.5%`) and moderate-high Dropout Recall (`76.1%–78.2%`). In an early-warning advising system, missing a true dropout (FN) is usually costlier than sending a supportive check-in email to a borderline student (FP), so universities may choose to lower the decision threshold to `0.35–0.40`.
- **Single Model vs. Ensemble:** While the 4-model Weighted Ensemble improves 5-fold CV stability (`87.85%` vs. `87.68%`), a single 5-fold LightGBM model delivers equal or higher held-out test metrics with a fraction of the memory footprint and latency.
- **MLP vs. Entity-Embedding ResNet:** On 3,539 training rows, the simpler 2-layer MLP achieved slightly stronger ROC-AUC, while Entity-Embedding ResNet achieved slightly higher Test Accuracy and F1 with cleaner native handling of unseen categories.
