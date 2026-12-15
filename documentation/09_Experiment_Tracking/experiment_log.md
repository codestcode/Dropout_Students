# Experiment Log

| Exp # | Notebook / Source | Task Definition | Dataset Size | Best Model | Best Test Accuracy | Notes |
| :---: | :--- | :--- | :---: | :--- | :---: | :--- |
| 1 | `drafts/project.ipynb` (Sec 10) | 3-Class (`Graduate/Dropout/Enrolled`), 36 raw features | 4,424 | CatBoost (Baseline) | `77.40%` | 9 baselines incl. sklearn MLP (`70.06%`) |
| 2 | `drafts/project.ipynb` (Sec 12) | 3-Class, `CleanAcademicFE` + 10-Fold CV | 4,424 | 5-Model Weighted Ensemble | `78.42%` | `Enrolled` recall remained `41%` |
| 3 | `drafts/enrolled_boost_experiments.ipynb` | 3-Class with `class_weight='balanced'` & threshold boosts | 4,424 | Class-Balanced Ensemble | `75.59%` (`72.89%` Bal Acc) | Raised `Enrolled` recall `42% -> 65%` |
| 4 | `drafts/binary_dropout_vs_graduate.ipynb` | Binary (`Dropout` vs. `Graduate`, confirmed only) | 3,630 | Weighted Ensemble | `93.80%` (`0.9763` AUC) | Excludes 794 `Enrolled` rows |
| 5 | `drafts/binary_dropout_vs_not_dropout.ipynb` & `drafts/project_full_experiments.ipynb` | **Primary Binary (`Dropout` vs. `Not Dropout`)**, 62 features, 5-Fold CV | **4,424** | **LightGBM** | **`89.49%`** (`0.9386` AUC) | All 5 traditional ML + 2 PyTorch NNs compared fairly |
