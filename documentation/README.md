# Student Dropout Prediction — Complete Academic Documentation

This folder contains the full academic and engineering documentation for the **Student Dropout Prediction** university graduation project, accompanying the comprehensive executable notebook [project_full_experiments.ipynb](../drafts/project_full_experiments.ipynb), exported traditional ML models (`traditional_ml_models/`), and FastAPI backend (`neural_network_backend/`).

## Table of Contents
1. **[01_Project_Overview](01_Project_Overview/project_introduction.md)** — Introduction, Problem Statement, Objectives, Scope & Limitations.
2. **[02_Dataset_Analysis](02_Dataset_Analysis/dataset_description.md)** — UCI 697 Description, 36-Feature Dictionary, Data Quality, EDA.
3. **[03_Preprocessing](03_Preprocessing/preprocessing_pipeline.md)** — Pipeline, Feature Engineering (36 → 62), Encoding & Scaling, Anti-Leakage Design.
4. **[04_Traditional_Machine_Learning](04_Traditional_Machine_Learning/lightgbm.md)** — Logistic Regression, LightGBM, XGBoost, CatBoost, Weighted Ensemble.
5. **[05_Neural_Networks](05_Neural_Networks/tabular_mlp.md)** — Regularized Tabular MLP & Entity-Embedding Tabular ResNet (PyTorch).
6. **[06_Model_Evaluation](06_Model_Evaluation/model_comparison.md)** — Methodology, Metrics, 7-Model Comparison, Error Analysis, Final Selection.
7. **[07_Deployment](07_Deployment/backend_architecture.md)** — Model Export, FastAPI Architecture, API Docs, Inference Workflow.
8. **[08_Research_and_Conclusions](08_Research_and_Conclusions/findings.md)** — Findings, Discussion, Limitations, Future Work.
9. **[09_Experiment_Tracking](09_Experiment_Tracking/experiment_log.md)** — Experiment Log, Configurations, Reproducibility.
10. **[10_Visualizations](10_Visualizations/)** — All 25 high-resolution PNG charts generated directly from code.

## Headline Results (Held-Out Test Set, `n = 885`, Binary `Dropout` vs. `Not Dropout`)
- **Best Overall Model:** **LightGBM** (`89.49%` Test Acc, `0.9386` ROC-AUC, `0.8268` Dropout F1, `2.16s` train time).
- **Best CV Ensemble:** **Weighted Ensemble** (`87.85%` 5-Fold CV Acc, `89.27%` Test Acc, `0.9382` ROC-AUC).
- **Neural Network 1 (Regularized Tabular MLP):** `88.59%` Test Acc, `0.9368` ROC-AUC, `0.8126` Dropout F1.
- **Neural Network 2 (Entity-Embedding Tabular ResNet):** `88.81%` Test Acc, `0.9317` ROC-AUC, `0.8150` Dropout F1.
