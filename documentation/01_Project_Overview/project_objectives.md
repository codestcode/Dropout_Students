# Project Objectives

1. **Exploratory & Statistical Understanding:** Thoroughly inspect UCI 697 (`4,424` records, `36` features), verify data quality, and identify the strongest academic and financial drivers of dropout.
2. **Leakage-Free Feature Engineering & Preprocessing:** Design domain-informed features (`AcademicFeatureBuilder`: 36 → 62 features) and ensure every stateful transformation (course averages, scalers, encoders, embedding vocabularies) is fitted strictly inside each training fold.
3. **Comprehensive Traditional ML Benchmarking:** Train, tune, and compare 5 traditional ML models (`Logistic Regression`, `LightGBM`, `XGBoost`, `CatBoost`, `Weighted Ensemble`) under identical 5-fold Stratified CV.
4. **Two Distinct PyTorch Neural Networks:** Design, implement, train, and evaluate two complementary deep learning architectures (`Regularized Tabular MLP` and `Entity-Embedding Residual Tabular Network`) on the exact same split and features.
5. **Rigorous Evaluation & Error Analysis:** Compare all 7 models across Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrices, Training Time, and False Positive / False Negative profiles.
6. **Production-Ready FastAPI Deployment:** Export all models cleanly with preprocessing artifacts, verify `< 1e-5` prediction parity against the notebook, and serve them via FastAPI for Next.js frontend integration.
