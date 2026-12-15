# Model Export Specification

All 7 trained models are exported as independent, notebook-free bundles:
- **Traditional ML (`traditional_ml_models/{lightgbm,xgboost,catboost,logistic_regression,ensemble}/`):** Serialized via `joblib.dump(..., compress=3)` with paired `config.json`, `predict.py`, and `README.md`.
- **PyTorch Neural Networks (`neural_network_backend/models/{mlp,tabular_resnet}/`):** Weights saved in `model.pth` (`torch.save`) and preprocessing state saved in `preprocessing.joblib` (`course_averages`, `overall_averages`, fitted `ColumnTransformer` / `StandardScaler` / `vocabs`, feature lists, target mapping, threshold, library versions).
- **Zero `__main__` Pickle Risk:** No notebook-defined classes are pickled, ensuring clean loading inside FastAPI.
