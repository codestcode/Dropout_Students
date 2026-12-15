# Reproducibility Checklist

- **Python Version:** `3.13.1`
- **Core Packages:** `numpy==2.3.2`, `pandas==2.3.1`, `scikit-learn==1.9.1`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `catboost==1.2.10`, `torch==2.6.0+cpu`, `joblib==1.5.1`, `fastapi==0.115.11`, `pydantic==2.10.6`, `ucimlrepo==0.0.7`.
- **Dataset:** UCI ML Repository `id=697` (deterministic download).
- **Random Seeds:** `random_state=42` for train/test split, 5-fold CV, and all tree/linear models; `42 + fold` for MLP and `142 + fold` for Tabular ResNet with deterministic PyTorch settings.
- **Verification Commands:**
  - `python traditional_ml_models/verify_all_models.py` (10/10 parity for all 5 traditional models)
  - `pytest -v` inside `neural_network_backend/` (6/6 tests passing for all 4 API endpoints)
