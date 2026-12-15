# Backend Architecture (`neural_network_backend/`)

- `main.py` — FastAPI app, `lifespan` startup model loading, CORS for `http://localhost:3000` + `FRONTEND_ORIGIN`, and REST routes.
- `schemas.py` — Pydantic v2 validation for all 36 raw student features, binary bounds (`0/1`), non-negative unit counts, and `snake_case` → exact UCI column mapping.
- `model_loader.py` — PyTorch `RegularizedTabularMLP` & `EntityEmbeddingTabularResNet` definitions plus singleton `ModelRegistry` loading all 4 deployed models once at startup.
- `services/prediction.py` — Exact 36 → 62 inference feature builder, categorical normalization, 5-fold probability averaging, and response formatting.
- `tests/` — Automated `pytest` suite verifying `/health`, `/models`, `< 1e-5` notebook parity across all 4 models, zero-unit/unseen-category edge cases, and HTTP `422` validation.

![Deployment Architecture](../10_Visualizations/deployment/deployment_architecture.png)
