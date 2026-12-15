# Student Dropout Prediction — Neural Network FastAPI Backend

Production-ready FastAPI backend serving **two PyTorch neural networks** trained on the UCI 697 Student Dropout dataset (`4,424` students, binary target: `0 = Not Dropout`, `1 = Dropout`):

1. **Regularized Tabular MLP** (`/predict/mlp`)
2. **Entity-Embedding Residual Tabular Network** (`/predict/tabular-resnet`)

## Project Structure

```text
neural_network_backend/
├── main.py                  # FastAPI app, CORS, startup model preload, endpoints
├── schemas.py               # Pydantic validation for all 36 input features & responses
├── model_loader.py          # PyTorch architectures + startup ModelRegistry
├── requirements.txt         # Pinned compatible Python dependencies
├── README.md                # Quick-start and usage guide
├── models/
│   ├── mlp/
│   │   ├── model.pth
│   │   ├── preprocessing.joblib
│   │   └── README.md
│   └── tabular_resnet/
│       ├── model.pth
│       ├── preprocessing.joblib
│       └── README.md
├── services/
│   ├── __init__.py
│   └── prediction.py        # Inference-time feature engineering & 5-fold prediction
├── tests/
│   ├── test_health.py       # /health and /models tests
│   ├── test_prediction.py   # Parity tests vs notebook, edge cases, 422 validation
│   └── parity_samples.json  # 10 held-out test records with exact notebook probabilities
└── documentation/
    ├── architecture.md
    ├── training_and_evaluation.md
    ├── api_integration.md
    └── plots/               # Loss curves, confusion matrices, ROC curves, comparison bar chart
```

## Running Locally

```powershell
cd "d:\habeba\habeba\new work of DOM\project-uni\neural_network_backend"
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Interactive Swagger UI: `http://localhost:8000/docs`

### Configuring Production CORS Origin
Local Next.js (`http://localhost:3000`) is allowed by default. For production, set `FRONTEND_ORIGIN`:

```powershell
$env:FRONTEND_ORIGIN="https://your-nextjs-app.vercel.app"
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Endpoints
- `GET http://localhost:8000/health`
- `GET http://localhost:8000/models`
- `POST http://localhost:8000/predict/mlp`
- `POST http://localhost:8000/predict/tabular-resnet`

## Running Tests
```powershell
cd "d:\habeba\habeba\new work of DOM\project-uni\neural_network_backend"
pytest -v
```
