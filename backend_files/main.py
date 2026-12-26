"""FastAPI application serving the two PyTorch Student Dropout neural networks."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from model_loader import registry
from schemas import (
    HealthResponse,
    ModelsResponse,
    PredictionResponse,
    StudentFeaturesRequest,
)
from services.prediction import (
    predict_ensemble,
    predict_lightgbm,
    predict_mlp,
    predict_tabular_resnet,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load both PyTorch models and preprocessing artifacts once at startup."""
    registry.load_all()
    yield


app = FastAPI(
    title="Student Dropout Prediction — Neural Network API",
    description=(
        "FastAPI backend serving two PyTorch binary classification neural networks "
        "(Regularized Tabular MLP and Entity-Embedding Residual Tabular Network) "
        "trained on the UCI 697 Student Dropout dataset (0 = Not Dropout, 1 = Dropout)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS configuration for local Next.js dev server + configurable production origin
allowed_origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
prod_origin = os.getenv("FRONTEND_ORIGIN", "").strip()
if prod_origin:
    for origin in prod_origin.split(","):
        cleaned = origin.strip()
        if cleaned and cleaned not in allowed_origins:
            allowed_origins.append(cleaned)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Check backend health and whether all models are loaded."""
    models_loaded = {
        "mlp": registry.is_loaded("mlp"),
        "tabular_resnet": registry.is_loaded("tabular_resnet"),
        "lightgbm": registry.is_loaded("lightgbm"),
        "ensemble": registry.is_loaded("ensemble"),
        "confirmed_lightgbm": registry.is_loaded("confirmed_lightgbm"),
        "confirmed_ensemble": registry.is_loaded("confirmed_ensemble"),
    }
    status = "ok" if all(models_loaded.values()) else "degraded"
    return HealthResponse(status=status, models_loaded=models_loaded)


@app.get("/models", response_model=ModelsResponse, tags=["System"])
def list_models() -> ModelsResponse:
    """Return the available neural network model identifiers."""
    return ModelsResponse(models=registry.available_models())


@app.post("/predict/mlp", response_model=PredictionResponse, tags=["Prediction"])
def predict_with_mlp(payload: StudentFeaturesRequest) -> PredictionResponse:
    """Predict student dropout risk using the Regularized Tabular MLP."""
    if not registry.is_loaded("mlp"):
        raise HTTPException(status_code=503, detail="MLP model is not loaded.")
    result = predict_mlp(payload.to_uci_record(), registry.get("mlp"))
    return PredictionResponse(**result)


@app.post("/predict/tabular-resnet", response_model=PredictionResponse, tags=["Prediction"])
def predict_with_tabular_resnet(payload: StudentFeaturesRequest) -> PredictionResponse:
    """Predict student dropout risk using the Entity-Embedding Residual Tabular Network."""
    if not registry.is_loaded("tabular_resnet"):
        raise HTTPException(status_code=503, detail="Tabular ResNet model is not loaded.")
    result = predict_tabular_resnet(payload.to_uci_record(), registry.get("tabular_resnet"))
    return PredictionResponse(**result)


@app.post("/predict/lightgbm", response_model=PredictionResponse, tags=["Prediction"])
def predict_with_lightgbm(payload: StudentFeaturesRequest) -> PredictionResponse:
    """Predict student dropout risk using the 5-fold LightGBM model (highest test accuracy)."""
    if not registry.is_loaded("lightgbm"):
        raise HTTPException(status_code=503, detail="LightGBM model is not loaded.")
    result = predict_lightgbm(payload.to_uci_record(), registry.get("lightgbm"))
    return PredictionResponse(**result)


@app.post("/predict/ensemble", response_model=PredictionResponse, tags=["Prediction"])
def predict_with_ensemble(payload: StudentFeaturesRequest) -> PredictionResponse:
    """Predict student dropout risk using the 4-model Weighted Ensemble (highest CV accuracy)."""
    if not registry.is_loaded("ensemble"):
        raise HTTPException(status_code=503, detail="Weighted Ensemble model is not loaded.")
    result = predict_ensemble(payload.to_uci_record(), registry.get("ensemble"))
    return PredictionResponse(**result)


@app.post(
    "/predict/confirmed/lightgbm",
    response_model=PredictionResponse,
    tags=["Prediction — Confirmed Outcomes (Dropout vs. Graduate)"],
)
def predict_confirmed_with_lightgbm(payload: StudentFeaturesRequest) -> PredictionResponse:
    """Predict Dropout vs. Graduate (3,630 confirmed students, 93.66% Test Acc) using 5-fold LightGBM."""
    if not registry.is_loaded("confirmed_lightgbm"):
        raise HTTPException(status_code=503, detail="Confirmed LightGBM model is not loaded.")
    result = predict_lightgbm(
        payload.to_uci_record(), registry.get("confirmed_lightgbm"), model_name="confirmed_lightgbm"
    )
    return PredictionResponse(**result)


@app.post(
    "/predict/confirmed/ensemble",
    response_model=PredictionResponse,
    tags=["Prediction — Confirmed Outcomes (Dropout vs. Graduate)"],
)
def predict_confirmed_with_ensemble(payload: StudentFeaturesRequest) -> PredictionResponse:
    """Predict Dropout vs. Graduate (3,630 confirmed students, 93.80% Test Acc) using 4-model Weighted Ensemble."""
    if not registry.is_loaded("confirmed_ensemble"):
        raise HTTPException(status_code=503, detail="Confirmed Ensemble model is not loaded.")
    result = predict_ensemble(
        payload.to_uci_record(), registry.get("confirmed_ensemble"), model_name="confirmed_ensemble"
    )
    return PredictionResponse(**result)
