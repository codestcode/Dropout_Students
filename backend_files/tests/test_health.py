"""Tests for /health and /models endpoints."""

from fastapi.testclient import TestClient

from main import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["models_loaded"] == {
            "mlp": True,
            "tabular_resnet": True,
            "lightgbm": True,
            "ensemble": True,
            "confirmed_lightgbm": True,
            "confirmed_ensemble": True,
        }


def test_models_endpoint():
    with TestClient(app) as client:
        response = client.get("/models")
        assert response.status_code == 200
        data = response.json()
        assert set(data["models"]) == {
            "mlp",
            "tabular_resnet",
            "lightgbm",
            "ensemble",
            "confirmed_lightgbm",
            "confirmed_ensemble",
        }
