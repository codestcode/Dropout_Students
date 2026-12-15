# FastAPI REST API Documentation

## Running Locally
```powershell
cd "d:\habeba\habeba\new work of DOM\project-uni\neural_network_backend"
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
- Swagger UI: `http://localhost:8000/docs`

## Endpoints
| Method | URL | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | Returns `{"status": "ok", "models_loaded": {"mlp": true, "tabular_resnet": true, "lightgbm": true, "ensemble": true}}` |
| `GET` | `/models` | Returns `{"models": ["mlp", "tabular_resnet", "lightgbm", "ensemble"]}` |
| `POST` | `/predict/lightgbm` | 5-Fold LightGBM prediction |
| `POST` | `/predict/ensemble` | 4-Model Weighted Ensemble prediction |
| `POST` | `/predict/mlp` | 5-Fold Regularized Tabular MLP prediction |
| `POST` | `/predict/tabular-resnet` | 5-Fold Entity-Embedding Tabular ResNet prediction |

See [neural_network_backend/documentation/api_integration.md](../../neural_network_backend/documentation/api_integration.md) for the complete 36-field sample JSON request and Next.js TypeScript client.
