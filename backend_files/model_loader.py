"""PyTorch neural network definitions and startup model loader for FastAPI."""

from pathlib import Path
from typing import Any

import joblib
import torch
import torch.nn as nn


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
TRADITIONAL_MODELS_DIR = BASE_DIR.parent / "traditional_ml_models"


class RegularizedTabularMLP(nn.Module):
    """Regularized Multi-Layer Perceptron for binary student dropout prediction."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ResidualBlock(nn.Module):
    """Pre-activation residual block with BatchNorm, SiLU, Dropout, and skip connection."""

    def __init__(self, dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class EntityEmbeddingTabularResNet(nn.Module):
    """Entity-Embedding Residual Network for tabular binary classification."""

    def __init__(
        self,
        embedding_specs: list[tuple[int, int]],
        num_numeric: int,
        hidden_dim: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(num_embeddings=num_cats, embedding_dim=emb_dim)
                for num_cats, emb_dim in embedding_specs
            ]
        )
        total_emb_dim = sum(emb_dim for _, emb_dim in embedding_specs)
        self.input_proj = nn.Linear(total_emb_dim + num_numeric, hidden_dim)
        self.res_block1 = ResidualBlock(dim=hidden_dim, dropout=dropout)
        self.res_block2 = ResidualBlock(dim=hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(emb_list + [x_num], dim=1)
        h = self.input_proj(x)
        h = self.res_block1(h)
        h = self.res_block2(h)
        return self.head(h).squeeze(-1)


class ModelRegistry:
    """Loads and caches both PyTorch neural networks and their preprocessing artifacts."""

    def __init__(self) -> None:
        self.bundles: dict[str, dict[str, Any]] = {}

    def load_all(self) -> None:
        self.bundles["mlp"] = self._load_mlp()
        self.bundles["tabular_resnet"] = self._load_tabular_resnet()
        self.bundles["lightgbm"] = self._load_lightgbm()
        self.bundles["ensemble"] = self._load_ensemble()
        self.bundles["confirmed_lightgbm"] = self._load_confirmed_lightgbm()
        self.bundles["confirmed_ensemble"] = self._load_confirmed_ensemble()

    def _load_lightgbm(self) -> dict[str, Any]:
        model_path = TRADITIONAL_MODELS_DIR / "lightgbm" / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"LightGBM artifact missing at {model_path}")
        return joblib.load(model_path)

    def _load_ensemble(self) -> dict[str, Any]:
        model_path = TRADITIONAL_MODELS_DIR / "ensemble" / "ensemble_bundle.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Weighted Ensemble artifact missing at {model_path}")
        bundle = joblib.load(model_path)
        # Compatibility shim if pickled with sklearn >=1.8 and loaded on sklearn 1.7.x
        for fold in bundle.get("components", {}).get("logistic_regression", []):
            clf = fold["model"].named_steps.get("clf")
            if clf is not None and not hasattr(clf, "multi_class"):
                clf.multi_class = "auto"
        return bundle

    def _load_confirmed_lightgbm(self) -> dict[str, Any]:
        model_path = TRADITIONAL_MODELS_DIR / "confirmed_lightgbm" / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Confirmed LightGBM artifact missing at {model_path}")
        return joblib.load(model_path)

    def _load_confirmed_ensemble(self) -> dict[str, Any]:
        model_path = TRADITIONAL_MODELS_DIR / "confirmed_ensemble" / "ensemble_bundle.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Confirmed Ensemble artifact missing at {model_path}")
        return joblib.load(model_path)

    def _load_mlp(self) -> dict[str, Any]:
        model_path = MODELS_DIR / "mlp" / "model.pth"
        prep_path = MODELS_DIR / "mlp" / "preprocessing.joblib"
        if not model_path.exists() or not prep_path.exists():
            raise FileNotFoundError(f"MLP artifacts missing in {MODELS_DIR / 'mlp'}")

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        prep = joblib.load(prep_path)

        models: list[RegularizedTabularMLP] = []
        for cfg, state in zip(checkpoint["fold_configs"], checkpoint["fold_state_dicts"]):
            model = RegularizedTabularMLP(input_dim=int(cfg["input_dim"]))
            model.load_state_dict(state)
            model.eval()
            models.append(model)

        return {"models": models, "preprocessing": prep}

    def _load_tabular_resnet(self) -> dict[str, Any]:
        model_path = MODELS_DIR / "tabular_resnet" / "model.pth"
        prep_path = MODELS_DIR / "tabular_resnet" / "preprocessing.joblib"
        if not model_path.exists() or not prep_path.exists():
            raise FileNotFoundError(
                f"Tabular ResNet artifacts missing in {MODELS_DIR / 'tabular_resnet'}"
            )

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        prep = joblib.load(prep_path)

        models: list[EntityEmbeddingTabularResNet] = []
        for cfg, state in zip(checkpoint["fold_configs"], checkpoint["fold_state_dicts"]):
            emb_specs = [(int(n), int(d)) for n, d in cfg["embedding_specs"]]
            model = EntityEmbeddingTabularResNet(
                embedding_specs=emb_specs,
                num_numeric=int(cfg["num_numeric"]),
                hidden_dim=int(cfg["hidden_dim"]),
                dropout=float(cfg["dropout"]),
            )
            model.load_state_dict(state)
            model.eval()
            models.append(model)

        return {"models": models, "preprocessing": prep}

    def is_loaded(self, name: str) -> bool:
        return name in self.bundles

    def get(self, name: str) -> dict[str, Any]:
        if name not in self.bundles:
            raise KeyError(f"Model '{name}' is not loaded.")
        return self.bundles[name]

    def available_models(self) -> list[str]:
        return list(self.bundles.keys())


registry = ModelRegistry()
