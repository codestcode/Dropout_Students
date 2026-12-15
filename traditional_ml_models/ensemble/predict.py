"""Standalone inference loader for the exported 5-Fold Weighted Ensemble Student Dropout model."""

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from feature_engineering import build_engineered_features, normalize_cat_series

MODEL_FILE = Path(__file__).resolve().parent / "ensemble_bundle.joblib"


def load_bundle() -> dict:
    return joblib.load(MODEL_FILE)


def _predict_tree_component(raw_df: pd.DataFrame, folds: list[dict], cat_cols: list[str], eng_cols: list[str]) -> float:
    probs = []
    for fold in folds:
        X_eng = build_engineered_features(raw_df, fold["course_averages"], fold["overall_averages"])
        for col in cat_cols:
            X_eng[col] = pd.Categorical(normalize_cat_series(X_eng[col]), categories=fold["known_categories"][col])
        X_eng = X_eng[eng_cols]
        probs.append(float(fold["model"].predict_proba(X_eng)[0, 1]))
    return float(np.mean(probs))


def _predict_str_component(raw_df: pd.DataFrame, folds: list[dict], cat_cols: list[str], eng_cols: list[str]) -> float:
    probs = []
    for fold in folds:
        X_eng = build_engineered_features(raw_df, fold["course_averages"], fold["overall_averages"])
        for col in cat_cols:
            X_eng[col] = normalize_cat_series(X_eng[col])
        X_eng = X_eng[eng_cols]
        probs.append(float(fold["model"].predict_proba(X_eng)[0, 1]))
    return float(np.mean(probs))


def predict_single(raw_record: dict, bundle: dict | None = None) -> dict:
    """Predict dropout risk using the exact 4-model weighted ensemble from the notebook."""
    if bundle is None:
        bundle = load_bundle()
    raw_df = pd.DataFrame([raw_record])[bundle["raw_feature_names"]]
    cat_cols = bundle["categorical_cols"]
    eng_cols = bundle["engineered_feature_names"]
    comps = bundle["components"]
    weights = bundle["weights"]

    comp_probs = {
        "lightgbm": _predict_tree_component(raw_df, comps["lightgbm"], cat_cols, eng_cols),
        "xgboost": _predict_tree_component(raw_df, comps["xgboost"], cat_cols, eng_cols),
        "catboost": _predict_str_component(raw_df, comps["catboost"], cat_cols, eng_cols),
        "logistic_regression": _predict_str_component(raw_df, comps["logistic_regression"], cat_cols, eng_cols),
    }

    blended_prob = float(sum(weights[k] * comp_probs[k] for k in weights))
    pred_class = int(blended_prob >= bundle["threshold"])
    return {
        "model": "ensemble",
        "predicted_class": pred_class,
        "predicted_label": bundle["target_mapping"][pred_class],
        "dropout_probability": round(blended_prob, 6),
        "not_dropout_probability": round(1.0 - blended_prob, 6),
        "threshold": float(bundle["threshold"]),
        "component_probabilities": {k: round(v, 6) for k, v in comp_probs.items()},
    }
