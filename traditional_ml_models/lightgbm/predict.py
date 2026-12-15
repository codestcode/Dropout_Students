"""Standalone inference loader for the exported 5-Fold LightGBM Student Dropout model."""

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from feature_engineering import build_engineered_features, normalize_cat_series

MODEL_FILE = Path(__file__).resolve().parent / "model.joblib"


def load_bundle() -> dict:
    return joblib.load(MODEL_FILE)


def predict_single(raw_record: dict, bundle: dict | None = None) -> dict:
    """Predict dropout risk from a dict of the 36 original UCI 697 features."""
    if bundle is None:
        bundle = load_bundle()
    raw_df = pd.DataFrame([raw_record])[bundle["raw_feature_names"]]
    cat_cols = bundle["categorical_cols"]
    eng_cols = bundle["engineered_feature_names"]

    fold_probs = []
    for fold in bundle["folds"]:
        X_eng = build_engineered_features(raw_df, fold["course_averages"], fold["overall_averages"])
        for col in cat_cols:
            X_eng[col] = pd.Categorical(normalize_cat_series(X_eng[col]), categories=fold["known_categories"][col])
        X_eng = X_eng[eng_cols]
        fold_probs.append(float(fold["model"].predict_proba(X_eng)[0, 1]))

    prob = float(np.mean(fold_probs))
    pred_class = int(prob >= bundle["threshold"])
    return {
        "model": "lightgbm",
        "predicted_class": pred_class,
        "predicted_label": bundle["target_mapping"][pred_class],
        "dropout_probability": round(prob, 6),
        "not_dropout_probability": round(1.0 - prob, 6),
        "threshold": float(bundle["threshold"]),
    }
