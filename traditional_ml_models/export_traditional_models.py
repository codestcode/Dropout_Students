"""Reproducibly trains and exports all 5 traditional ML models from binary_dropout_vs_not_dropout.ipynb."""

import json
import pathlib
import time
import warnings

warnings.filterwarnings("ignore")

import catboost
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ucimlrepo import fetch_ucirepo
from xgboost import XGBClassifier

from feature_engineering import build_engineered_features


CATEGORICAL_COLS = [
    "Marital Status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

ENSEMBLE_WEIGHTS = {
    "catboost": 0.35,
    "lightgbm": 0.25,
    "xgboost": 0.25,
    "logistic_regression": 0.15,
}

CLASS_NAMES = ["Not Dropout", "Dropout"]
TARGET_MAPPING = {0: "Not Dropout", 1: "Dropout"}
THRESHOLD = 0.5


def fit_course_averages(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Exact replica of AcademicFeatureBuilder.fit() strictly on training fold."""
    temp = df.copy()
    temp["total_approved"] = (
        temp["Curricular units 1st sem (approved)"] + temp["Curricular units 2nd sem (approved)"]
    )
    course_averages = temp.groupby("Course").agg(
        avg_sem2_approved=("Curricular units 2nd sem (approved)", "mean"),
        avg_sem2_grade=("Curricular units 2nd sem (grade)", "mean"),
        avg_total_approved=("total_approved", "mean"),
    )
    overall_averages = course_averages.mean()
    return course_averages, overall_averages


def format_categories(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], dict[str, list[str]]]:
    """Exact replica of format_categories() from binary_dropout_vs_not_dropout.ipynb."""
    train_str, val_str, test_str = train_df.copy(), val_df.copy(), test_df.copy()
    train_cat, val_cat, test_cat = train_df.copy(), val_df.copy(), test_df.copy()
    known_cats_map: dict[str, list[str]] = {}

    for col in CATEGORICAL_COLS:
        train_str[col] = train_str[col].astype(str)
        val_str[col] = val_str[col].astype(str)
        test_str[col] = test_str[col].astype(str)

        known_cats = pd.Index(train_str[col].unique())
        known_cats_map[col] = known_cats.tolist()
        train_cat[col] = pd.Categorical(train_str[col], categories=known_cats)
        val_cat[col] = pd.Categorical(val_str[col], categories=known_cats)
        test_cat[col] = pd.Categorical(test_str[col], categories=known_cats)

    return (train_cat, val_cat, test_cat), (train_str, val_str, test_str), known_cats_map


def compute_metrics(name: str, y_train, y_test, oof_p, test_p, train_seconds: float) -> dict:
    cv_pred = (oof_p >= THRESHOLD).astype(int)
    te_pred = (test_p >= THRESHOLD).astype(int)
    rep = classification_report(y_test, te_pred, target_names=CLASS_NAMES, output_dict=True)
    cm = confusion_matrix(y_test, te_pred)
    return {
        "Model": name,
        "CV Accuracy": float(accuracy_score(y_train, cv_pred)),
        "CV ROC-AUC": float(roc_auc_score(y_train, oof_p)),
        "CV Dropout F1": float(f1_score(y_train, cv_pred)),
        "Test Accuracy": float(accuracy_score(y_test, te_pred)),
        "Test ROC-AUC": float(roc_auc_score(y_test, test_p)),
        "Dropout Precision": float(rep["Dropout"]["precision"]),
        "Dropout Recall": float(rep["Dropout"]["recall"]),
        "Dropout F1": float(rep["Dropout"]["f1-score"]),
        "Not Dropout Precision": float(rep["Not Dropout"]["precision"]),
        "Not Dropout Recall": float(rep["Not Dropout"]["recall"]),
        "Not Dropout F1": float(rep["Not Dropout"]["f1-score"]),
        "Confusion Matrix": cm.tolist(),
        "Training Time (s)": round(float(train_seconds), 2),
    }


def main():
    base_dir = pathlib.Path(__file__).resolve().parent
    dataset = fetch_ucirepo(id=697)
    X_raw = dataset.data.features.copy()
    y_raw = dataset.data.targets.iloc[:, 0].copy()

    X_bin = X_raw.copy()
    y_bin = (y_raw == "Dropout").astype(int).values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_bin, y_bin, test_size=0.2, random_state=42, stratify=y_bin
    )
    raw_feature_names = list(X_train_raw.columns)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_probs = {k: np.zeros(len(X_train_raw)) for k in ["lightgbm", "xgboost", "catboost", "logistic_regression"]}
    test_probs = {k: np.zeros(len(X_test_raw)) for k in oof_probs}
    train_times = {k: 0.0 for k in oof_probs}

    folds_lgb, folds_xgb, folds_cat, folds_lr = [], [], [], []
    engineered_feature_names = None

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_raw, y_train), 1):
        course_avg, overall_avg = fit_course_averages(X_train_raw.iloc[train_idx])
        X_tr = build_engineered_features(X_train_raw.iloc[train_idx], course_avg, overall_avg)
        X_va = build_engineered_features(X_train_raw.iloc[val_idx], course_avg, overall_avg)
        X_te = build_engineered_features(X_test_raw, course_avg, overall_avg)
        engineered_feature_names = list(X_tr.columns)

        (X_tr_cat, X_va_cat, X_te_cat), (X_tr_str, X_va_str, X_te_str), known_cats = format_categories(
            X_tr, X_va, X_te
        )
        y_tr, y_va = y_train[train_idx], y_train[val_idx]

        # 1. LightGBM
        t0 = time.perf_counter()
        lgb_model = LGBMClassifier(
            n_estimators=1000, learning_rate=0.03, max_depth=4, num_leaves=20,
            min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=0.5, reg_lambda=1.0, cat_smooth=25.0, random_state=42, n_jobs=-1, verbosity=-1,
        )
        lgb_model.fit(X_tr_cat, y_tr, eval_set=[(X_va_cat, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
        train_times["lightgbm"] += time.perf_counter() - t0
        oof_probs["lightgbm"][val_idx] = lgb_model.predict_proba(X_va_cat)[:, 1]
        test_probs["lightgbm"] += lgb_model.predict_proba(X_te_cat)[:, 1] / 5.0
        folds_lgb.append({
            "model": lgb_model,
            "course_averages": course_avg.copy(),
            "overall_averages": overall_avg.copy(),
            "known_categories": known_cats,
        })

        # 2. XGBoost
        t0 = time.perf_counter()
        xgb_model = XGBClassifier(
            n_estimators=1000, learning_rate=0.03, max_depth=3, min_child_weight=8.0,
            subsample=0.8, colsample_bytree=0.6, reg_alpha=0.5, reg_lambda=1.0, gamma=1.0,
            max_cat_to_onehot=4, enable_categorical=True, eval_metric="logloss",
            early_stopping_rounds=40, tree_method="hist", random_state=42, n_jobs=-1,
        )
        xgb_model.fit(X_tr_cat, y_tr, eval_set=[(X_va_cat, y_va)], verbose=False)
        train_times["xgboost"] += time.perf_counter() - t0
        oof_probs["xgboost"][val_idx] = xgb_model.predict_proba(X_va_cat)[:, 1]
        test_probs["xgboost"] += xgb_model.predict_proba(X_te_cat)[:, 1] / 5.0
        folds_xgb.append({
            "model": xgb_model,
            "course_averages": course_avg.copy(),
            "overall_averages": overall_avg.copy(),
            "known_categories": known_cats,
        })

        # 3. CatBoost
        t0 = time.perf_counter()
        cat_model = CatBoostClassifier(
            iterations=1000, learning_rate=0.035, depth=6, l2_leaf_reg=6.0,
            one_hot_max_size=10, loss_function="Logloss", random_seed=42, thread_count=-1, verbose=0,
        )
        cat_model.fit(
            X_tr_str, y_tr, cat_features=CATEGORICAL_COLS, eval_set=(X_va_str, y_va),
            early_stopping_rounds=50, verbose=False,
        )
        train_times["catboost"] += time.perf_counter() - t0
        oof_probs["catboost"][val_idx] = cat_model.predict_proba(X_va_str)[:, 1]
        test_probs["catboost"] += cat_model.predict_proba(X_te_str)[:, 1] / 5.0
        folds_cat.append({
            "model": cat_model,
            "course_averages": course_avg.copy(),
            "overall_averages": overall_avg.copy(),
        })

        # 4. Logistic Regression
        t0 = time.perf_counter()
        numeric_cols = [c for c in X_tr_str.columns if c not in CATEGORICAL_COLS]
        preprocessor = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CATEGORICAL_COLS),
            ("num", StandardScaler(), numeric_cols),
        ])
        lr_model = Pipeline([
            ("prep", preprocessor),
            ("clf", LogisticRegression(C=0.25, max_iter=2000, random_state=42)),
        ])
        lr_model.fit(X_tr_str, y_tr)
        train_times["logistic_regression"] += time.perf_counter() - t0
        oof_probs["logistic_regression"][val_idx] = lr_model.predict_proba(X_va_str)[:, 1]
        test_probs["logistic_regression"] += lr_model.predict_proba(X_te_str)[:, 1] / 5.0
        folds_lr.append({
            "model": lr_model,
            "course_averages": course_avg.copy(),
            "overall_averages": overall_avg.copy(),
            "numeric_cols": numeric_cols,
        })

        print(f"Finished Fold {fold}/5", flush=True)

    # 5. Weighted Ensemble
    oof_probs["ensemble"] = sum(ENSEMBLE_WEIGHTS[k] * oof_probs[k] for k in ENSEMBLE_WEIGHTS)
    test_probs["ensemble"] = sum(ENSEMBLE_WEIGHTS[k] * test_probs[k] for k in ENSEMBLE_WEIGHTS)
    train_times["ensemble"] = sum(train_times.values())

    lib_versions = {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "lightgbm": lgb.__version__,
        "xgboost": xgboost.__version__,
        "catboost": catboost.__version__,
        "joblib": joblib.__version__,
    }

    common_meta = {
        "raw_feature_names": raw_feature_names,
        "engineered_feature_names": engineered_feature_names,
        "categorical_cols": CATEGORICAL_COLS,
        "target_mapping": TARGET_MAPPING,
        "threshold": THRESHOLD,
        "n_folds": 5,
        "split_random_state": 42,
        "library_versions": lib_versions,
    }

    model_specs = {
        "lightgbm": (
            folds_lgb,
            {
                "algorithm": "LGBMClassifier",
                "n_estimators": 1000, "learning_rate": 0.03, "max_depth": 4, "num_leaves": 20,
                "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7,
                "reg_alpha": 0.5, "reg_lambda": 1.0, "cat_smooth": 25.0, "early_stopping_rounds": 40,
            },
        ),
        "xgboost": (
            folds_xgb,
            {
                "algorithm": "XGBClassifier",
                "n_estimators": 1000, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 8.0,
                "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 0.5, "reg_lambda": 1.0,
                "gamma": 1.0, "max_cat_to_onehot": 4, "enable_categorical": True, "tree_method": "hist",
                "early_stopping_rounds": 40,
            },
        ),
        "catboost": (
            folds_cat,
            {
                "algorithm": "CatBoostClassifier",
                "iterations": 1000, "learning_rate": 0.035, "depth": 6, "l2_leaf_reg": 6.0,
                "one_hot_max_size": 10, "loss_function": "Logloss", "early_stopping_rounds": 50,
            },
        ),
        "logistic_regression": (
            folds_lr,
            {
                "algorithm": "Pipeline(ColumnTransformer(OneHotEncoder(min_frequency=10), StandardScaler) + LogisticRegression)",
                "C": 0.25, "max_iter": 2000, "random_state": 42,
            },
        ),
    }

    # Export each individual traditional ML model
    for folder_name, (fold_list, cfg) in model_specs.items():
        out_dir = base_dir / folder_name
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle = {**common_meta, "model_name": folder_name, "model_config": cfg, "folds": fold_list}
        joblib.dump(bundle, out_dir / "model.joblib", compress=3)
        (out_dir / "config.json").write_text(
            json.dumps({**common_meta, "model_name": folder_name, "model_config": cfg}, indent=2),
            encoding="utf-8",
        )
        print(f"Exported {folder_name} -> {out_dir / 'model.joblib'}")

    # Export complete self-contained Weighted Ensemble
    ens_dir = base_dir / "ensemble"
    ens_dir.mkdir(parents=True, exist_ok=True)
    ens_cfg = {
        "algorithm": "Weighted Probability Ensemble (5-Fold CV)",
        "weights": ENSEMBLE_WEIGHTS,
        "components": list(ENSEMBLE_WEIGHTS.keys()),
    }
    ens_bundle = {
        **common_meta,
        "model_name": "ensemble",
        "model_config": ens_cfg,
        "weights": ENSEMBLE_WEIGHTS,
        "components": {
            "lightgbm": folds_lgb,
            "xgboost": folds_xgb,
            "catboost": folds_cat,
            "logistic_regression": folds_lr,
        },
    }
    joblib.dump(ens_bundle, ens_dir / "ensemble_bundle.joblib", compress=3)
    (ens_dir / "config.json").write_text(
        json.dumps({**common_meta, "model_name": "ensemble", "model_config": ens_cfg}, indent=2),
        encoding="utf-8",
    )
    print(f"Exported ensemble -> {ens_dir / 'ensemble_bundle.joblib'}")

    # Save exact metrics + 10 parity samples for independent verification
    metrics_list = [
        compute_metrics("LightGBM", y_train, y_test, oof_probs["lightgbm"], test_probs["lightgbm"], train_times["lightgbm"]),
        compute_metrics("XGBoost", y_train, y_test, oof_probs["xgboost"], test_probs["xgboost"], train_times["xgboost"]),
        compute_metrics("CatBoost", y_train, y_test, oof_probs["catboost"], test_probs["catboost"], train_times["catboost"]),
        compute_metrics("Logistic Regression", y_train, y_test, oof_probs["logistic_regression"], test_probs["logistic_regression"], train_times["logistic_regression"]),
        compute_metrics("Weighted Ensemble", y_train, y_test, oof_probs["ensemble"], test_probs["ensemble"], train_times["ensemble"]),
    ]
    (base_dir / "traditional_metrics.json").write_text(json.dumps(metrics_list, indent=2), encoding="utf-8")

    parity = []
    for i in range(10):
        row = X_test_raw.iloc[i].to_dict()
        clean_row = {
            k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v)
            for k, v in row.items()
        }
        parity.append({
            "index": i,
            "actual_label": int(y_test[i]),
            "features": clean_row,
            "expected": {
                k: {"dropout_probability": float(test_probs[k][i]), "predicted_class": int(test_probs[k][i] >= THRESHOLD)}
                for k in ["lightgbm", "xgboost", "catboost", "logistic_regression", "ensemble"]
            },
        })
    (base_dir / "parity_samples.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    print("Saved traditional_metrics.json and parity_samples.json!")


if __name__ == "__main__":
    main()
