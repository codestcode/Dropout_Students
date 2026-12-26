"""Exports 5-fold LightGBM and Weighted Ensemble for Confirmed Outcomes (Dropout vs. Graduate, 3,630 students)."""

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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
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

CLASS_NAMES = ["Graduate", "Dropout"]
TARGET_MAPPING = {0: "Graduate", 1: "Dropout"}
THRESHOLD = 0.5


def fit_course_averages(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    temp = df.copy()
    temp["total_approved"] = (
        temp["Curricular units 1st sem (approved)"] + temp["Curricular units 2nd sem (approved)"]
    )
    course_averages = temp.groupby("Course").agg(
        avg_sem2_approved=("Curricular units 2nd sem (approved)", "mean"),
        avg_sem2_grade=("Curricular units 2nd sem (grade)", "mean"),
        avg_total_approved=("total_approved", "mean"),
    )
    return course_averages, course_averages.mean()


def format_categories(train_df, val_df, test_df):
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


def main():
    base_dir = pathlib.Path(__file__).resolve().parent
    dataset = fetch_ucirepo(id=697)
    X_raw = dataset.data.features.copy()
    y_raw = dataset.data.targets.iloc[:, 0].copy()

    # Exact filter from binary_dropout_vs_graduate.ipynb
    confirmed_mask = y_raw != "Enrolled"
    X_bin = X_raw.loc[confirmed_mask].reset_index(drop=True)
    y_bin = (y_raw.loc[confirmed_mask].values == "Dropout").astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_bin, y_bin, test_size=0.2, random_state=42, stratify=y_bin
    )
    raw_feature_names = list(X_train_raw.columns)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_probs = {k: np.zeros(len(X_train_raw)) for k in ["lightgbm", "xgboost", "catboost", "logistic_regression"]}
    test_probs = {k: np.zeros(len(X_test_raw)) for k in oof_probs}
    folds_lgb, folds_xgb, folds_cat, folds_lr = [], [], [], []
    engineered_feature_names = None

    t0_all = time.perf_counter()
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
        lgb_model = LGBMClassifier(
            n_estimators=1000, learning_rate=0.03, max_depth=4, num_leaves=20,
            min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=0.5, reg_lambda=1.0, cat_smooth=25.0, random_state=42, n_jobs=-1, verbosity=-1,
        )
        lgb_model.fit(X_tr_cat, y_tr, eval_set=[(X_va_cat, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_probs["lightgbm"][val_idx] = lgb_model.predict_proba(X_va_cat)[:, 1]
        test_probs["lightgbm"] += lgb_model.predict_proba(X_te_cat)[:, 1] / 5.0
        folds_lgb.append({"model": lgb_model, "course_averages": course_avg.copy(), "overall_averages": overall_avg.copy(), "known_categories": known_cats})

        # 2. XGBoost
        xgb_model = XGBClassifier(
            n_estimators=1000, learning_rate=0.03, max_depth=3, min_child_weight=8.0,
            subsample=0.8, colsample_bytree=0.6, reg_alpha=0.5, reg_lambda=1.0, gamma=1.0,
            max_cat_to_onehot=4, enable_categorical=True, eval_metric="logloss",
            early_stopping_rounds=40, tree_method="hist", random_state=42, n_jobs=-1,
        )
        xgb_model.fit(X_tr_cat, y_tr, eval_set=[(X_va_cat, y_va)], verbose=False)
        oof_probs["xgboost"][val_idx] = xgb_model.predict_proba(X_va_cat)[:, 1]
        test_probs["xgboost"] += xgb_model.predict_proba(X_te_cat)[:, 1] / 5.0
        folds_xgb.append({"model": xgb_model, "course_averages": course_avg.copy(), "overall_averages": overall_avg.copy(), "known_categories": known_cats})

        # 3. CatBoost
        cat_model = CatBoostClassifier(
            iterations=1000, learning_rate=0.035, depth=6, l2_leaf_reg=6.0,
            one_hot_max_size=10, loss_function="Logloss", random_seed=42, thread_count=-1, verbose=0,
            allow_writing_files=False,
        )
        cat_model.fit(X_tr_str, y_tr, cat_features=CATEGORICAL_COLS, eval_set=(X_va_str, y_va), early_stopping_rounds=50, verbose=False)
        oof_probs["catboost"][val_idx] = cat_model.predict_proba(X_va_str)[:, 1]
        test_probs["catboost"] += cat_model.predict_proba(X_te_str)[:, 1] / 5.0
        folds_cat.append({"model": cat_model, "course_averages": course_avg.copy(), "overall_averages": overall_avg.copy()})

        # 4. Logistic Regression
        numeric_cols = [c for c in X_tr_str.columns if c not in CATEGORICAL_COLS]
        preprocessor = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CATEGORICAL_COLS),
            ("num", StandardScaler(), numeric_cols),
        ])
        lr_model = Pipeline([("prep", preprocessor), ("clf", LogisticRegression(C=0.25, max_iter=2000, random_state=42))])
        lr_model.fit(X_tr_str, y_tr)
        oof_probs["logistic_regression"][val_idx] = lr_model.predict_proba(X_va_str)[:, 1]
        test_probs["logistic_regression"] += lr_model.predict_proba(X_te_str)[:, 1] / 5.0
        folds_lr.append({"model": lr_model, "course_averages": course_avg.copy(), "overall_averages": overall_avg.copy(), "numeric_cols": numeric_cols})

        print(f"[Confirmed] Finished Fold {fold}/5", flush=True)

    oof_probs["ensemble"] = sum(ENSEMBLE_WEIGHTS[k] * oof_probs[k] for k in ENSEMBLE_WEIGHTS)
    test_probs["ensemble"] = sum(ENSEMBLE_WEIGHTS[k] * test_probs[k] for k in ENSEMBLE_WEIGHTS)

    common_meta = {
        "task": "confirmed_dropout_vs_graduate",
        "raw_feature_names": raw_feature_names,
        "engineered_feature_names": engineered_feature_names,
        "categorical_cols": CATEGORICAL_COLS,
        "target_mapping": TARGET_MAPPING,
        "threshold": THRESHOLD,
        "n_folds": 5,
        "n_train": int(len(X_train_raw)),
        "n_test": int(len(X_test_raw)),
        "split_random_state": 42,
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "xgboost": xgboost.__version__,
            "catboost": catboost.__version__,
            "joblib": joblib.__version__,
        },
    }

    # Export confirmed_lightgbm
    lgb_dir = base_dir / "confirmed_lightgbm"
    lgb_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({**common_meta, "model_name": "confirmed_lightgbm", "folds": folds_lgb}, lgb_dir / "model.joblib", compress=3)
    (lgb_dir / "config.json").write_text(json.dumps({**common_meta, "model_name": "confirmed_lightgbm"}, indent=2), encoding="utf-8")

    # Export confirmed_ensemble
    ens_dir = base_dir / "confirmed_ensemble"
    ens_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            **common_meta,
            "model_name": "confirmed_ensemble",
            "weights": ENSEMBLE_WEIGHTS,
            "components": {
                "lightgbm": folds_lgb,
                "xgboost": folds_xgb,
                "catboost": folds_cat,
                "logistic_regression": folds_lr,
            },
        },
        ens_dir / "ensemble_bundle.joblib",
        compress=3,
    )
    (ens_dir / "config.json").write_text(
        json.dumps({**common_meta, "model_name": "confirmed_ensemble", "weights": ENSEMBLE_WEIGHTS}, indent=2),
        encoding="utf-8",
    )

    # Save exact metrics + 10 parity samples (using orient="records" to preserve exact int/float dtypes)
    metrics_out = {}
    for key, label in [("lightgbm", "confirmed_lightgbm"), ("ensemble", "confirmed_ensemble")]:
        cv_p = (oof_probs[key] >= THRESHOLD).astype(int)
        te_p = (test_probs[key] >= THRESHOLD).astype(int)
        rep = classification_report(y_test, te_p, target_names=CLASS_NAMES, output_dict=True)
        metrics_out[label] = {
            "cv_accuracy": round(float(accuracy_score(y_train, cv_p)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, te_p)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, test_probs[key])), 4),
            "dropout_f1": round(float(rep["Dropout"]["f1-score"]), 4),
            "confusion_matrix": confusion_matrix(y_test, te_p).tolist(),
        }
    (base_dir / "confirmed_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")

    records = X_test_raw.iloc[:10].to_dict(orient="records")
    parity = []
    for i, rec in enumerate(records):
        parity.append({
            "index": i,
            "actual_label": int(y_test[i]),
            "features": rec,
            "expected": {
                "confirmed_lightgbm": {
                    "dropout_probability": float(test_probs["lightgbm"][i]),
                    "predicted_class": int(test_probs["lightgbm"][i] >= THRESHOLD),
                },
                "confirmed_ensemble": {
                    "dropout_probability": float(test_probs["ensemble"][i]),
                    "predicted_class": int(test_probs["ensemble"][i] >= THRESHOLD),
                },
            },
        })
    (base_dir / "confirmed_parity_samples.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0_all:.1f}s!")
    print(json.dumps(metrics_out, indent=2))


if __name__ == "__main__":
    main()
