"""Train the cardiovascular risk models."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = REPO_ROOT / "data/processed/heart_disease_clean.csv"
MODELS_DIR = REPO_ROOT / "ml/models"
NUMERICAL_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "target"


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def _import_xgboost():
    try:
        from xgboost import XGBClassifier
    except Exception as exc:  # pragma: no cover - environment dependent
        return None, str(exc)
    return XGBClassifier, None


def _evaluate_classifier(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }


def train() -> dict[str, Any]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing training data: {DATA_PATH}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )
    rf_pipeline.fit(X_train, y_train)
    rf_metrics = _evaluate_classifier(rf_pipeline, X_test, y_test)
    rf_cv_scores = cross_val_score(rf_pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    rf_metrics["cv_roc_auc_mean"] = float(np.mean(rf_cv_scores))
    rf_metrics["cv_roc_auc_scores"] = [float(score) for score in rf_cv_scores]

    joblib.dump(rf_pipeline, MODELS_DIR / "heart_rf.pkl")

    xgb_pipeline_path = MODELS_DIR / "heart_model.pkl"
    feature_names_path = MODELS_DIR / "feature_names.json"
    metrics_path = MODELS_DIR / "heart_metrics.json"

    XGBClassifier, xgb_import_error = _import_xgboost()
    xgb_metrics: dict[str, Any]
    selected_model_name = "random_forest"

    if XGBClassifier is not None:
        xgb_pipeline = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=6,
                        learning_rate=0.05,
                        random_state=42,
                        eval_metric="logloss",
                    ),
                ),
            ]
        )

        param_grid = {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [4, 6, 8],
            "classifier__learning_rate": [0.05, 0.1],
        }
        grid_search = GridSearchCV(
            xgb_pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        grid_search.fit(X_train, y_train)
        best_xgb_pipeline: Pipeline = grid_search.best_estimator_
        xgb_metrics = _evaluate_classifier(best_xgb_pipeline, X_test, y_test)
        xgb_cv_scores = cross_val_score(best_xgb_pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
        xgb_metrics["cv_roc_auc_mean"] = float(np.mean(xgb_cv_scores))
        xgb_metrics["cv_roc_auc_scores"] = [float(score) for score in xgb_cv_scores]
        xgb_metrics["best_params"] = {
            key.replace("classifier__", ""): value for key, value in grid_search.best_params_.items()
        }

        joblib.dump(best_xgb_pipeline, xgb_pipeline_path)
        selected_model_name = "xgboost"
        best_pipeline = best_xgb_pipeline
    else:
        xgb_metrics = {
            "error": xgb_import_error,
            "cv_roc_auc_mean": None,
            "cv_roc_auc_scores": [],
            "best_params": None,
        }
        joblib.dump(rf_pipeline, xgb_pipeline_path)
        best_pipeline = rf_pipeline

    feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    feature_names_path.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")

    metrics = {
        "dataset": {"rows": int(len(df)), "train_rows": int(len(X_train)), "test_rows": int(len(X_test))},
        "selected_model": selected_model_name,
        "random_forest": rf_metrics,
        "xgboost": xgb_metrics,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Heart model classification report (Random Forest):")
    print(classification_report(y_test, rf_pipeline.predict(X_test), zero_division=0))
    print("Heart model RF CV ROC-AUC scores:", rf_metrics["cv_roc_auc_scores"])
    if XGBClassifier is not None:
        print("Heart model classification report (Best XGBoost):")
        print(classification_report(y_test, best_pipeline.predict(X_test), zero_division=0))
        print("Heart model XGBoost CV ROC-AUC scores:", xgb_metrics["cv_roc_auc_scores"])
    else:
        print("XGBoost unavailable, using Random Forest pipeline as fallback.")
        print(xgb_import_error)

    best_metrics = xgb_metrics if XGBClassifier is not None else rf_metrics

    return {
        "model_path": str(xgb_pipeline_path.relative_to(REPO_ROOT)),
        "fallback_model_path": str((MODELS_DIR / "heart_rf.pkl").relative_to(REPO_ROOT)),
        "metrics_path": str(metrics_path.relative_to(REPO_ROOT)),
        "auc": float(best_metrics.get("roc_auc", 0.0)),
        "accuracy": float(best_metrics.get("accuracy", 0.0)),
        "f1": float(best_metrics.get("f1", 0.0)),
        "selected_model": selected_model_name,
    }


if __name__ == "__main__":
    result = train()
    print(json.dumps(result, indent=2))
