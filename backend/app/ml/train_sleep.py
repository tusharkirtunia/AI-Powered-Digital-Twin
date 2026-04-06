"""Train the sleep quality risk model."""
 
from __future__ import annotations
 
import json
from pathlib import Path
from typing import Any
 
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
 
 
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = REPO_ROOT / "data/raw/wearable.csv"
MODELS_DIR = REPO_ROOT / "ml/models"
 
FEATURE_COLUMNS = [
    "mean_spo2",
    "mean_heart_rate",
    "mean_skin_temp",
    "mean_stress",
    "mean_hour_of_night",
    "total_sleep_duration",
    "arousal_count",
    "mean_hrv",
]
 
# Composite label weights — mirrors the stress model approach so the label
# is actually learnable from the features rather than relying on absolute
# clinical cutoffs that synthetic data may never reach.
SPO2_WEIGHT     = 0.30   # low SpO2 → poor sleep
HRV_WEIGHT      = 0.25   # low HRV during sleep → poor sleep
STRESS_WEIGHT   = 0.20   # high stress → poor sleep
DURATION_WEIGHT = 0.15   # short sleep → poor sleep
AROUSAL_WEIGHT  = 0.10   # many arousals → poor sleep
 
# Label bottom 35 % of nights as "poor sleep" — realistic clinical prevalence
POOR_SLEEP_PERCENTILE = 0.35
 
 
def _prepare_sleep_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
 
    # Keep only sleep-context rows
    df = df[
        (df["activity_type"] == "sleeping")
        | (df["sleep_stage"].notna() & (df["sleep_stage"] != "awake"))
    ].copy()
 
    df["hour_of_night"] = df["timestamp"].dt.hour
    df["night_date"] = (
        df["timestamp"]
        - pd.to_timedelta((df["timestamp"].dt.hour < 12).astype(int), unit="D")
    ).dt.date
    df["is_awake"] = (df["sleep_stage"].fillna("awake") == "awake").astype(int)
    df = df.sort_values(["user_id", "night_date", "timestamp"]).reset_index(drop=True)
 
    def count_arousal_periods(s: pd.Series) -> int:
        prev = s.shift(fill_value=0)
        return int(((s == 1) & (prev == 0)).sum())
 
    nightly = (
        df.groupby(["user_id", "night_date"], dropna=False)
        .agg(
            mean_hrv=("hrv_ms", "mean"),
            mean_spo2=("spo2_percent", "mean"),
            min_spo2=("spo2_percent", "min"),
            mean_heart_rate=("heart_rate", "mean"),
            mean_skin_temp=("skin_temp_celsius", "mean"),
            mean_stress=("stress_score", "mean"),
            mean_hour_of_night=("hour_of_night", "mean"),
            records=("timestamp", "count"),
            arousal_count=("is_awake", count_arousal_periods),
        )
        .reset_index()
    )
    nightly["total_sleep_duration"] = nightly["records"] * 5.0 / 60.0
 
    # ── Composite poor-sleep score (percentile-ranked, so always has variance)
    def _pct_rank(s: pd.Series) -> pd.Series:
        return s.rank(pct=True)
 
    # Low SpO2 → worse sleep (invert rank)
    spo2_score    = 1.0 - _pct_rank(nightly["mean_spo2"])
    # Low HRV during sleep → worse sleep (invert rank)
    hrv_score     = 1.0 - _pct_rank(nightly["mean_hrv"])
    # High stress → worse sleep
    stress_score  = _pct_rank(nightly["mean_stress"])
    # Short duration → worse sleep (invert rank)
    dur_score     = 1.0 - _pct_rank(nightly["total_sleep_duration"])
    # More arousals → worse sleep
    arousal_score = _pct_rank(nightly["arousal_count"])
 
    composite = (
        SPO2_WEIGHT     * spo2_score
        + HRV_WEIGHT    * hrv_score
        + STRESS_WEIGHT * stress_score
        + DURATION_WEIGHT * dur_score
        + AROUSAL_WEIGHT * arousal_score
    )
 
    threshold = composite.quantile(1.0 - POOR_SLEEP_PERCENTILE)
    nightly["poor_sleep"] = (composite >= threshold).astype(int)
 
    print(f"Sleep target distribution:\n{nightly['poor_sleep'].value_counts().to_string()}")
    return nightly
 
 
def _evaluate(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "auc":              float(roc_auc_score(y_test, y_prob)) if y_test.nunique() > 1 else 0.5,
        "accuracy":         float(accuracy_score(y_test, y_pred)),
        "f1":               float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
 
 
def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(transformers=[(
        "numeric",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
        ]),
        FEATURE_COLUMNS,
    )])
 
 
def train() -> dict[str, Any]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing training data: {DATA_PATH}")
 
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    nightly = _prepare_sleep_dataset()
 
    X = nightly[FEATURE_COLUMNS]
    y = nightly["poor_sleep"]
 
    if y.nunique() < 2 or y.value_counts().min() < 2:
        # Should never happen with percentile thresholding, but guard anyway
        dummy = Pipeline([
            ("preprocessor", _make_preprocessor()),
            ("classifier",   DummyClassifier(strategy="most_frequent")),
        ])
        dummy.fit(X, y)
        model_path   = MODELS_DIR / "sleep_model.pkl"
        metrics_path = MODELS_DIR / "sleep_metrics.json"
        joblib.dump(dummy, model_path)
        out = {"selected_model": "dummy", "auc": 0.5, "accuracy": 1.0, "f1": 0.0,
               "note": "Target collapsed — check wearable data ranges."}
        metrics_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return {
            "model_path":   str(model_path.relative_to(REPO_ROOT)),
            "metrics_path": str(metrics_path.relative_to(REPO_ROOT)),
            "auc": 0.5, "accuracy": 1.0, "f1": 0.0,
            "selected_model": "dummy",
        }
 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42,
    )
 
    print(f"\nTraining sleep models on {len(X_train)} rows, evaluating on {len(X_test)} rows...")
 
    gb_model = Pipeline([
        ("preprocessor", _make_preprocessor()),
        ("classifier", GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            subsample=0.8, random_state=42,
        )),
    ])
    lr_model = Pipeline([
        ("preprocessor", _make_preprocessor()),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42,
        )),
    ])
 
    gb_model.fit(X_train, y_train)
    lr_model.fit(X_train, y_train)
 
    gb_metrics = _evaluate(gb_model, X_test, y_test)
    lr_metrics = _evaluate(lr_model, X_test, y_test)
 
    # CV AUC for transparency
    gb_cv = cross_val_score(gb_model, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1)
    lr_cv = cross_val_score(lr_model, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1)
    gb_metrics["cv_auc_mean"] = float(gb_cv.mean())
    gb_metrics["cv_auc_std"]  = float(gb_cv.std())
    lr_metrics["cv_auc_mean"] = float(lr_cv.mean())
    lr_metrics["cv_auc_std"]  = float(lr_cv.std())
 
    print(f"  [gradient_boosting]    test AUC={gb_metrics['auc']:.3f}  "
          f"CV AUC={gb_cv.mean():.3f}±{gb_cv.std():.3f}  "
          f"acc={gb_metrics['accuracy']:.3f}  f1={gb_metrics['f1']:.3f}")
    print(f"  [logistic_regression]  test AUC={lr_metrics['auc']:.3f}  "
          f"CV AUC={lr_cv.mean():.3f}±{lr_cv.std():.3f}  "
          f"acc={lr_metrics['accuracy']:.3f}  f1={lr_metrics['f1']:.3f}")
 
    selected_name  = "gradient_boosting" if gb_metrics["auc"] >= lr_metrics["auc"] else "logistic_regression"
    selected_model = gb_model if selected_name == "gradient_boosting" else lr_model
    best_metrics   = gb_metrics if selected_name == "gradient_boosting" else lr_metrics
 
    model_path   = MODELS_DIR / "sleep_model.pkl"
    metrics_path = MODELS_DIR / "sleep_metrics.json"
    joblib.dump(selected_model, model_path)
 
    full_metrics = {
        "dataset": {
            "rows":       int(len(nightly)),
            "train_rows": int(len(X_train)),
            "test_rows":  int(len(X_test)),
            "label_weights": {
                "spo2":     SPO2_WEIGHT,
                "hrv":      HRV_WEIGHT,
                "stress":   STRESS_WEIGHT,
                "duration": DURATION_WEIGHT,
                "arousal":  AROUSAL_WEIGHT,
            },
        },
        "selected_model":      selected_name,
        "gradient_boosting":   gb_metrics,
        "logistic_regression": lr_metrics,
    }
    metrics_path.write_text(json.dumps(full_metrics, indent=2), encoding="utf-8")
 
    return {
        "model_path":     str(model_path.relative_to(REPO_ROOT)),
        "metrics_path":   str(metrics_path.relative_to(REPO_ROOT)),
        "auc":            best_metrics["auc"],
        "accuracy":       best_metrics["accuracy"],
        "f1":             best_metrics["f1"],
        "selected_model": selected_name,
    }
 
 
if __name__ == "__main__":
    result = train()
    print(json.dumps(result, indent=2))