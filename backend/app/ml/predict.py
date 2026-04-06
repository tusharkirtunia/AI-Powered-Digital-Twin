"""Unified inference module for Digital Twin Health."""

from __future__ import annotations

import json
import pickle
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import HealthRecord, RiskScore, VitalRecord


REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "ml/models"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"
MODEL_REGISTRY_PATH = MODELS_DIR / "model_registry.json"

HEART_NUMERICAL = ["age", "trestbps", "chol", "thalach", "oldpeak"]
HEART_CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
HEART_FEATURES = HEART_NUMERICAL + HEART_CATEGORICAL
SLEEP_FEATURES = [
    "mean_hrv",
    "mean_spo2",
    "min_spo2",
    "mean_heart_rate",
    "mean_skin_temp",
    "mean_stress",
    "mean_hour_of_night",
    "total_sleep_duration",
    "arousal_count",
]
STRESS_BASE_FEATURES = [
    "mean_hrv",
    "min_hrv",
    "mean_hr",
    "hr_variability_std",
    "mean_steps",
    "sleep_hours",
    "sleep_efficiency",
    "mean_spo2",
    "activity_minutes",
]
STRESS_FEATURES = STRESS_BASE_FEATURES + ["rolling_mean_hrv_3d", "rolling_mean_steps_3d"]


def risk_label_from_probability(probability: float) -> str:
    if probability < 0.2:
        return "low"
    if probability < 0.5:
        return "moderate"
    if probability <= 0.75:
        return "high"
    return "critical"


def _single_row_df(features: dict[str, Any], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{column: features.get(column, np.nan) for column in columns}], columns=columns)


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    return float(value)


def _series_mean(series: pd.Series, default: float = 0.0) -> float:
    if series.empty:
        return default
    value = series.mean()
    return _safe_float(value, default)


class HealthPredictor:
    """Load models once and provide consistent inference helpers."""

    def __init__(self) -> None:
        self.heart_model = joblib.load(MODELS_DIR / "heart_model.pkl")
        self.sleep_model = joblib.load(MODELS_DIR / "sleep_model.pkl")
        stress_pickle = MODELS_DIR / "stress_model.pkl"
        stress_torch = MODELS_DIR / "stress_model.pt"
        if stress_pickle.exists():
            self.stress_model = joblib.load(stress_pickle)
            self.stress_model_type = "joblib"
        elif stress_torch.exists():
            with stress_torch.open("rb") as file_obj:
                self.stress_model = pickle.load(file_obj)
            self.stress_model_type = "torch"
            self._stress_torch_runtime = self._build_stress_torch_runtime(self.stress_model)
        else:
            raise FileNotFoundError("No stress model artifact found in ml/models.")

        self.feature_names = json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8")) if FEATURE_NAMES_PATH.exists() else []
        self.model_registry = (
            json.loads(MODEL_REGISTRY_PATH.read_text(encoding="utf-8")) if MODEL_REGISTRY_PATH.exists() else {}
        )
        self.explainers = {
            "cardiovascular": self._build_explainer(self.heart_model),
            "sleep": self._build_explainer(self.sleep_model),
            "stress": self._build_explainer(self.stress_model),
        }

    @staticmethod
    def _build_stress_torch_runtime(model_artifact: dict[str, Any]) -> Any:
        try:
            import torch
            from torch import nn
        except Exception as exc:  # pragma: no cover - env dependent
            raise RuntimeError("Torch runtime is required to serve stress_model.pt artifacts.") from exc

        class StressLSTM(nn.Module):
            def __init__(self, input_size: int):
                super().__init__()
                self.lstm = nn.LSTM(input_size=input_size, hidden_size=64, batch_first=True, dropout=0.3)
                self.dropout = nn.Dropout(0.3)
                self.fc = nn.Linear(64, 1)

            def forward(self, x):
                output, _ = self.lstm(x)
                last_hidden = output[:, -1, :]
                return self.fc(self.dropout(last_hidden)).squeeze(-1)

        model = StressLSTM(input_size=int(model_artifact["input_size"]))
        model.load_state_dict(model_artifact["state_dict"])
        model.eval()
        return model

    def _build_explainer(self, model: Any) -> dict[str, Any]:
        try:
            import shap

            classifier = getattr(model, "named_steps", {}).get("classifier")
            if classifier is None:
                return {"mode": "none", "explainer": None}
            if classifier.__class__.__name__.lower() in {
                "xgbclassifier",
                "randomforestclassifier",
                "gradientboostingclassifier",
                "extratreesclassifier",
                "decisiontreeclassifier",
            }:
                return {"mode": "tree", "explainer": shap.TreeExplainer(classifier)}

            background = np.zeros((1, getattr(classifier, "n_features_in_", 1)))
            predict_fn = lambda values: classifier.predict_proba(values)[:, 1]
            return {"mode": "kernel", "explainer": shap.KernelExplainer(predict_fn, background)}
        except Exception:
            return {"mode": "none", "explainer": None}

    @staticmethod
    def preprocess_for_model(model: Any, features: dict[str, Any], columns: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
        raw_df = _single_row_df(features, columns)
        preprocessor = getattr(model, "named_steps", {}).get("preprocessor")
        if preprocessor is None:
            return raw_df, raw_df.to_numpy(dtype=float, copy=True)
        transformed = preprocessor.transform(raw_df)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        return raw_df, np.asarray(transformed, dtype=float)

    @staticmethod
    def predict_probability(model: Any, raw_df: pd.DataFrame) -> float:
        if hasattr(model, "predict_proba"):
            return float(model.predict_proba(raw_df)[0, 1])
        raise ValueError("Model does not support probability prediction.")

    def get_feature_names(self, model: Any, fallback_columns: list[str]) -> list[str]:
        preprocessor = getattr(model, "named_steps", {}).get("preprocessor")
        if preprocessor is None:
            return fallback_columns
        try:
            return preprocessor.get_feature_names_out().tolist()
        except Exception:
            return fallback_columns

    def predict_cardiovascular_risk(self, user_features: dict[str, Any]) -> dict[str, Any]:
        raw_df = _single_row_df(user_features, HEART_FEATURES)
        probability = self.predict_probability(self.heart_model, raw_df)
        return {
            "risk_score": probability,
            "risk_label": risk_label_from_probability(probability),
            "probability": probability,
        }

    def predict_sleep_risk(self, sleep_features: dict[str, Any]) -> dict[str, Any]:
        raw_df = _single_row_df(sleep_features, SLEEP_FEATURES)
        probability = self.predict_probability(self.sleep_model, raw_df)
        return {
            "risk_score": probability,
            "risk_label": risk_label_from_probability(probability),
            "probability": probability,
        }

    def predict_stress_risk(self, stress_features: dict[str, Any]) -> dict[str, Any]:
        raw_df = _single_row_df(stress_features, STRESS_FEATURES)
        if self.stress_model_type == "torch":
            import torch

            sequence = raw_df[STRESS_BASE_FEATURES].to_numpy(dtype=np.float32)
            sequence_length = int(self.stress_model.get("sequence_length", 7))
            repeated = np.repeat(sequence[np.newaxis, :, :], sequence_length, axis=0)
            repeated = np.transpose(repeated, (1, 0, 2))
            with torch.no_grad():
                logits = self._stress_torch_runtime(torch.tensor(repeated))
                probability = float(torch.sigmoid(logits)[0].item())
        else:
            probability = self.predict_probability(self.stress_model, raw_df)
        return {
            "risk_score": probability,
            "risk_label": risk_label_from_probability(probability),
            "probability": probability,
        }

    @staticmethod
    def heart_features_from_record(record: HealthRecord) -> dict[str, Any]:
        return {
            "age": record.age,
            "sex": 0 if record.sex == "female" else 1,
            "cp": record.chest_pain_type,
            "trestbps": record.resting_bp,
            "chol": record.cholesterol,
            "fbs": int(record.fasting_blood_sugar),
            "restecg": record.resting_ecg,
            "thalach": record.max_heart_rate,
            "exang": int(record.exercise_angina),
            "oldpeak": record.oldpeak,
            "slope": record.slope,
            "ca": record.num_major_vessels,
            "thal": int(record.thalassemia) if str(record.thalassemia).isdigit() else 3,
            "weight_kg": None,
            "height_cm": None,
        }

    @staticmethod
    def _vitals_to_dataframe(vitals: list[VitalRecord]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "timestamp": row.timestamp,
                    "heart_rate": row.heart_rate,
                    "hrv_ms": row.hrv_ms,
                    "steps_per_min": row.steps_per_min,
                    "calories_burned": row.calories_burned,
                    "spo2_percent": row.spo2_percent,
                    "skin_temp_celsius": row.skin_temp_celsius,
                    "activity_type": row.activity_type,
                    "sleep_stage": row.sleep_stage,
                    "systolic_bp": row.systolic_bp,
                    "diastolic_bp": row.diastolic_bp,
                    "stress_score": row.stress_score,
                }
                for row in vitals
            ]
        )

    @staticmethod
    def sleep_features_from_vitals(vitals_df: pd.DataFrame) -> dict[str, Any]:
        if vitals_df.empty:
            return {key: 0.0 for key in SLEEP_FEATURES}
        sleep_df = vitals_df[
            (vitals_df["activity_type"] == "sleeping")
            | (vitals_df["sleep_stage"].notna() & (vitals_df["sleep_stage"] != "awake"))
        ].copy()
        if sleep_df.empty:
            sleep_df = vitals_df.copy()
        sleep_df["timestamp"] = pd.to_datetime(sleep_df["timestamp"], utc=True)
        sleep_df = sleep_df.sort_values("timestamp")
        sleep_df["night_date"] = (
            sleep_df["timestamp"]
            - pd.to_timedelta((sleep_df["timestamp"].dt.hour < 12).astype(int), unit="D")
        ).dt.date
        sleep_df["is_awake"] = (sleep_df["sleep_stage"].fillna("awake") == "awake").astype(int)

        grouped = sleep_df.groupby("night_date", dropna=False)
        nightly = grouped.agg(
            mean_hrv=("hrv_ms", "mean"),
            mean_spo2=("spo2_percent", "mean"),
            min_spo2=("spo2_percent", "min"),
            mean_heart_rate=("heart_rate", "mean"),
            mean_skin_temp=("skin_temp_celsius", "mean"),
            mean_stress=("stress_score", "mean"),
            mean_hour_of_night=("timestamp", lambda values: pd.to_datetime(values).dt.hour.mean()),
            total_sleep_duration=("timestamp", lambda values: len(values) * 5.0 / 60.0),
            arousal_count=("is_awake", lambda values: int(((values == 1) & (values.shift(fill_value=0) == 0)).sum())),
        ).reset_index()
        last_night = nightly.iloc[-1]
        return {feature: _safe_float(last_night.get(feature), 0.0) for feature in SLEEP_FEATURES}

    @staticmethod
    def stress_features_from_vitals(vitals_df: pd.DataFrame) -> dict[str, Any]:
        if vitals_df.empty:
            return {key: 0.0 for key in STRESS_FEATURES}
        df = vitals_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["date"] = df["timestamp"].dt.date
        df["is_sleep"] = (df["activity_type"] == "sleeping").astype(int)
        df["is_deep_rem"] = df["sleep_stage"].fillna("").isin(["deep", "rem"]).astype(int)
        df["active_minutes_flag"] = (df["steps_per_min"].fillna(0) > 50).astype(int)

        daily = (
            df.groupby("date", dropna=False)
            .agg(
                mean_hrv=("hrv_ms", "mean"),
                min_hrv=("hrv_ms", "min"),
                mean_hr=("heart_rate", "mean"),
                hr_variability_std=("heart_rate", "std"),
                mean_steps=("steps_per_min", "mean"),
                sleep_hours=("is_sleep", lambda values: float(values.sum()) * 5.0 / 60.0),
                total_sleep_records=("is_sleep", "sum"),
                deep_rem_records=("is_deep_rem", "sum"),
                mean_spo2=("spo2_percent", "mean"),
                activity_minutes=("active_minutes_flag", lambda values: float(values.sum()) * 5.0),
            )
            .reset_index()
        )
        daily["sleep_efficiency"] = np.where(
            daily["total_sleep_records"] > 0,
            daily["deep_rem_records"] / daily["total_sleep_records"],
            0.0,
        )
        daily["rolling_mean_hrv_3d"] = daily["mean_hrv"].rolling(3, min_periods=1).mean()
        daily["rolling_mean_steps_3d"] = daily["mean_steps"].rolling(3, min_periods=1).mean()
        latest = daily.iloc[-1]
        return {feature: _safe_float(latest.get(feature), 0.0) for feature in STRESS_FEATURES}

    async def predict_all(self, user_id: str, db_session: AsyncSession) -> dict[str, Any]:
        user_uuid = uuid.UUID(str(user_id))
        health_record = await db_session.scalar(
            select(HealthRecord).where(HealthRecord.user_id == user_uuid).limit(1)
        )
        if health_record is None:
            raise ValueError("Health record not found for user.")

        since = datetime.now(timezone.utc) - timedelta(days=7)
        vitals_result = await db_session.execute(
            select(VitalRecord)
            .where(VitalRecord.user_id == user_uuid, VitalRecord.timestamp >= since)
            .order_by(VitalRecord.timestamp.asc())
        )
        vitals = list(vitals_result.scalars().all())
        vitals_df = self._vitals_to_dataframe(vitals) if vitals else pd.DataFrame()

        heart_features = self.heart_features_from_record(health_record)
        sleep_features = self.sleep_features_from_vitals(vitals_df)
        stress_features = self.stress_features_from_vitals(vitals_df)

        cardiovascular = self.predict_cardiovascular_risk(heart_features)
        sleep = self.predict_sleep_risk(sleep_features)
        stress = self.predict_stress_risk(stress_features)

        overall_risk = (
            0.4 * cardiovascular["risk_score"]
            + 0.3 * sleep["risk_score"]
            + 0.3 * stress["risk_score"]
        )
        overall_label = risk_label_from_probability(overall_risk)

        top_risk_factors = {
            "cardiovascular": cardiovascular["risk_label"],
            "sleep": sleep["risk_label"],
            "stress": stress["risk_label"],
        }
        risk_score_record = RiskScore(
            user_id=user_uuid,
            cardiovascular_risk=cardiovascular["risk_score"],
            sleep_risk=sleep["risk_score"],
            stress_risk=stress["risk_score"],
            overall_risk=overall_risk,
            risk_level=overall_label,
            top_risk_factors=top_risk_factors,
            model_version="registry-v1",
        )
        db_session.add(risk_score_record)
        await db_session.commit()
        await db_session.refresh(risk_score_record)

        return {
            "user_id": str(user_uuid),
            "cardiovascular": cardiovascular,
            "sleep": sleep,
            "stress": stress,
            "overall_risk": overall_risk,
            "overall_label": overall_label,
            "saved_risk_score_id": str(risk_score_record.id),
            "features_used": {
                "cardiovascular": heart_features,
                "sleep": sleep_features,
                "stress": stress_features,
            },
        }


_predictor: HealthPredictor | None = None


def get_predictor() -> HealthPredictor:
    global _predictor
    if _predictor is None:
        _predictor = HealthPredictor()
    return _predictor
