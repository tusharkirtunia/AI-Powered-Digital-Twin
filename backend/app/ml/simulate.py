"""Scenario simulation engine."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

from app.ml.predict import get_predictor


class ScenarioSimulator:
    """Apply what-if changes and rerun risk predictions."""

    def __init__(self) -> None:
        self.predictor = get_predictor()

    @staticmethod
    def _apply_changes(features: dict[str, Any], changes: dict[str, Any], progress: float = 1.0) -> dict[str, Any]:
        updated = deepcopy(features)

        exercise_minutes = float(changes.get("exercise_minutes_per_day", 0) or 0) * progress
        if exercise_minutes:
            multiplier = exercise_minutes / 30.0
            updated["thalach"] = updated.get("thalach", 150) * (1 + 0.05 * multiplier)
            updated["oldpeak"] = max(0.0, updated.get("oldpeak", 1.0) - 0.1 * multiplier)

        sleep_hours = changes.get("sleep_hours")
        if sleep_hours is not None:
            target_sleep = float(sleep_hours) * progress + updated.get("sleep_hours", 6.0) * (1 - progress)

            # update both representations
            updated["sleep_hours"] = target_sleep
            updated["total_sleep_duration"] = target_sleep

            # physiological effects
            if target_sleep >= 7:
                updated["hrv_ms"] = updated.get("hrv_ms", updated.get("mean_hrv", 40.0)) * 1.15
                updated["mean_hrv"] = updated.get("mean_hrv", 40.0) * 1.15

                updated["stress_score"] = updated.get("stress_score", updated.get("mean_stress", 50.0)) * 0.85
                updated["mean_stress"] = updated.get("mean_stress", 50.0) * 0.85

                # fewer arousals when sleep improves
                updated["arousal_count"] = max(
                    0,
                    updated.get("arousal_count", 3) - 2
                )

        diet_quality = changes.get("diet_quality")
        if diet_quality is not None and float(diet_quality) > 6:
            updated["chol"] = updated.get("chol", 220.0) * 0.95
            updated["systolic_bp"] = updated.get("systolic_bp", updated.get("trestbps", 130.0)) * 0.97
            updated["trestbps"] = updated.get("trestbps", 130.0) * 0.97

        weight_delta = changes.get("weight_kg")
        if weight_delta is not None:
            delta = float(weight_delta) * progress
            updated["weight_kg"] = updated.get("weight_kg", 75.0) + delta
            height_cm = updated.get("height_cm", 170.0) or 170.0
            height_m = height_cm / 100.0
            updated["bmi"] = updated["weight_kg"] / (height_m**2)
            if delta < 0:
                updated["chol"] = updated.get("chol", 220.0) - abs(delta)

        stress_reduction = changes.get("stress_reduction")
        if stress_reduction is not None:
            pct = max(0.0, float(stress_reduction) * progress)
            updated["hrv_ms"] = updated.get("hrv_ms", updated.get("mean_hrv", 40.0)) * (1 + pct / 100.0)
            updated["mean_hrv"] = updated.get("mean_hrv", 40.0) * (1 + pct / 100.0)
            updated["stress_score"] = updated.get("stress_score", updated.get("mean_stress", 50.0)) * (1 - pct / 100.0)
            updated["mean_stress"] = updated.get("mean_stress", 50.0) * (1 - pct / 100.0)

        if changes.get("smoking_cessation"):
            current_thal = int(updated.get("thal", 6) or 6)
            updated["thal"] = max(3, current_thal - math.ceil(1 * progress))

        return updated

    def _predict(self, model_name: str, features: dict[str, Any]) -> dict[str, Any]:
        if model_name == "cardiovascular":
            mapped = {
                "age": features.get("age"),
                "sex": features.get("sex"),
                "cp": features.get("cp"),
                "trestbps": features.get("trestbps", features.get("systolic_bp")),
                "chol": features.get("chol"),
                "fbs": features.get("fbs"),
                "restecg": features.get("restecg"),
                "thalach": features.get("thalach"),
                "exang": features.get("exang"),
                "oldpeak": features.get("oldpeak"),
                "slope": features.get("slope"),
                "ca": features.get("ca"),
                "thal": features.get("thal"),
            }
            return self.predictor.predict_cardiovascular_risk(mapped)
        if model_name == "sleep":
            mapped = {
                "mean_hrv": features.get("mean_hrv", features.get("hrv_ms")),
                "mean_spo2": features.get("mean_spo2", features.get("spo2_percent")),
                "min_spo2": features.get("min_spo2", features.get("spo2_percent")),
                "mean_heart_rate": features.get("mean_heart_rate", features.get("heart_rate")),
                "mean_skin_temp": features.get("mean_skin_temp", features.get("skin_temp_celsius")),
                "mean_stress": features.get("mean_stress", features.get("stress_score")),
                "mean_hour_of_night": features.get("mean_hour_of_night", 2.0),
                "total_sleep_duration": features.get("total_sleep_duration", features.get("sleep_hours", 6.0)),
                "arousal_count": features.get("arousal_count", 1),
            }
            return self.predictor.predict_sleep_risk(mapped)
        mapped = {
            "mean_hrv": features.get("mean_hrv", features.get("hrv_ms")),
            "min_hrv": features.get("min_hrv", features.get("hrv_ms")),
            "mean_hr": features.get("mean_hr", features.get("heart_rate")),
            "hr_variability_std": features.get("hr_variability_std", 5.0),
            "mean_steps": features.get("mean_steps", features.get("steps_per_min", 10.0)),
            "sleep_hours": features.get("sleep_hours", 6.0),
            "sleep_efficiency": features.get("sleep_efficiency", 0.7),
            "mean_spo2": features.get("mean_spo2", features.get("spo2_percent")),
            "activity_minutes": features.get("activity_minutes", 20.0),
            "rolling_mean_hrv_3d": features.get("rolling_mean_hrv_3d", features.get("mean_hrv", features.get("hrv_ms", 40.0))),
            "rolling_mean_steps_3d": features.get("rolling_mean_steps_3d", features.get("mean_steps", features.get("steps_per_min", 10.0))),
        }
        return self.predictor.predict_stress_risk(mapped)

    def simulate(self, baseline_features: dict[str, Any], changes: dict[str, Any], model_name: str) -> dict[str, Any]:
        baseline = self._predict(model_name, baseline_features)
        projected_features = self._apply_changes(baseline_features, changes, progress=1.0)
        projected = self._predict(model_name, projected_features)
        risk_change = projected["risk_score"] - baseline["risk_score"]
        improvement_percent = max(0.0, (baseline["risk_score"] - projected["risk_score"]) * 100.0)
        timeline_days = int(changes.get("horizon_days", 90) or 90)
        confidence = max(0.4, min(0.95, 0.75 - abs(risk_change) * 0.25))
        return {
            "baseline": baseline,
            "projected": projected,
            "change": risk_change,
            "improvement_percent": improvement_percent,
            "timeline_days": timeline_days,
            "confidence": confidence,
            "projected_features": projected_features,
        }

    def simulate_timeline(
        self,
        baseline_features: dict[str, Any],
        changes: dict[str, Any],
        model_name: str,
        days: list[int] | None = None,
    ) -> list[dict[str, float]]:
        days = days or [30, 90, 180, 365]
        timeline = []
        max_day = max(days)
        for day in days:
            progress = min(1.0, day / max_day)
            projected_features = self._apply_changes(baseline_features, changes, progress=progress)
            projected = self._predict(model_name, projected_features)
            timeline.append({"day": float(day), "risk_score": float(projected["risk_score"])})
        return timeline
