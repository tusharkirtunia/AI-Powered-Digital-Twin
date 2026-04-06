"""SHAP-style explainability helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.ml.predict import risk_label_from_probability


RECOMMENDATIONS = {
    "trestbps": "Bringing resting blood pressure down with regular monitoring, exercise, and diet can improve cardiovascular outlook.",
    "chol": "Reducing cholesterol through nutrition changes and prescribed therapy may lower long-term risk.",
    "oldpeak": "Discuss exercise tolerance and chest-pain symptoms with your care team to improve exertional recovery.",
    "mean_hrv": "Improving recovery, sleep quality, and stress management can help raise heart rate variability.",
    "min_spo2": "If overnight oxygen saturation stays low, consider a sleep evaluation and airway-focused interventions.",
    "arousal_count": "Reducing nighttime disruptions and improving sleep hygiene can lower repeated arousals.",
    "mean_stress": "Daily stress-reduction routines such as breathing, breaks, and movement can help reduce risk.",
    "sleep_hours": "Aiming for at least seven hours of sleep most nights can improve both recovery and stress resilience.",
}


class HealthExplainer:
    """Compute feature contributions and generate narrative summaries."""

    def explain_prediction(
        self,
        model: Any,
        X_input: np.ndarray,
        feature_names: list[str],
        input_values: dict[str, Any] | None = None,
        explainer_bundle: dict[str, Any] | None = None,
        n_top: int = 5,
    ) -> dict[str, Any]:
        shap_values = np.zeros(len(feature_names), dtype=float)
        base_value = 0.0

        if explainer_bundle and explainer_bundle.get("explainer") is not None:
            try:
                explainer = explainer_bundle["explainer"]
                values = explainer.shap_values(X_input)
                if isinstance(values, list):
                    values = values[-1]
                shap_values = np.asarray(values[0], dtype=float)
                expected = getattr(explainer, "expected_value", 0.0)
                if isinstance(expected, (list, tuple, np.ndarray)):
                    expected = expected[-1]
                base_value = float(expected)
            except Exception:
                shap_values = np.zeros(len(feature_names), dtype=float)
                base_value = 0.0

        top_indices = np.argsort(np.abs(shap_values))[::-1][:n_top]
        top_features = []
        input_values = input_values or {}
        for index in top_indices:
            shap_value = float(shap_values[index])
            feature_name = feature_names[index] if index < len(feature_names) else f"feature_{index}"
            raw_feature_name = feature_name.split("__")[-1]
            top_features.append(
                {
                    "feature": raw_feature_name,
                    "value": input_values.get(raw_feature_name, input_values.get(feature_name)),
                    "shap": shap_value,
                    "direction": "increases_risk" if shap_value >= 0 else "decreases_risk",
                }
            )
        return {"base_value": base_value, "top_features": top_features}

    def generate_natural_language_summary(
        self,
        risk_type: str,
        risk_score: float,
        top_features: list[dict[str, Any]],
    ) -> str:
        label = risk_label_from_probability(risk_score)
        padded_features = top_features[:3] + [{"feature": "overall health profile", "direction": "has mixed influence"}] * 3
        first, second, third = padded_features[:3]
        recommendation = RECOMMENDATIONS.get(
            first["feature"],
            "A balanced focus on sleep, recovery, movement, and routine monitoring can help improve this risk area.",
        )
        return (
            f"Your {risk_type} risk score is {risk_score:.0%} ({label}). "
            f"The three main factors are: {first['feature']} ({first['direction']}), "
            f"{second['feature']} ({second['direction']}), and {third['feature']} ({third['direction']}). "
            f"{recommendation}"
        )
