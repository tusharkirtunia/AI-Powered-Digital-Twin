"""Prediction, explainability, and scenario endpoints."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.ml.explain import HealthExplainer
from app.ml.predict import HEART_FEATURES, SLEEP_FEATURES, STRESS_FEATURES, get_predictor, risk_label_from_probability
from app.ml.simulate import ScenarioSimulator
from app.models import HealthRecord, RiskScore, Scenario, User, VitalRecord
from app.routers.users import get_current_user
from app.schemas.predictions import ExplainRequest, ExplainResponse, FullPredictionResponse, RiskHistoryEntry
from app.schemas.scenarios import ScenarioListEntry, ScenarioRequest, ScenarioResponse, ScenarioTimelinePoint


router = APIRouter(tags=["predictions"])
predictor = get_predictor()
explainer = HealthExplainer()
simulator = ScenarioSimulator()


def _json_safe(value: Any) -> Any:
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


async def _get_baseline_features(user_id: uuid.UUID, db: AsyncSession) -> dict[str, dict]:
    health_record = await db.scalar(select(HealthRecord).where(HealthRecord.user_id == user_id).limit(1))
    if health_record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Health record not found")

    vitals_result = await db.execute(
        select(VitalRecord).where(VitalRecord.user_id == user_id).order_by(VitalRecord.timestamp.asc())
    )
    vitals = list(vitals_result.scalars().all())
    vitals_df = predictor._vitals_to_dataframe(vitals) if vitals else predictor._vitals_to_dataframe([])

    return {
        "cardiovascular": predictor.heart_features_from_record(health_record),
        "sleep": predictor.sleep_features_from_vitals(vitals_df),
        "stress": predictor.stress_features_from_vitals(vitals_df),
    }


def _overall_from_predictions(predictions: dict[str, dict]) -> tuple[float, str]:
    overall = (
        0.4 * predictions["cardiovascular"]["risk_score"]
        + 0.3 * predictions["sleep"]["risk_score"]
        + 0.3 * predictions["stress"]["risk_score"]
    )
    return overall, risk_label_from_probability(overall)


@router.post("/api/predict/full", response_model=FullPredictionResponse)
async def predict_full(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> FullPredictionResponse:
    try:
        result = await predictor.predict_all(str(current_user.id), db)
    except ValueError as exc:
        await db.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return FullPredictionResponse.model_validate(result)


@router.get("/api/predict/history", response_model=list[RiskHistoryEntry])
async def prediction_history(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[RiskHistoryEntry]:
    result = await db.execute(
        select(RiskScore)
        .where(RiskScore.user_id == current_user.id)
        .order_by(RiskScore.scored_at.desc())
        .limit(30)
    )
    return [RiskHistoryEntry.model_validate(record) for record in result.scalars().all()]


@router.post("/api/explain", response_model=ExplainResponse)
async def explain_prediction(
    payload: ExplainRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ExplainResponse:
    if payload.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Cannot explain another user's prediction")

    baseline = await _get_baseline_features(current_user.id, db)
    model_map = {
        "cardiovascular": (predictor.heart_model, baseline["cardiovascular"], HEART_FEATURES, predictor.predict_cardiovascular_risk),
        "sleep": (predictor.sleep_model, baseline["sleep"], SLEEP_FEATURES, predictor.predict_sleep_risk),
        "stress": (predictor.stress_model, baseline["stress"], STRESS_FEATURES, predictor.predict_stress_risk),
    }
    model, feature_values, columns, predict_fn = model_map[payload.risk_type]
    _raw_df, transformed = predictor.preprocess_for_model(model, feature_values, columns)
    feature_names = predictor.get_feature_names(model, columns)
    explanation = explainer.explain_prediction(
        model,
        transformed,
        feature_names,
        input_values=feature_values,
        explainer_bundle=predictor.explainers[payload.risk_type],
    )
    prediction = predict_fn(feature_values)
    summary = explainer.generate_natural_language_summary(
        payload.risk_type,
        prediction["risk_score"],
        explanation["top_features"],
    )
    return ExplainResponse(
        risk_type=payload.risk_type,
        risk_score=prediction["risk_score"],
        base_value=explanation["base_value"],
        top_features=explanation["top_features"],
        summary=summary,
    )


@router.post("/api/scenarios", response_model=ScenarioResponse, status_code=status.HTTP_201_CREATED)
async def create_scenario(
    payload: ScenarioRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ScenarioResponse:
    baseline_features = await _get_baseline_features(current_user.id, db)

    if payload.model_name == "overall":
        baseline_predictions = {
            "cardiovascular": predictor.predict_cardiovascular_risk(baseline_features["cardiovascular"]),
            "sleep": predictor.predict_sleep_risk(baseline_features["sleep"]),
            "stress": predictor.predict_stress_risk(baseline_features["stress"]),
        }
        baseline_risk, baseline_label = _overall_from_predictions(baseline_predictions)
        merged_baseline = {
            **baseline_features["cardiovascular"],
            **baseline_features["sleep"],
            **baseline_features["stress"],
        }
        projected_merged = simulator._apply_changes(merged_baseline, payload.changes)
        projected_predictions = {
            "cardiovascular": predictor.predict_cardiovascular_risk(projected_merged),
            "sleep": predictor.predict_sleep_risk(projected_merged),
            "stress": predictor.predict_stress_risk(projected_merged),
        }
        projected_risk, projected_label = _overall_from_predictions(projected_predictions)
        change = projected_risk - baseline_risk
        improvement_percent = max(0.0, (baseline_risk - projected_risk) * 100.0)
        confidence = max(0.4, min(0.95, 0.75 - abs(change) * 0.25))
        baseline_result = {"overall_risk": baseline_risk, "overall_label": baseline_label, **baseline_predictions}
        projected_result = {"overall_risk": projected_risk, "overall_label": projected_label, **projected_predictions}
        timeline = []
        for point in [30, 90, 180, 365]:
            progress = min(1.0, point / max(365, payload.horizon_days))
            staged_features = simulator._apply_changes(merged_baseline, payload.changes, progress=progress)
            staged_predictions = {
                "cardiovascular": predictor.predict_cardiovascular_risk(staged_features),
                "sleep": predictor.predict_sleep_risk(staged_features),
                "stress": predictor.predict_stress_risk(staged_features),
            }
            risk_score, _ = _overall_from_predictions(staged_predictions)
            timeline.append({"day": float(point), "risk_score": float(risk_score)})
    else:
        simulation = simulator.simulate(
            baseline_features[payload.model_name],
            {**payload.changes, "horizon_days": payload.horizon_days},
            payload.model_name,
        )
        baseline_result = simulation["baseline"]
        projected_result = simulation["projected"]
        change = simulation["change"]
        improvement_percent = simulation["improvement_percent"]
        confidence = simulation["confidence"]
        timeline = simulator.simulate_timeline(baseline_features[payload.model_name], payload.changes, payload.model_name)

    scenario = Scenario(
        user_id=current_user.id,
        name=payload.name,
        input_changes=_json_safe({**payload.changes, "model_name": payload.model_name, "timeline": timeline}),
        baseline_risk=_json_safe(baseline_result),
        projected_risk=_json_safe(projected_result),
        improvement_percent=improvement_percent,
        time_horizon_days=payload.horizon_days,
        explanation=f"Scenario simulation for {payload.model_name} risk.",
    )
    db.add(scenario)
    await db.commit()
    await db.refresh(scenario)

    return ScenarioResponse(
        scenario_id=scenario.id,
        name=scenario.name,
        baseline=scenario.baseline_risk,
        projected=scenario.projected_risk,
        change=change,
        improvement_percent=scenario.improvement_percent,
        timeline_days=scenario.time_horizon_days,
        confidence=confidence,
    )


@router.get("/api/scenarios", response_model=list[ScenarioListEntry])
async def list_scenarios(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[ScenarioListEntry]:
    result = await db.execute(
        select(Scenario).where(Scenario.user_id == current_user.id).order_by(Scenario.created_at.desc())
    )
    return [ScenarioListEntry.model_validate(item) for item in result.scalars().all()]


@router.get("/api/scenarios/{scenario_id}/timeline", response_model=list[ScenarioTimelinePoint])
async def get_scenario_timeline(
    scenario_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[ScenarioTimelinePoint]:
    scenario = await db.scalar(
        select(Scenario).where(Scenario.id == scenario_id, Scenario.user_id == current_user.id).limit(1)
    )
    if scenario is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scenario not found")
    timeline = scenario.input_changes.get("timeline", [])
    return [ScenarioTimelinePoint.model_validate(point) for point in timeline]

@router.post("/api/debug/predict")
async def debug_predict():
    return {"status": "router working"}


@router.post("/api/debug/full")
async def debug_full():
    features = {
        "mean_spo2": 97,
        "mean_heart_rate": 72,
        "mean_skin_temp": 36.5,
        "mean_stress": 25,
        "mean_hour_of_night": 2,
        "total_sleep_duration": 7.5,
        "arousal_count": 3,
        "mean_hrv": 60
    }

    return {
        "sleep": predictor.predict_sleep_risk(features),
    }

@router.post("/api/debug/explain")
async def debug_explain():
    features = {
        "mean_spo2": 97,
        "mean_heart_rate": 72,
        "mean_skin_temp": 36.5,
        "mean_stress": 25,
        "mean_hour_of_night": 2,
        "total_sleep_duration": 7.5,
        "arousal_count": 3,
        "mean_hrv": 60
    }

    prediction = predictor.predict_sleep_risk(features)

    raw_df, transformed = predictor.preprocess_for_model(
        predictor.sleep_model,
        features,
        SLEEP_FEATURES
    )

    feature_names = predictor.get_feature_names(
        predictor.sleep_model,
        SLEEP_FEATURES
    )

    explanation = explainer.explain_prediction(
        predictor.sleep_model,
        transformed,
        feature_names,
        input_values=features,
        explainer_bundle=predictor.explainers["sleep"]
    )

    return {
        "prediction": prediction,
        "explanation": explanation
    }

@router.post("/api/debug/simulate")
async def debug_simulate():
    baseline = {
        "mean_spo2": 97,
        "mean_heart_rate": 72,
        "mean_skin_temp": 36.5,
        "mean_stress": 25,
        "mean_hour_of_night": 2,
        "total_sleep_duration": 6,
        "arousal_count": 6,
        "mean_hrv": 40
    }

    changes = {
        "sleep_hours": 8
    }

    return simulator.simulate(
        baseline,
        changes,
        "sleep"
    )