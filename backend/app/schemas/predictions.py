"""Prediction and explainability schemas."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DomainPrediction(BaseModel):
    risk_score: float
    risk_label: str
    probability: float


class FullPredictionResponse(BaseModel):
    user_id: str
    cardiovascular: DomainPrediction
    sleep: DomainPrediction
    stress: DomainPrediction
    overall_risk: float
    overall_label: str
    saved_risk_score_id: str
    features_used: dict


class RiskHistoryEntry(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    scored_at: datetime
    cardiovascular_risk: float
    sleep_risk: float
    stress_risk: float
    overall_risk: float
    risk_level: str
    top_risk_factors: dict
    model_version: str


class ExplainRequest(BaseModel):
    risk_type: str = Field(pattern="^(cardiovascular|sleep|stress)$")
    user_id: UUID


class ExplainedFeature(BaseModel):
    feature: str
    value: float | int | str | None
    shap: float
    direction: str


class ExplainResponse(BaseModel):
    risk_type: str
    risk_score: float
    base_value: float
    top_features: list[ExplainedFeature]
    summary: str
