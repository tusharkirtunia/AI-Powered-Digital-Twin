"""Scenario request and response schemas."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ScenarioRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    changes: dict
    horizon_days: int = Field(default=90, ge=1, le=3650)
    model_name: str = Field(default="overall", pattern="^(overall|cardiovascular|sleep|stress)$")


class ScenarioResponse(BaseModel):
    scenario_id: UUID
    name: str
    baseline: dict
    projected: dict
    change: float
    improvement_percent: float
    timeline_days: int
    confidence: float


class ScenarioListEntry(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    created_at: datetime
    name: str
    input_changes: dict
    baseline_risk: dict
    projected_risk: dict
    improvement_percent: float
    time_horizon_days: int
    explanation: str | None = None


class ScenarioTimelinePoint(BaseModel):
    day: float
    risk_score: float
