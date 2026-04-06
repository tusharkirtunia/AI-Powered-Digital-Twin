"""Vitals schemas."""

from datetime import datetime

from pydantic import BaseModel


class VitalRecordIn(BaseModel):
    user_id: int
    timestamp: datetime
    heart_rate: float | None = None
    hrv_ms: float | None = None
    spo2_percent: float | None = None
    activity_type: str | None = None
