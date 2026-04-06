"""Health record model."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class HealthRecord(Base):
    __tablename__ = "health_records"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    age: Mapped[int] = mapped_column(Integer, nullable=False)
    sex: Mapped[str] = mapped_column(String(16), nullable=False)
    chest_pain_type: Mapped[int] = mapped_column(Integer, nullable=False)
    resting_bp: Mapped[int] = mapped_column(Integer, nullable=False)
    cholesterol: Mapped[int] = mapped_column(Integer, nullable=False)
    fasting_blood_sugar: Mapped[bool] = mapped_column(Boolean, nullable=False)
    resting_ecg: Mapped[int] = mapped_column(Integer, nullable=False)
    max_heart_rate: Mapped[int] = mapped_column(Integer, nullable=False)
    exercise_angina: Mapped[bool] = mapped_column(Boolean, nullable=False)
    oldpeak: Mapped[float] = mapped_column(Float, nullable=False)
    slope: Mapped[int] = mapped_column(Integer, nullable=False)
    num_major_vessels: Mapped[int] = mapped_column(Integer, nullable=False)
    thalassemia: Mapped[str] = mapped_column(String(32), nullable=False)
    has_heart_disease: Mapped[bool] = mapped_column(Boolean, nullable=False)
    source_dataset: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
