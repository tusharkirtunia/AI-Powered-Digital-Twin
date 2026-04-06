"""Initial schema for Digital Twin Health."""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS timescaledb")

    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("hashed_password", sa.String(length=255), nullable=False),
        sa.Column("full_name", sa.String(length=255), nullable=False),
        sa.Column("date_of_birth", sa.Date(), nullable=True),
        sa.Column("gender", sa.String(length=32), nullable=True),
        sa.Column("height_cm", sa.Float(), nullable=True),
        sa.Column("weight_kg", sa.Float(), nullable=True),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("email"),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=False)

    op.create_table(
        "health_records",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("age", sa.Integer(), nullable=False),
        sa.Column("sex", sa.String(length=16), nullable=False),
        sa.Column("chest_pain_type", sa.Integer(), nullable=False),
        sa.Column("resting_bp", sa.Integer(), nullable=False),
        sa.Column("cholesterol", sa.Integer(), nullable=False),
        sa.Column("fasting_blood_sugar", sa.Boolean(), nullable=False),
        sa.Column("resting_ecg", sa.Integer(), nullable=False),
        sa.Column("max_heart_rate", sa.Integer(), nullable=False),
        sa.Column("exercise_angina", sa.Boolean(), nullable=False),
        sa.Column("oldpeak", sa.Float(), nullable=False),
        sa.Column("slope", sa.Integer(), nullable=False),
        sa.Column("num_major_vessels", sa.Integer(), nullable=False),
        sa.Column("thalassemia", sa.String(length=32), nullable=False),
        sa.Column("has_heart_disease", sa.Boolean(), nullable=False),
        sa.Column("source_dataset", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_health_records_user_id", "health_records", ["user_id"], unique=False)

    op.create_table(
        "vitals_timeseries",
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("heart_rate", sa.Float(), nullable=True),
        sa.Column("hrv_ms", sa.Float(), nullable=True),
        sa.Column("steps_per_min", sa.Float(), nullable=True),
        sa.Column("calories_burned", sa.Float(), nullable=True),
        sa.Column("spo2_percent", sa.Float(), nullable=True),
        sa.Column("skin_temp_celsius", sa.Float(), nullable=True),
        sa.Column("activity_type", sa.String(length=32), nullable=True),
        sa.Column("sleep_stage", sa.String(length=16), nullable=True),
        sa.Column("systolic_bp", sa.Float(), nullable=True),
        sa.Column("diastolic_bp", sa.Float(), nullable=True),
        sa.Column("stress_score", sa.Float(), nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("user_id", "timestamp", name="pk_vitals_timeseries"),
    )
    op.create_index(
        "ix_vitals_timeseries_user_timestamp",
        "vitals_timeseries",
        ["user_id", "timestamp"],
        unique=False,
    )
    op.execute("SELECT create_hypertable('vitals_timeseries', 'timestamp', if_not_exists => TRUE)")

    op.create_table(
        "risk_scores",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("scored_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("cardiovascular_risk", sa.Float(), nullable=False),
        sa.Column("sleep_risk", sa.Float(), nullable=False),
        sa.Column("stress_risk", sa.Float(), nullable=False),
        sa.Column("overall_risk", sa.Float(), nullable=False),
        sa.Column("risk_level", sa.String(length=32), nullable=False),
        sa.Column("top_risk_factors", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_risk_scores_user_id", "risk_scores", ["user_id"], unique=False)

    op.create_table(
        "scenarios",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("input_changes", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("baseline_risk", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("projected_risk", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("improvement_percent", sa.Float(), nullable=False),
        sa.Column("time_horizon_days", sa.Integer(), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_scenarios_user_id", "scenarios", ["user_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_scenarios_user_id", table_name="scenarios")
    op.drop_table("scenarios")

    op.drop_index("ix_risk_scores_user_id", table_name="risk_scores")
    op.drop_table("risk_scores")

    op.drop_index("ix_vitals_timeseries_user_timestamp", table_name="vitals_timeseries")
    op.drop_table("vitals_timeseries")

    op.drop_index("ix_health_records_user_id", table_name="health_records")
    op.drop_table("health_records")

    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
