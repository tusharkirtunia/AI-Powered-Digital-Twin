"""Vitals ingestion, query, and streaming endpoints."""

from __future__ import annotations

import json
import logging
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any

import asyncpg
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.middleware.auth import get_current_user, verify_token
from app.models import User, VitalRecord


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/vitals", tags=["vitals"])
active_connections: dict[uuid.UUID, set[WebSocket]] = defaultdict(set)


def _make_asyncpg_dsn(database_url: str) -> str:
    url = make_url(database_url)
    if "+asyncpg" in url.drivername:
        url = url.set(drivername="postgresql")
    return url.render_as_string(hide_password=False)


async def _copy_vitals_records(records: list[tuple[Any, ...]]) -> None:
    if not records:
        return
    conn = await asyncpg.connect(_make_asyncpg_dsn(settings.database_url))
    try:
        await conn.copy_records_to_table(
            "vitals_timeseries",
            records=records,
            columns=[
                "user_id",
                "timestamp",
                "heart_rate",
                "hrv_ms",
                "steps_per_min",
                "calories_burned",
                "spo2_percent",
                "skin_temp_celsius",
                "activity_type",
                "sleep_stage",
                "systolic_bp",
                "diastolic_bp",
                "stress_score",
            ],
        )
    finally:
        await conn.close()


def _cache_key_latest(user_id: uuid.UUID) -> str:
    return f"vitals:latest:{user_id}"


async def _get_redis_client() -> Any | None:
    try:
        import redis.asyncio as redis
    except Exception:
        return None
    try:
        client = redis.from_url(settings.redis_url, decode_responses=True)
        await client.ping()
        return client
    except Exception:
        return None


class VitalIngestItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: uuid.UUID | None = None
    timestamp: datetime
    heart_rate: float | None = None
    hrv_ms: float | None = None
    steps_per_min: float | None = None
    calories_burned: float | None = None
    spo2_percent: float | None = None
    skin_temp_celsius: float | None = None
    activity_type: str | None = None
    sleep_stage: str | None = None
    systolic_bp: float | None = None
    diastolic_bp: float | None = None
    stress_score: float | None = None


class LatestVitalResponse(BaseModel):
    timestamp: datetime
    heart_rate: float | None = None
    hrv_ms: float | None = None
    steps_per_min: float | None = None
    calories_burned: float | None = None
    spo2_percent: float | None = None
    skin_temp_celsius: float | None = None
    activity_type: str | None = None
    sleep_stage: str | None = None
    systolic_bp: float | None = None
    diastolic_bp: float | None = None
    stress_score: float | None = None


def _serialize_vital(row: VitalRecord) -> dict[str, Any]:
    return {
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


def _validate_vital_ranges(item: VitalIngestItem) -> list[str]:
    errors: list[str] = []
    if item.heart_rate is not None and not (20 <= item.heart_rate <= 250):
        errors.append("heart_rate out of range")
    if item.spo2_percent is not None and not (70 <= item.spo2_percent <= 100):
        errors.append("spo2_percent out of range")
    if item.skin_temp_celsius is not None and not (30 <= item.skin_temp_celsius <= 42):
        errors.append("skin_temp_celsius out of range")
    return errors


def _compute_alerts_from_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    alerts = []
    heart_rate = row.get("heart_rate")
    spo2 = row.get("spo2_percent")
    stress = row.get("stress_score")
    if heart_rate is not None and heart_rate >= 140:
        alerts.append({"metric": "hr", "value": heart_rate, "message": "Heart rate elevated"})
    if spo2 is not None and spo2 <= 92:
        alerts.append({"metric": "spo2", "value": spo2, "message": "Oxygen saturation is low"})
    if stress is not None and stress >= 80:
        alerts.append({"metric": "stress", "value": stress, "message": "Stress level is elevated"})
    return alerts


@router.post("/ingest")
async def ingest_vitals(
    payload: list[VitalIngestItem],
    current_user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    if len(payload) == 0:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="At least one reading is required")
    if len(payload) > settings.max_vitals_batch:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Batch size exceeds MAX_VITALS_BATCH={settings.max_vitals_batch}",
        )

    accepted: list[tuple[Any, ...]] = []
    errors: list[dict[str, Any]] = []
    rejected = 0

    for index, item in enumerate(payload):
        item_user_id = item.user_id or current_user.id
        if item_user_id != current_user.id:
            rejected += 1
            errors.append({"index": index, "error": "user_id does not match authenticated user"})
            continue

        item_errors = _validate_vital_ranges(item)
        if item_errors:
            rejected += 1
            for error in item_errors:
                logger.warning("Rejected vital reading for user %s: %s", current_user.id, error)
            errors.append({"index": index, "error": ", ".join(item_errors)})
            continue

        accepted.append(
            (
                item_user_id,
                item.timestamp.astimezone(timezone.utc) if item.timestamp.tzinfo else item.timestamp.replace(tzinfo=timezone.utc),
                item.heart_rate,
                item.hrv_ms,
                item.steps_per_min,
                item.calories_burned,
                item.spo2_percent,
                item.skin_temp_celsius,
                item.activity_type,
                item.sleep_stage,
                item.systolic_bp,
                item.diastolic_bp,
                item.stress_score,
            )
        )

    await _copy_vitals_records(accepted)
    redis_client = await _get_redis_client()
    if redis_client and accepted:
        await redis_client.delete(_cache_key_latest(current_user.id))

    return {"inserted": len(accepted), "rejected": rejected, "errors": errors}


@router.get("/latest", response_model=LatestVitalResponse)
async def latest_vital(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> LatestVitalResponse:
    redis_client = await _get_redis_client()
    cache_key = _cache_key_latest(current_user.id)
    if redis_client:
        cached = await redis_client.get(cache_key)
        if cached:
            payload = json.loads(cached)
            payload["timestamp"] = datetime.fromisoformat(payload["timestamp"])
            return LatestVitalResponse.model_validate(payload)

    latest = await db.scalar(
        select(VitalRecord)
        .where(VitalRecord.user_id == current_user.id)
        .order_by(VitalRecord.timestamp.desc())
        .limit(1)
    )
    if latest is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No vitals found")

    payload = _serialize_vital(latest)
    if redis_client:
        serializable = {**payload, "timestamp": payload["timestamp"].isoformat()}
        await redis_client.set(cache_key, json.dumps(serializable), ex=30)
    return LatestVitalResponse.model_validate(payload)


@router.get("/summary")
async def vitals_summary(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    start_date: datetime | None = Query(default=None),
    end_date: datetime | None = Query(default=None),
) -> dict[str, Any]:
    end = end_date or datetime.now(timezone.utc)
    start = start_date or (end - timedelta(hours=24))

    aggregate_query = text(
        """
        SELECT
          avg(heart_rate) AS mean_heart_rate,
          min(heart_rate) AS min_heart_rate,
          max(heart_rate) AS max_heart_rate,
          stddev_samp(heart_rate) AS std_heart_rate,
          avg(hrv_ms) AS mean_hrv_ms,
          min(hrv_ms) AS min_hrv_ms,
          max(hrv_ms) AS max_hrv_ms,
          stddev_samp(hrv_ms) AS std_hrv_ms,
          avg(spo2_percent) AS mean_spo2_percent,
          min(spo2_percent) AS min_spo2_percent,
          max(spo2_percent) AS max_spo2_percent,
          stddev_samp(spo2_percent) AS std_spo2_percent,
          avg(skin_temp_celsius) AS mean_skin_temp_celsius,
          min(skin_temp_celsius) AS min_skin_temp_celsius,
          max(skin_temp_celsius) AS max_skin_temp_celsius,
          stddev_samp(skin_temp_celsius) AS std_skin_temp_celsius,
          avg(stress_score) AS mean_stress_score,
          min(stress_score) AS min_stress_score,
          max(stress_score) AS max_stress_score,
          stddev_samp(stress_score) AS std_stress_score
        FROM vitals_timeseries
        WHERE user_id = :user_id AND timestamp BETWEEN :start AND :end
        """
    )
    bucket_query = text(
        """
        SELECT
          time_bucket('1 hour', timestamp) AS hour,
          avg(heart_rate) AS avg_heart_rate,
          avg(hrv_ms) AS avg_hrv_ms,
          avg(spo2_percent) AS avg_spo2_percent,
          avg(skin_temp_celsius) AS avg_skin_temp_celsius,
          avg(stress_score) AS avg_stress_score
        FROM vitals_timeseries
        WHERE user_id = :user_id AND timestamp BETWEEN :start AND :end
        GROUP BY hour
        ORDER BY hour
        """
    )

    aggregate_row = (await db.execute(aggregate_query, {"user_id": current_user.id, "start": start, "end": end})).mappings().one()
    bucket_rows = (
        await db.execute(bucket_query, {"user_id": current_user.id, "start": start, "end": end})
    ).mappings().all()

    return {
        "window": {"start_date": start, "end_date": end},
        "aggregate": {key: (float(value) if value is not None else None) for key, value in aggregate_row.items()},
        "by_hour": [
            {
                "hour": row["hour"],
                "avg_heart_rate": float(row["avg_heart_rate"]) if row["avg_heart_rate"] is not None else None,
                "avg_hrv_ms": float(row["avg_hrv_ms"]) if row["avg_hrv_ms"] is not None else None,
                "avg_spo2_percent": float(row["avg_spo2_percent"]) if row["avg_spo2_percent"] is not None else None,
                "avg_skin_temp_celsius": float(row["avg_skin_temp_celsius"]) if row["avg_skin_temp_celsius"] is not None else None,
                "avg_stress_score": float(row["avg_stress_score"]) if row["avg_stress_score"] is not None else None,
            }
            for row in bucket_rows
        ],
    }


@router.get("/anomalies")
async def vitals_anomalies(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    result = await db.execute(
        select(VitalRecord)
        .where(VitalRecord.user_id == current_user.id, VitalRecord.timestamp >= since)
        .order_by(VitalRecord.timestamp.asc())
    )
    rows = list(result.scalars().all())
    if not rows:
        return {"anomalies": []}

    df = pd.DataFrame([_serialize_vital(row) for row in rows])
    metrics = ["heart_rate", "hrv_ms", "spo2_percent", "skin_temp_celsius", "stress_score"]
    anomalies = []
    for metric in metrics:
        series = pd.to_numeric(df[metric], errors="coerce")
        if series.notna().sum() < 2 or float(series.std(ddof=0) or 0.0) == 0.0:
            continue
        zscores = ((series - series.mean()) / series.std(ddof=0)).abs()
        outlier_rows = df[zscores > settings.anomaly_zscore_threshold]
        for _, row in outlier_rows.iterrows():
            anomalies.append(
                {
                    "timestamp": row["timestamp"],
                    "metric": metric,
                    "value": row[metric],
                    "zscore": float(zscores.loc[_]),
                }
            )
    return {"anomalies": anomalies}


@router.websocket("/ws/vitals/{user_id}")
async def vitals_stream(websocket: WebSocket, user_id: uuid.UUID) -> None:
    token = websocket.query_params.get("token")
    if not token:
        auth_header = websocket.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header.split(" ", 1)[1]
    if not token:
        await websocket.close(code=4401, reason="Missing token")
        return

    try:
        payload = verify_token(token)
        token_user_id = uuid.UUID(str(payload["sub"]))
    except Exception:
        await websocket.close(code=4401, reason="Invalid token")
        return

    if token_user_id != user_id:
        await websocket.close(code=4403, reason="Forbidden")
        return

    await websocket.accept()
    await websocket.send_json({
        "type": "connected",
        "data": {
            "user_id": str(user_id)
        },
        "alerts": []
    })
    active_connections[user_id].add(websocket)
    conn = None

    try:
        conn = await asyncpg.connect(_make_asyncpg_dsn(settings.database_url))

        import asyncio
        while True:
            try:
                row = await conn.fetchrow(
                    """
                    SELECT user_id, timestamp, heart_rate, hrv_ms, steps_per_min, calories_burned,
                           spo2_percent, skin_temp_celsius, activity_type, sleep_stage,
                           systolic_bp, diastolic_bp, stress_score
                    FROM vitals_timeseries
                    WHERE user_id = $1
                    ORDER BY timestamp DESC
                    LIMIT 1
                    """,
                    user_id,
                )

                if row:
                    data = dict(row)
                    alerts = _compute_alerts_from_row(data)

                    # UUID is not JSON serializable
                    data.pop("user_id", None)

                    if data.get("timestamp"):
                        data["timestamp"] = data["timestamp"].isoformat()

                    await websocket.send_json(
                        {
                            "type": "vitals_update",
                            "data": data,
                            "alerts": alerts,
                        }
                    )
                else:
                    await websocket.send_json(
                        {"type": "heartbeat", "data": None, "alerts": []}
                    )

            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.exception("Websocket loop error: %s", e)
                try:
                    await websocket.send_json(
                        {"type": "error", "message": "stream failure"}
                    )
                except Exception:
                    break

            await asyncio.sleep(5)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.exception("Websocket stream error: %s", e)
    finally:
        active_connections[user_id].discard(websocket)
        if not active_connections[user_id]:
            active_connections.pop(user_id, None)
        if conn:
            await conn.close()
