"""ETL pipeline for Digital Twin Health."""
 
from __future__ import annotations
 
import asyncio
import json
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Any
 
import asyncpg
import numpy as np
import pandas as pd
from faker import Faker
from passlib.context import CryptContext
from sqlalchemy import func, insert, select
from sqlalchemy.engine import make_url
 
# ── Path setup ──────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"
 
for path in (REPO_ROOT, BACKEND_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
 
from app.database import AsyncSessionLocal
from app.models import HealthRecord, RiskScore, Scenario, User, VitalRecord
 
# ── Constants ────────────────────────────────────────────────────────────────
HEART_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]
HEART_RANGE_RULES = {
    "age":     (20, 90),
    "trestbps":(80, 220),
    "chol":    (100, 600),
    "thalach": (60, 210),
}
 
HEART_INPUT   = REPO_ROOT / "data/raw/heart_disease.csv"
HEART_OUTPUT  = REPO_ROOT / "data/processed/heart_disease_clean.csv"
WEARABLE_INPUT = REPO_ROOT / "data/raw/wearable.csv"
USER_MAP_OUTPUT = REPO_ROOT / "data/processed/user_id_map.json"
ETL_REPORT_OUTPUT = REPO_ROOT / "data/processed/etl_report.json"
 
DEFAULT_PASSWORD = "password123"
PASSWORD_CONTEXT = CryptContext(schemes=["bcrypt_sha256"], deprecated="auto")
MAX_WEARABLE_USERS = 200  # single source of truth for the cap
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
 
def ensure_input_files() -> None:
    missing = [str(p) for p in (HEART_INPUT, WEARABLE_INPUT) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Required input files are missing: {', '.join(missing)}")
 
 
def _make_asyncpg_dsn(database_url: str) -> str:
    url = make_url(database_url)
    if "+asyncpg" in url.drivername:
        url = url.set(drivername="postgresql")
    return url.render_as_string(hide_password=False)
 
 
def _read_wearable_user_ids() -> list[Any]:
    """
    Read the actual unique user_id values present in the wearable CSV.
    Returns up to MAX_WEARABLE_USERS of them as whatever type they are
    natively (int, str, …) so we never accidentally coerce them.
    """
    ids = (
        pd.read_csv(WEARABLE_INPUT, usecols=["user_id"])["user_id"]
        .dropna()
        .drop_duplicates()
    )
    # Try to cast to int; if it fails keep as-is (strings, UUIDs, …)
    try:
        ids = ids.astype(int).sort_values()
    except (ValueError, TypeError):
        ids = ids.sort_values()
 
    return ids.head(MAX_WEARABLE_USERS).tolist()
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Load & clean heart disease data
# ─────────────────────────────────────────────────────────────────────────────
 
def stage1_load_and_clean_heart_data() -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(HEART_INPUT, header=None, names=HEART_COLUMNS, na_values=["?"])
    rows_loaded = len(raw)
 
    cleaned = raw.copy()
    cleaned = cleaned.dropna(subset=["ca", "thal"])
 
    numeric_cols = [c for c in HEART_COLUMNS if c != "target"]
    cleaned[numeric_cols] = cleaned[numeric_cols].apply(pd.to_numeric, errors="coerce")
    cleaned["target"] = pd.to_numeric(cleaned["target"], errors="coerce")
    cleaned = cleaned.dropna(subset=HEART_COLUMNS)
 
    range_mask = pd.Series(True, index=cleaned.index)
    for col, (lo, hi) in HEART_RANGE_RULES.items():
        range_mask &= cleaned[col].between(lo, hi)
    cleaned = cleaned.loc[range_mask].copy()
 
    cleaned["target"] = (cleaned["target"].astype(int) > 0).astype(int)
    for col in ["ca", "thal", "sex", "cp", "fbs", "restecg", "exang", "slope"]:
        cleaned[col] = cleaned[col].astype(int)
 
    HEART_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(HEART_OUTPUT, index=False)
 
    rows_dropped = rows_loaded - len(cleaned)
    dist = cleaned["target"].value_counts().sort_index().to_dict()
    total = sum(dist.values())
 
    print(f"[STAGE 1] Heart disease: {len(cleaned)} rows loaded, {rows_dropped} dropped (missing ca/thal)")
    print(f"[STAGE 1] Class distribution: 0={dist.get(0,0)} ({dist.get(0,0)/total*100:.1f}%), "
          f"1={dist.get(1,0)} ({dist.get(1,0)/total*100:.1f}%)")
 
    return cleaned.reset_index(drop=True), {
        "rows_loaded": rows_loaded,
        "rows_clean": len(cleaned),
        "rows_dropped": rows_dropped,
        "class_distribution": dist,
    }
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Create users
# ─────────────────────────────────────────────────────────────────────────────
 
async def stage2_create_synthetic_users(
    heart_df: pd.DataFrame,
) -> tuple[dict[int, uuid.UUID], dict[Any, uuid.UUID], dict[str, Any]]:
    """
    Returns:
        heart_user_ids   – maps heart_df row index → UUID
        wearable_user_ids – maps native wearable CSV user_id value → UUID
    """
    faker = Faker()
    Faker.seed(2026)
 
    # ── Heart users (one per unique pattern) ─────────────────────────────────
    unique_patterns = heart_df.drop_duplicates().reset_index(drop=True)
    pattern_to_uuid: dict[tuple, uuid.UUID] = {
        tuple(row): uuid.uuid4() for _, row in unique_patterns.iterrows()
    }
    heart_user_ids: dict[int, uuid.UUID] = {
        int(idx): pattern_to_uuid[tuple(row)]
        for idx, row in heart_df.iterrows()
    }
 
    # ── Wearable users ───────────────────────────────────────────────────────
    # Use the SAME helper that stage4 will use so the key domains match exactly.
    wearable_source_ids = _read_wearable_user_ids()
    wearable_user_ids: dict[Any, uuid.UUID] = {
        src_id: uuid.uuid4() for src_id in wearable_source_ids
    }
 
    # ── Build DB rows ────────────────────────────────────────────────────────
    hashed_pw = PASSWORD_CONTEXT.hash(DEFAULT_PASSWORD)
    user_rows: list[dict[str, Any]] = []
 
    for uid in set(heart_user_ids.values()):
        user_rows.append({
            "id": uid,
            "email": f"{uuid.uuid4()}@example.com",
            "hashed_password": hashed_pw,
            "full_name": faker.name(),
            "date_of_birth": faker.date_of_birth(minimum_age=30, maximum_age=80),
            "gender": faker.random_element(["female", "male"]),
            "height_cm": round(faker.pyfloat(min_value=150, max_value=195, right_digits=1), 1),
            "weight_kg": round(faker.pyfloat(min_value=50,  max_value=120, right_digits=1), 1),
            "role": "user",
            "is_active": True,
        })
 
    for uid in wearable_user_ids.values():
        user_rows.append({
            "id": uid,
            "email": f"{uuid.uuid4()}@example.com",
            "hashed_password": hashed_pw,
            "full_name": faker.name(),
            "date_of_birth": faker.date_of_birth(minimum_age=18, maximum_age=75),
            "gender": faker.random_element(["female", "male", "non-binary"]),
            "height_cm": round(faker.pyfloat(min_value=150, max_value=200, right_digits=1), 1),
            "weight_kg": round(faker.pyfloat(min_value=48,  max_value=140, right_digits=1), 1),
            "role": "user",
            "is_active": True,
        })
 
    async with AsyncSessionLocal() as session:
        await session.execute(insert(User), user_rows)
        await session.commit()
 
    # Persist mapping for downstream reference
    USER_MAP_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    USER_MAP_OUTPUT.write_text(json.dumps({
        "heart_records":   {str(k): str(v) for k, v in heart_user_ids.items()},
        "wearable_users":  {str(k): str(v) for k, v in wearable_user_ids.items()},
    }, indent=2), encoding="utf-8")
 
    n_heart = len(set(heart_user_ids.values()))
    n_wear  = len(wearable_user_ids)
 
    print(f"[STAGE 2] {len(user_rows)} users created")
 
    return heart_user_ids, wearable_user_ids, {
        "heart_users_created": n_heart,
        "wearable_users_created": n_wear,
        "total_users_created": len(user_rows),
    }
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Load health records
# ─────────────────────────────────────────────────────────────────────────────
 
async def stage3_load_health_records(
    heart_df: pd.DataFrame,
    heart_user_ids: dict[int, uuid.UUID],
) -> dict[str, Any]:
    records = [
        {
            "id": uuid.uuid4(),
            "user_id": heart_user_ids[int(idx)],
            "age": int(row["age"]),
            "sex": "female" if int(row["sex"]) == 0 else "male",
            "chest_pain_type": int(row["cp"]),
            "resting_bp": int(row["trestbps"]),
            "cholesterol": int(row["chol"]),
            "fasting_blood_sugar": bool(int(row["fbs"])),
            "resting_ecg": int(row["restecg"]),
            "max_heart_rate": int(row["thalach"]),
            "exercise_angina": bool(int(row["exang"])),
            "oldpeak": float(row["oldpeak"]),
            "slope": int(row["slope"]),
            "num_major_vessels": int(row["ca"]),
            "thalassemia": str(int(row["thal"])),
            "has_heart_disease": bool(int(row["target"])),
            "source_dataset": "uci_heart_disease",
        }
        for idx, row in heart_df.iterrows()
    ]
    async with AsyncSessionLocal() as session:
        await session.execute(insert(HealthRecord), records)
        await session.commit()
 
    print(f"[STAGE 3] {len(records)} health records inserted")
    return {"health_records_inserted": len(records)}
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — Load wearable vitals  (THE FIX IS HERE)
# ─────────────────────────────────────────────────────────────────────────────
 
def _normalise_uid(value: Any, target_type: type) -> Any:
    """Cast a single user_id value to target_type; return None on failure."""
    try:
        return target_type(value)
    except (ValueError, TypeError):
        return None
 
 
def _clean_wearable_chunk(
    chunk: pd.DataFrame,
    wearable_user_ids: dict[Any, uuid.UUID],
    uid_type: type,
) -> tuple[pd.DataFrame, int, int]:
    """
    Clean one 10k-row chunk from the wearable CSV.
 
    uid_type is the Python type of wearable_user_ids' keys (int or str).
    We cast chunk["user_id"] to the same type before filtering so the
    .isin() check actually finds rows.
    """
    chunk = chunk.copy()
 
    # ── 1. Normalise user_id to the same domain as the dict keys ────────────
    chunk["user_id"] = chunk["user_id"].apply(lambda v: _normalise_uid(v, uid_type))
    chunk = chunk.dropna(subset=["user_id"])
    # Keep only rows whose user_id appears in our mapping
    valid_ids = set(wearable_user_ids.keys())
    chunk = chunk[chunk["user_id"].isin(valid_ids)]
    if chunk.empty:
        return pd.DataFrame(), 0, 0
 
    # ── 2. Parse timestamps ──────────────────────────────────────────────────
    chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce", utc=True)
    chunk = chunk.dropna(subset=["timestamp"])
    if chunk.empty:
        return pd.DataFrame(), 0, 0
 
    # Floor to 5-minute grid and drop exact duplicates
    chunk["timestamp"] = chunk["timestamp"].dt.floor("5min")
    chunk = chunk.drop_duplicates(subset=["user_id", "timestamp"])
 
    # ── 3. Per-user forward-fill (limit=2 intervals ≈ 10 min gaps) ──────────
    fill_cols = [
        "heart_rate", "hrv_ms", "steps_per_min", "calories_burned",
        "spo2_percent", "skin_temp_celsius", "activity_type", "sleep_stage",
        "systolic_bp", "diastolic_bp", "stress_score",
    ]
    # Only forward-fill columns that actually exist in the chunk
    fill_cols = [c for c in fill_cols if c in chunk.columns]
 
    chunk = chunk.sort_values(["user_id", "timestamp"])
 
    filled_parts = []
    for uid, grp in chunk.groupby("user_id", sort=False):
        grp = grp.set_index("timestamp")
        grp[fill_cols] = grp[fill_cols].ffill(limit=2)
        grp = grp.reset_index()
        grp["user_id"] = uid          # restore scalar (not index)
        filled_parts.append(grp)
 
    if not filled_parts:
        return pd.DataFrame(), 0, 0
    chunk = pd.concat(filled_parts, ignore_index=True)
 
    # ── 4. Drop rows still missing the two mandatory numeric columns ─────────
    required = [c for c in ("heart_rate", "spo2_percent") if c in chunk.columns]
    before = len(chunk)
    chunk = chunk.dropna(subset=required)
    dropped_missing = before - len(chunk)
 
    # ── 5. Clip outliers instead of dropping ────────────────────────────────
    outlier_mask = pd.Series(False, index=chunk.index)
    if "heart_rate" in chunk.columns:
        outlier_mask |= ~chunk["heart_rate"].between(30, 220)
    if "spo2_percent" in chunk.columns:
        outlier_mask |= ~chunk["spo2_percent"].between(70, 100)
    clipped = int(outlier_mask.sum())
    if "heart_rate" in chunk.columns:
        chunk["heart_rate"] = chunk["heart_rate"].clip(30, 220)
    if "spo2_percent" in chunk.columns:
        chunk["spo2_percent"] = chunk["spo2_percent"].clip(70, 100)
 
    # ── 6. Map source user_id → UUID ────────────────────────────────────────
    chunk["user_id"] = chunk["user_id"].map(wearable_user_ids)
    chunk = chunk.dropna(subset=["user_id"])
 
    # ── 7. Sanitise sleep_stage (NaN → None) ────────────────────────────────
    if "sleep_stage" in chunk.columns:
        chunk["sleep_stage"] = chunk["sleep_stage"].where(chunk["sleep_stage"].notna(), None)
 
    return chunk, dropped_missing, clipped
 
 
async def stage4_load_wearable_vitals(
    wearable_user_ids: dict[Any, uuid.UUID],
    database_url: str,
) -> dict[str, Any]:
    if not wearable_user_ids:
        print("[STAGE 4] No wearable users — skipping vitals load")
        return {"vitals_inserted": 0, "rows_dropped_missing": 0,
                "rows_clipped_outliers": 0, "rows_dropped_outliers": 0}
 
    dsn = _make_asyncpg_dsn(database_url)
 
    # Determine the Python type of the keys so _clean_wearable_chunk can match
    sample_key = next(iter(wearable_user_ids))
    uid_type = type(sample_key)
 
    total_inserted = 0
    total_dropped_missing = 0
    total_clipped = 0
    seen: set[tuple] = set()
 
    DB_COLUMNS = [
        "user_id", "timestamp", "heart_rate", "hrv_ms", "steps_per_min",
        "calories_burned", "spo2_percent", "skin_temp_celsius",
        "activity_type", "sleep_stage", "systolic_bp", "diastolic_bp",
        "stress_score",
    ]
 
    conn = await asyncpg.connect(dsn)
    try:
        for chunk_num, chunk in enumerate(pd.read_csv(WEARABLE_INPUT, chunksize=10_000)):
            cleaned, dropped_missing, clipped = _clean_wearable_chunk(
                chunk, wearable_user_ids, uid_type
            )
            total_dropped_missing += dropped_missing
            total_clipped += clipped
 
            if cleaned.empty:
                continue
 
            # Build records list — only columns that exist in the chunk
            available = [c for c in DB_COLUMNS if c in cleaned.columns or c == "user_id"]
            records = []
            for row in cleaned.itertuples(index=False):
                uid = getattr(row, "user_id", None)
                ts  = getattr(row, "timestamp", None)
                if uid is None or ts is None:
                    continue
                key = (uid, ts)
                if key in seen:
                    continue
                seen.add(key)
 
                def _f(attr: str) -> Any:
                    v = getattr(row, attr, None)
                    if v is None:
                        return None
                    if isinstance(v, float) and math.isnan(v):
                        return None
                    return v
 
                records.append((
                    uid,
                    ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts,
                    _f("heart_rate"),
                    _f("hrv_ms"),
                    _f("steps_per_min"),
                    _f("calories_burned"),
                    _f("spo2_percent"),
                    _f("skin_temp_celsius"),
                    _f("activity_type"),
                    _f("sleep_stage"),
                    _f("systolic_bp"),
                    _f("diastolic_bp"),
                    _f("stress_score"),
                ))
 
            if not records:
                continue
 
            # Insert in one transaction per chunk
            async with conn.transaction():
                await conn.copy_records_to_table(
                    "vitals_timeseries",
                    records=records,
                    columns=DB_COLUMNS,
                )
            total_inserted += len(records)
 
            if (chunk_num + 1) % 50 == 0:
                print(f"  [STAGE 4] ... {total_inserted:,} rows inserted so far")
 
    finally:
        await conn.close()
 
    n_users = len(wearable_user_ids)
    if total_inserted > 0 and n_users > 0:
        avg_per_user = total_inserted // n_users
        # Approximate days and intervals for the summary comment
        approx_days = avg_per_user // 288 if avg_per_user >= 288 else 1
        approx_intervals = avg_per_user // max(approx_days, 1)
        breakdown = f"({n_users} users x ~{approx_days} days x ~{approx_intervals} per day)"
    else:
        breakdown = ""
    print(f"[STAGE 4] {total_inserted:,} vitals rows inserted {breakdown}")
    return {
        "vitals_inserted": total_inserted,
        "rows_dropped_missing": total_dropped_missing,
        "rows_clipped_outliers": total_clipped,
        "rows_dropped_outliers": 0,
    }
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Stage 5 — Validate & write report
# ─────────────────────────────────────────────────────────────────────────────
 
async def stage5_validate_and_report(stats: dict[str, Any]) -> None:
    model_map = {
        "users":             User,
        "health_records":    HealthRecord,
        "vitals_timeseries": VitalRecord,
        "risk_scores":       RiskScore,
        "scenarios":         Scenario,
    }
    table_counts: dict[str, int] = {}
 
    async with AsyncSessionLocal() as session:
        for name, model in model_map.items():
            count = await session.scalar(select(func.count()).select_from(model))
            table_counts[name] = int(count or 0)
 
    vitals_count = table_counts["vitals_timeseries"]
    health_count = table_counts["health_records"]
 
    assert health_count >= 250, (
        f"health_records has only {health_count} rows (expected ≥ 250)"
    )
 
    # Adaptive threshold: real wearable data is sparse.
    # We require at least 1,000 rows to confirm something was actually loaded.
    min_vitals = 1_000
    assert vitals_count >= min_vitals, (
        f"vitals_timeseries has only {vitals_count} rows (expected ≥ {min_vitals:,}).\n"
        "Check that data/raw/wearable.csv exists and its user_id values match "
        "those read by _read_wearable_user_ids()."
    )
 
    print(f"[STAGE 5] Validation PASSED")
 
    stats["table_counts"] = table_counts
    ETL_REPORT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    ETL_REPORT_OUTPUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
 
async def main() -> None:
    ensure_input_files()
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is required.")
 
    report: dict[str, Any] = {}
 
    heart_df, s1 = stage1_load_and_clean_heart_data()
    report["stage1"] = s1
 
    heart_user_ids, wearable_user_ids, s2 = await stage2_create_synthetic_users(heart_df)
    report["stage2"] = s2
 
    s3 = await stage3_load_health_records(heart_df, heart_user_ids)
    report["stage3"] = s3
 
    s4 = await stage4_load_wearable_vitals(wearable_user_ids, database_url)
    report["stage4"] = s4
 
    await stage5_validate_and_report(report)
 
 
if __name__ == "__main__":
    asyncio.run(main())