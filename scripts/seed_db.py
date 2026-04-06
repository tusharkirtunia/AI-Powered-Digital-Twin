"""Seed demo data into the database."""

from __future__ import annotations

import asyncio
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from passlib.context import CryptContext
from sqlalchemy import insert, select


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"

for path in (REPO_ROOT, BACKEND_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from app.database import AsyncSessionLocal
from app.models import RiskScore, Scenario, User


PASSWORD_CONTEXT = CryptContext(schemes=["bcrypt"], deprecated="auto")


async def main() -> None:
    admin_email = "admin@digitaltwin.health"
    admin_password = "Admin2026!"

    async with AsyncSessionLocal() as session:
        existing_user = await session.scalar(select(User).where(User.email == admin_email))
        if existing_user is None:
            admin_user = User(
                id=uuid.uuid4(),
                email=admin_email,
                hashed_password=PASSWORD_CONTEXT.hash(admin_password),
                full_name="Digital Twin Admin",
                gender="prefer_not_to_say",
                height_cm=175.0,
                weight_kg=72.0,
                role="admin",
                is_active=True,
            )
            session.add(admin_user)
            await session.flush()
        else:
            admin_user = existing_user
            admin_user.role = "admin"
            admin_user.is_active = True

        existing_scores = await session.scalar(
            select(RiskScore).where(RiskScore.user_id == admin_user.id).limit(1)
        )
        if existing_scores is None:
            score_rows = []
            now = datetime.now(timezone.utc)
            for offset, overall_risk in enumerate([0.22, 0.31, 0.38, 0.44, 0.52]):
                score_rows.append(
                    {
                        "id": uuid.uuid4(),
                        "user_id": admin_user.id,
                        "scored_at": now - timedelta(days=4 - offset),
                        "cardiovascular_risk": round(overall_risk + 0.05, 2),
                        "sleep_risk": round(overall_risk - 0.03, 2),
                        "stress_risk": round(overall_risk + 0.01, 2),
                        "overall_risk": overall_risk,
                        "risk_level": "low" if overall_risk < 0.3 else "moderate" if overall_risk < 0.6 else "high",
                        "top_risk_factors": {
                            "resting_bp": 138,
                            "sleep_efficiency": 0.76,
                            "stress_score": 63,
                        },
                        "model_version": "demo-v1",
                    }
                )
            await session.execute(insert(RiskScore), score_rows)

        existing_scenario = await session.scalar(
            select(Scenario).where(Scenario.user_id == admin_user.id).limit(1)
        )
        if existing_scenario is None:
            scenario_rows = [
                {
                    "id": uuid.uuid4(),
                    "user_id": admin_user.id,
                    "name": "Add Daily Walk",
                    "input_changes": {"exercise_minutes": 30, "sleep_hours": 7.5},
                    "baseline_risk": {"overall_risk": 0.52, "cardiovascular_risk": 0.57},
                    "projected_risk": {"overall_risk": 0.44, "cardiovascular_risk": 0.47},
                    "improvement_percent": 15.4,
                    "time_horizon_days": 30,
                    "explanation": "Moderate daily movement improves cardiovascular and stress markers.",
                },
                {
                    "id": uuid.uuid4(),
                    "user_id": admin_user.id,
                    "name": "Improve Sleep",
                    "input_changes": {"sleep_hours": 8, "bedtime": "22:30"},
                    "baseline_risk": {"overall_risk": 0.52, "sleep_risk": 0.48},
                    "projected_risk": {"overall_risk": 0.41, "sleep_risk": 0.34},
                    "improvement_percent": 21.2,
                    "time_horizon_days": 21,
                    "explanation": "Consistent sleep duration reduces both stress and sleep-specific risk.",
                },
                {
                    "id": uuid.uuid4(),
                    "user_id": admin_user.id,
                    "name": "Reduce Stress Load",
                    "input_changes": {"mindfulness_minutes": 15, "work_breaks": 3},
                    "baseline_risk": {"overall_risk": 0.52, "stress_risk": 0.53},
                    "projected_risk": {"overall_risk": 0.43, "stress_risk": 0.37},
                    "improvement_percent": 17.3,
                    "time_horizon_days": 14,
                    "explanation": "Short daily stress interventions produce a measurable drop in stress burden.",
                },
            ]
            await session.execute(insert(Scenario), scenario_rows)

        await session.commit()

    print("Seed complete")
    print(f"Admin email: {admin_email}")
    print(f"Admin password: {admin_password}")


if __name__ == "__main__":
    asyncio.run(main())
