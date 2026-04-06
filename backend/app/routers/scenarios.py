"""Scenario simulation endpoints."""

from fastapi import APIRouter

router = APIRouter()


@router.post("/")
def run_scenario() -> dict[str, str]:
    return {"message": "Scenario endpoint placeholder"}
