"""Model explainability endpoints."""

from fastapi import APIRouter

router = APIRouter()


@router.post("/")
def explain_prediction() -> dict[str, str]:
    return {"message": "Explainability endpoint placeholder"}
