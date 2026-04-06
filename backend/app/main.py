"""FastAPI application entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.database import init_db
from app.middleware.logging import LoggingMiddleware
from app.ml.predict import get_predictor
from app.routers import auth, explainability, predictions, scenarios, users, vitals


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    get_predictor()
    logger.info("=====================================")
    logger.info("Digital Twin Health API is starting")
    logger.info("Environment: %s", settings.environment)
    logger.info("Frontend URL: %s", settings.frontend_url)
    logger.info("=====================================")
    yield


app = FastAPI(
    title="Digital Twin Health API",
    version="0.1.0",
    docs_url="/api/docs",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(LoggingMiddleware)

app.include_router(auth.router, prefix="/api/auth", tags=["auth"])
app.include_router(users.router)
app.include_router(vitals.router)
app.include_router(predictions.router)
app.include_router(scenarios.router, prefix="/api/scenarios", tags=["scenarios"])
app.include_router(explainability.router, prefix="/api/explainability", tags=["explainability"])


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    detail = exc.detail if exc.status_code != 404 else "Resource not found"
    return JSONResponse(status_code=exc.status_code, content={"detail": detail})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled application error", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/api/health")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}
