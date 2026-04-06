"""User management endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.middleware.auth import create_access_token, get_current_user
from app.models import HealthRecord, User
from app.schemas.user import (
    HealthRecordResponse,
    Token,
    UserCreate,
    UserLogin,
    UserResponse,
    UserUpdate,
)


router = APIRouter(prefix="/api/users", tags=["users"])
password_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def _create_refresh_token(subject: str, expires_delta: timedelta, token_type: str) -> str:
    payload = {
        "sub": subject,
        "type": token_type,
        "exp": datetime.now(timezone.utc) + expires_delta,
        "iat": datetime.now(timezone.utc),
    }
    return jwt.encode(payload, settings.secret_key, algorithm=settings.algorithm)


def _build_token_response(user_id: str, include_refresh: bool = False) -> Token:
    access_expires = settings.access_token_expire_minutes * 60
    refresh_token = None
    if include_refresh:
        refresh_token = _create_refresh_token(user_id, timedelta(days=7), "refresh")
    return Token(
        access_token=create_access_token({"sub": user_id}, timedelta(minutes=settings.access_token_expire_minutes)),
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=access_expires,
    )


@router.post("/register", response_model=Token, status_code=status.HTTP_201_CREATED)
async def register_user(
    payload: UserCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> Token:
    existing_user = await db.scalar(select(User).where(User.email == payload.email))
    if existing_user is not None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Email is already registered")

    user = User(
        email=payload.email,
        hashed_password=password_context.hash(payload.password),
        full_name=payload.full_name,
        date_of_birth=payload.date_of_birth,
        gender=payload.gender,
        height_cm=payload.height_cm,
        weight_kg=payload.weight_kg,
        role="user",
        is_active=True,
    )
    db.add(user)

    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unable to create user") from exc

    await db.refresh(user)
    return _build_token_response(str(user.id), include_refresh=False)


@router.post("/login", response_model=Token)
async def login_user(
    payload: UserLogin,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> Token:
    user = await db.scalar(select(User).where(User.email == payload.email))
    if user is None or not password_context.verify(payload.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User account is inactive")

    return _build_token_response(str(user.id), include_refresh=True)


@router.get("/me", response_model=UserResponse)
async def get_me(current_user: Annotated[User, Depends(get_current_user)]) -> UserResponse:
    return UserResponse.model_validate(current_user)


@router.put("/me", response_model=UserResponse)
async def update_me(
    payload: UserUpdate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> UserResponse:
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No profile updates provided")

    for field, value in updates.items():
        setattr(current_user, field, value)

    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unable to update profile") from exc

    await db.refresh(current_user)
    return UserResponse.model_validate(current_user)


@router.get("/me/health-record", response_model=HealthRecordResponse)
async def get_my_health_record(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> HealthRecordResponse:
    health_record = await db.scalar(
        select(HealthRecord).where(HealthRecord.user_id == current_user.id).limit(1)
    )
    if health_record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Health record not found")
    return HealthRecordResponse.model_validate(health_record)
