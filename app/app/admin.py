"""Account management. Every route here requires the admin role.

Admins create and delete regular users only. Admin accounts come from the
one-time ``python -m app.create_admin`` command and cannot be created or
deleted through the API.
"""

from __future__ import annotations

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .auth import require_admin
from .db import get_db
from .models import ROLE_USER, User
from .security import hash_password, validate_password, validate_username

log = logging.getLogger("grocery.admin")

router = APIRouter(prefix="/api/admin", tags=["admin"])


class NewUserIn(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    id: int
    username: str
    role: str
    created_at: datetime


def _out(user: User) -> UserOut:
    return UserOut(id=user.id, username=user.username, role=user.role, created_at=user.created_at)


@router.get("/users", response_model=list[UserOut])
def list_users(
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[UserOut]:
    return [_out(u) for u in db.scalars(select(User).order_by(User.id))]


@router.post("/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_user(
    body: NewUserIn,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> UserOut:
    username = body.username.strip()
    error = validate_username(username) or validate_password(body.password)
    if error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, error)
    user = User(username=username, password_hash=hash_password(body.password), role=ROLE_USER)
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "That username is taken") from None
    log.info("admin user_id=%s created user_id=%s username=%r", admin.id, user.id, username)
    return _out(user)


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(
    user_id: int,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Response:
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such user")
    if user.role != ROLE_USER:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Admin accounts cannot be deleted")
    # ON DELETE CASCADE removes the user's sessions and saved lists, so any
    # browser still signed in as this user gets 401 on its next request.
    db.execute(delete(User).where(User.id == user_id))
    db.commit()
    log.info("admin user_id=%s deleted user_id=%s username=%r", admin.id, user_id, user.username)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
