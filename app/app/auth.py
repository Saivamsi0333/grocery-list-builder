"""Sign-in, sign-out and server-side sessions.

The browser gets a random token in an HttpOnly cookie. The database stores only
an HMAC of that token (keyed with the session secret from Secrets Manager), so a
copy of the sessions table cannot be replayed as cookies. Every request looks
the session up in the database: logging out deletes the row, and deleting a
user removes all of their sessions through ON DELETE CASCADE, which ends access
from browsers that are still signed in.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .config import Settings, get_settings
from .db import get_db
from .models import User, UserSession, utcnow
from .security import DUMMY_HASH, verify_password

log = logging.getLogger("grocery.auth")

SESSION_COOKIE = "grocery_session"

router = APIRouter()


# ---------- session helpers ----------


def _token_hash(token: str, settings: Settings) -> str:
    return hmac.new(settings.session_secret.encode(), token.encode(), hashlib.sha256).hexdigest()


def _as_utc(value: datetime) -> datetime:
    # SQLite (tests) returns naive datetimes; PostgreSQL returns aware ones.
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def authenticate(db: Session, username: str, password: str) -> User | None:
    user = db.scalars(select(User).where(User.username == username)).first()
    if user is None:
        verify_password(DUMMY_HASH, password)  # same cost as a real check
        return None
    return user if verify_password(user.password_hash, password) else None


def start_session(db: Session, user: User, settings: Settings) -> str:
    """Create a session row and return the raw token for the cookie."""
    token = secrets.token_urlsafe(32)
    now = utcnow()
    # Housekeeping: drop this user's expired sessions.
    db.execute(
        delete(UserSession).where(UserSession.user_id == user.id, UserSession.expires_at < now)
    )
    db.add(
        UserSession(
            user_id=user.id,
            token_hash=_token_hash(token, settings),
            expires_at=now + timedelta(hours=settings.session_ttl_hours),
        )
    )
    db.commit()
    return token


def end_session(db: Session, token: str, settings: Settings) -> None:
    db.execute(delete(UserSession).where(UserSession.token_hash == _token_hash(token, settings)))
    db.commit()


def user_from_request(request: Request, db: Session, settings: Settings) -> User | None:
    """The signed-in user for this request, or None."""
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        return None
    row = db.execute(
        select(UserSession, User)
        .join(User, User.id == UserSession.user_id)
        .where(UserSession.token_hash == _token_hash(token, settings))
    ).first()
    if row is None:
        return None  # logged out, deleted user, or unknown token
    session_row, user = row
    if _as_utc(session_row.expires_at) <= utcnow():
        db.delete(session_row)
        db.commit()
        return None
    # End the read transaction so the pooled connection is not held while a
    # slow model call runs (expire_on_commit=False keeps `user` usable).
    db.commit()
    return user


def set_session_cookie(response: Response, token: str, settings: Settings) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=settings.session_ttl_hours * 3600,
        httponly=True,  # not readable from JavaScript
        samesite="lax",  # not sent on cross-site POSTs (CSRF protection)
        secure=settings.cookie_secure,
        path="/",
    )


# ---------- dependencies used by the API routes ----------


def require_user(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User:
    user = user_from_request(request, db, settings)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in")
    return user


def require_admin(user: User = Depends(require_user)) -> User:
    """The role check happens here, on the server, for every admin route."""
    if not user.is_admin:
        log.warning("forbidden: user_id=%s role=%s tried an admin action", user.id, user.role)
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin role required")
    return user


# ---------- routes ----------


class LoginIn(BaseModel):
    username: str
    password: str


class MeOut(BaseModel):
    id: int
    username: str
    role: str


@router.post("/login")
def login_form(
    username: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    """HTML form sign-in: redirect to the app, or back to the form on failure."""
    user = authenticate(db, username.strip(), password)
    if user is None:
        log.info("login failed username=%r", username)
        return RedirectResponse("/login?error=1", status_code=status.HTTP_303_SEE_OTHER)
    response = RedirectResponse("/", status_code=status.HTTP_303_SEE_OTHER)
    set_session_cookie(response, start_session(db, user, settings), settings)
    log.info("login ok user_id=%s role=%s", user.id, user.role)
    return response


@router.post("/api/login", response_model=MeOut)
def login_json(
    body: LoginIn,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MeOut:
    """JSON sign-in for scripts and curl checks."""
    user = authenticate(db, body.username.strip(), body.password)
    if user is None:
        log.info("login failed username=%r", body.username)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid username or password")
    set_session_cookie(response, start_session(db, user, settings), settings)
    log.info("login ok user_id=%s role=%s", user.id, user.role)
    return MeOut(id=user.id, username=user.username, role=user.role)


@router.post("/logout")
def logout(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Delete the server-side session and clear the cookie."""
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        end_session(db, token, settings)
    response = RedirectResponse("/login", status_code=status.HTTP_303_SEE_OTHER)
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


@router.get("/api/me", response_model=MeOut)
def me(user: User = Depends(require_user)) -> MeOut:
    return MeOut(id=user.id, username=user.username, role=user.role)
