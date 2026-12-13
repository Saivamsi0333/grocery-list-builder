"""Server-rendered HTML pages. The data still comes from the same checks as the API.

Pages that need a signed-in user redirect to /login when there is no valid
session. The admin page renders 403 for regular users, and a list page renders
404 unless the signed-in user owns the list.
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from .auth import user_from_request
from .config import Settings, get_settings
from .db import get_db
from .lists import get_owned_list
from .llm import AISLES, MAX_RECIPES_CHARS
from .models import GroceryList, User

templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

router = APIRouter(include_in_schema=False)


def _login_redirect() -> RedirectResponse:
    return RedirectResponse("/login", status_code=status.HTTP_303_SEE_OTHER)


def _render(request: Request, name: str, user: User | None, status_code: int = 200, **ctx: Any):
    return templates.TemplateResponse(request, name, {"user": user, **ctx}, status_code=status_code)


@router.get("/login")
def login_page(
    request: Request,
    error: str | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    if user_from_request(request, db, settings):
        return RedirectResponse("/", status_code=status.HTTP_303_SEE_OTHER)
    return _render(request, "login.html", None, error=bool(error))


@router.get("/")
def home_page(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    user = user_from_request(request, db, settings)
    if user is None:
        return _login_redirect()
    return _render(
        request,
        "index.html",
        user,
        active="new",
        aisles=AISLES,
        max_chars=MAX_RECIPES_CHARS,
        default_title=f"Week of {date.today():%b %d}",
    )


@router.get("/lists")
def lists_page(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    user = user_from_request(request, db, settings)
    if user is None:
        return _login_redirect()
    rows = db.scalars(
        select(GroceryList)
        .where(GroceryList.owner_id == user.id)
        .order_by(GroceryList.created_at.desc(), GroceryList.id.desc())
    ).all()
    return _render(request, "lists.html", user, active="lists", lists=rows)


@router.get("/lists/{list_id}")
def list_page(
    list_id: int,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    user = user_from_request(request, db, settings)
    if user is None:
        return _login_redirect()
    try:
        row = get_owned_list(db, list_id, user)
    except HTTPException:
        return _render(request, "error.html", user, 404, message="List not found.")
    by_aisle: OrderedDict[str, list[dict[str, Any]]] = OrderedDict((a, []) for a in AISLES)
    for item in row.items:
        by_aisle.setdefault(item.get("aisle") or "Other", []).append(item)
    # Number each aisle like an overhead sign (position in the store-walk order).
    groups = [
        (AISLES.index(aisle) + 1 if aisle in AISLES else "·", aisle, items)
        for aisle, items in by_aisle.items()
        if items
    ]
    return _render(request, "list.html", user, active="lists", grocery_list=row, groups=groups)


@router.get("/admin")
def admin_page(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    user = user_from_request(request, db, settings)
    if user is None:
        return _login_redirect()
    if not user.is_admin:
        return _render(request, "error.html", user, 403, message="Only admins can manage accounts.")
    users = db.scalars(select(User).order_by(User.id)).all()
    return _render(request, "admin.html", user, active="admin", users=users)
