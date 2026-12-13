"""Grocery list API: generate a list with the model, then save and read lists.

Every route requires a signed-in user. Saved lists belong to the user who saved
them: reads and deletes filter on ``owner_id`` in the SQL query, so another
user's list id returns 404, the same as a list that does not exist.
"""

from __future__ import annotations

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from . import llm
from .auth import require_user
from .config import Settings, get_settings
from .db import get_db
from .models import GroceryList, User

log = logging.getLogger("grocery.lists")

router = APIRouter(prefix="/api/lists", tags=["lists"])


class ListItem(BaseModel):
    aisle: str = Field(max_length=40)
    name: str = Field(min_length=1, max_length=100)
    quantity: str = Field(default="", max_length=60)
    sources: list[str] = Field(default_factory=list, max_length=20)


class GenerateIn(BaseModel):
    recipes_text: str = Field(max_length=llm.MAX_RECIPES_CHARS)


class GenerateOut(BaseModel):
    items: list[ListItem]
    model: str
    latency_ms: int
    prompt_tokens: int | None
    completion_tokens: int | None
    truncated: bool


class SaveIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    recipes_text: str = Field(default="", max_length=llm.MAX_RECIPES_CHARS)
    items: list[ListItem] = Field(min_length=1, max_length=300)
    model_name: str | None = Field(default=None, max_length=200)
    latency_ms: int | None = Field(default=None, ge=0)


class ListSummary(BaseModel):
    id: int
    title: str
    item_count: int
    created_at: datetime


class ListOut(BaseModel):
    id: int
    title: str
    recipes_text: str
    items: list[ListItem]
    model_name: str | None
    latency_ms: int | None
    created_at: datetime


def _out(row: GroceryList) -> ListOut:
    return ListOut(
        id=row.id,
        title=row.title,
        recipes_text=row.recipes_text,
        items=[ListItem(**item) for item in row.items],
        model_name=row.model_name,
        latency_ms=row.latency_ms,
        created_at=row.created_at,
    )


def get_owned_list(db: Session, list_id: int, user: User) -> GroceryList:
    """Return the list only if ``user`` owns it; otherwise 404."""
    row = db.scalars(
        select(GroceryList).where(GroceryList.id == list_id, GroceryList.owner_id == user.id)
    ).first()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "List not found")
    return row


@router.post("/generate", response_model=GenerateOut)
async def generate(
    body: GenerateIn,
    user: User = Depends(require_user),
    settings: Settings = Depends(get_settings),
) -> GenerateOut:
    """Send the signed-in user's recipes to vLLM and return the merged list (not saved)."""
    if not body.recipes_text.strip():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Paste at least one recipe.")
    try:
        result = await llm.generate_list(body.recipes_text, settings)
    except llm.LlmError as exc:
        raise HTTPException(exc.status_code, str(exc)) from None
    log.info(
        "generated user_id=%s items=%s latency_ms=%s", user.id, len(result.items), result.latency_ms
    )
    return GenerateOut(**vars(result))


@router.post("", response_model=ListOut, status_code=status.HTTP_201_CREATED)
def save_list(
    body: SaveIn,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
) -> ListOut:
    items = [
        item.model_copy(
            update={
                "aisle": llm.normalize_aisle(item.aisle),
                "name": item.name.strip(),
                "quantity": item.quantity.strip(),
            }
        ).model_dump()
        for item in body.items
        if item.name.strip()
    ]
    if not items:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The list has no items.")
    row = GroceryList(
        owner_id=user.id,  # always the caller, never a value from the request body
        title=body.title.strip() or "Grocery list",
        recipes_text=body.recipes_text,
        items=items,
        model_name=body.model_name,
        latency_ms=body.latency_ms,
    )
    db.add(row)
    db.commit()
    log.info("saved list_id=%s owner_id=%s items=%s", row.id, user.id, len(items))
    return _out(row)


@router.get("", response_model=list[ListSummary])
def my_lists(
    user: User = Depends(require_user), db: Session = Depends(get_db)
) -> list[ListSummary]:
    rows = db.scalars(
        select(GroceryList)
        .where(GroceryList.owner_id == user.id)
        .order_by(GroceryList.created_at.desc(), GroceryList.id.desc())
    )
    return [
        ListSummary(id=r.id, title=r.title, item_count=len(r.items), created_at=r.created_at)
        for r in rows
    ]


@router.get("/{list_id}", response_model=ListOut)
def read_list(
    list_id: int, user: User = Depends(require_user), db: Session = Depends(get_db)
) -> ListOut:
    return _out(get_owned_list(db, list_id, user))


@router.delete("/{list_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_list(
    list_id: int, user: User = Depends(require_user), db: Session = Depends(get_db)
) -> Response:
    get_owned_list(db, list_id, user)
    db.execute(
        delete(GroceryList).where(GroceryList.id == list_id, GroceryList.owner_id == user.id)
    )
    db.commit()
    log.info("deleted list_id=%s owner_id=%s", list_id, user.id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
