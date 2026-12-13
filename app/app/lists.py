"""Grocery list API: generate a list with the model."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from . import llm
from .auth import require_user
from .config import Settings, get_settings
from .models import User

log = logging.getLogger("grocery.lists")

router = APIRouter(prefix="/api/lists", tags=["lists"])


class GenerateIn(BaseModel):
    recipes_text: str = Field(max_length=llm.MAX_RECIPES_CHARS)


class GenerateOut(BaseModel):
    items: list[dict[str, Any]]
    model: str
    latency_ms: int
    prompt_tokens: int | None
    completion_tokens: int | None
    truncated: bool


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
