"""Turn pasted recipes into one aisle-grouped grocery list with the private vLLM server.

The work is split between the model and plain Python:

* The model (Qwen2.5-1.5B-Instruct on a CPU-only vLLM host) reads free-form
  recipe text, normalises each ingredient name and assigns a store aisle. It
  answers with one short line per ingredient: ``aisle | item | quantity | unit
  | recipe``. That format needs about half the output tokens of JSON, and output
  tokens are what make a CPU deployment slow.
* Python merges duplicate ingredients and adds up their quantities, converting
  between units of the same kind. A small model is unreliable at arithmetic,
  and code is not.

The request goes to vLLM's OpenAI-compatible ``/v1/chat/completions`` endpoint
with the API key from Secrets Manager. Each call logs the model name, token
counts and the elapsed time from sending the request to receiving the full
response (``latency_ms``).
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import httpx

from .config import Settings

log = logging.getLogger("grocery.llm")

AISLES: tuple[str, ...] = (
    "Produce",
    "Meat & seafood",
    "Dairy & eggs",
    "Bakery",
    "Pasta, rice & grains",
    "Canned goods",
    "Baking & spices",
    "Condiments & sauces",
    "International",
    "Frozen",
    "Snacks",
    "Beverages",
    "Other",
)

# Keeps prompt + answer inside the model's 4096-token context (MaxModelLen).
MAX_RECIPES_CHARS = 6000

# Tests replace this with httpx.MockTransport; None means real network calls.
_transport: httpx.AsyncBaseTransport | None = None


class LlmError(RuntimeError):
    """The model server failed or returned something unusable."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------- prompt ----------

SYSTEM_PROMPT = f"""You turn recipes into grocery list lines.
For every ingredient of every recipe, write exactly one line in this format:
aisle | item | quantity | unit | recipe

Rules:
- aisle: exactly one of: {"; ".join(AISLES)}
- item: the grocery item to buy, lowercase and singular, without preparation \
words such as chopped, minced or sliced
- quantity: a number such as 2, 0.5 or 1/2. Leave it empty if the recipe gives \
no amount, for example "salt to taste"
- unit: for example cup, tbsp, tsp, oz, lb, g, clove or can. Leave it empty for \
whole items, for example 2 onions
- recipe: a short name for the recipe the ingredient comes from
- One line per ingredient. Do not add up or merge ingredients. Skip water.
- Write only the lines: no headings, numbering or notes."""

EXAMPLE_INPUT = """Pancakes
2 cups flour
2 eggs
1 1/2 cups milk
salt to taste

Garlic toast
4 slices bread
2 cloves garlic, minced
2 tbsp butter"""

EXAMPLE_OUTPUT = """Baking & spices | flour | 2 | cup | pancakes
Dairy & eggs | egg | 2 | | pancakes
Dairy & eggs | milk | 1 1/2 | cup | pancakes
Baking & spices | salt | | | pancakes
Bakery | bread | 4 | slice | garlic toast
Produce | garlic | 2 | clove | garlic toast
Dairy & eggs | butter | 2 | tbsp | garlic toast"""


def build_messages(recipes_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": EXAMPLE_INPUT},
        {"role": "assistant", "content": EXAMPLE_OUTPUT},
        {"role": "user", "content": recipes_text.strip()},
    ]


# ---------- parsing the model output ----------


@dataclass
class Ingredient:
    aisle: str
    name: str
    qty: float | None
    unit: str
    recipe: str


_UNICODE_FRACTIONS = {
    "½": " 1/2",
    "⅓": " 1/3",
    "⅔": " 2/3",
    "¼": " 1/4",
    "¾": " 3/4",
    "⅛": " 1/8",
}

_NUMBER = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d*\.\d+|\d+)"
_QTY_RE = re.compile(rf"^\s*({_NUMBER})(?:\s*(?:-|–|to)\s*({_NUMBER}))?\s*(.*)$")


def _to_float(token: str) -> float:
    token = token.strip()
    if " " in token:  # mixed number such as "1 1/2"
        whole, frac = token.split(None, 1)
        return float(whole) + _to_float(frac)
    if "/" in token:
        num, den = token.split("/", 1)
        return float(num) / float(den) if float(den) else 0.0
    return float(token)


def parse_quantity(text: str) -> tuple[float | None, str]:
    """Split "1 1/2 cups" into (1.5, "cups"). A range such as "2-3" uses the upper bound."""
    for char, replacement in _UNICODE_FRACTIONS.items():
        text = text.replace(char, replacement)
    match = _QTY_RE.match(text)
    if not match:
        return None, text.strip()
    low, high, rest = match.groups()
    try:
        value = _to_float(high or low)
    except (ValueError, ZeroDivisionError):
        return None, text.strip()
    return (value if value > 0 else None), rest.strip()


_UNIT_ALIASES = {
    "teaspoon": "tsp",
    "teaspoons": "tsp",
    "tsp": "tsp",
    "tsps": "tsp",
    "tablespoon": "tbsp",
    "tablespoons": "tbsp",
    "tbsp": "tbsp",
    "tbsps": "tbsp",
    "tbs": "tbsp",
    "tbl": "tbsp",
    "cup": "cup",
    "cups": "cup",
    "c": "cup",
    "fl oz": "fl oz",
    "fluid ounce": "fl oz",
    "fluid ounces": "fl oz",
    "ml": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "millilitre": "ml",
    "millilitres": "ml",
    "l": "l",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    "g": "g",
    "gr": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "oz": "oz",
    "ounce": "oz",
    "ounces": "oz",
    "lb": "lb",
    "lbs": "lb",
    "pound": "lb",
    "pounds": "lb",
    "clove": "clove",
    "cloves": "clove",
    "can": "can",
    "cans": "can",
    "pinch": "pinch",
    "pinches": "pinch",
    "dash": "dash",
    "dashes": "dash",
    "slice": "slice",
    "slices": "slice",
    "bunch": "bunch",
    "bunches": "bunch",
    "head": "head",
    "heads": "head",
    "package": "package",
    "packages": "package",
    "pkg": "package",
    "jar": "jar",
    "jars": "jar",
    "bottle": "bottle",
    "bottles": "bottle",
    "stalk": "stalk",
    "stalks": "stalk",
    "sprig": "sprig",
    "sprigs": "sprig",
    "stick": "stick",
    "sticks": "stick",
    "piece": "piece",
    "pieces": "piece",
    # Sizes and "whole" describe a count, not a unit.
    "whole": "",
    "large": "",
    "medium": "",
    "small": "",
    "each": "",
    "": "",
}

_PLURAL_UNITS = {
    "cup": "cups",
    "clove": "cloves",
    "can": "cans",
    "pinch": "pinches",
    "dash": "dashes",
    "slice": "slices",
    "bunch": "bunches",
    "head": "heads",
    "package": "packages",
    "jar": "jars",
    "bottle": "bottles",
    "stalk": "stalks",
    "sprig": "sprigs",
    "stick": "sticks",
    "piece": "pieces",
}

# Conversion factors to a common base: teaspoons for volume, grams for weight.
_VOLUME_TSP = {"tsp": 1.0, "tbsp": 3.0, "fl oz": 6.0, "cup": 48.0, "ml": 0.202884, "l": 202.884}
_WEIGHT_G = {"g": 1.0, "oz": 28.3495, "lb": 453.592, "kg": 1000.0}


def normalize_unit(unit: str) -> str:
    cleaned = re.sub(r"\s+", " ", unit.strip().lower().rstrip("."))
    return _UNIT_ALIASES.get(cleaned, cleaned)


def _aisle_keywords() -> dict[str, str]:
    keywords: dict[str, str] = {}
    for aisle in AISLES:
        for word in re.findall(r"[a-z]+", aisle.lower()):
            if word not in {"goods", "other"}:
                keywords[word] = aisle
    extra = {
        "vegetable": "Produce",
        "vegetables": "Produce",
        "fruit": "Produce",
        "fruits": "Produce",
        "herbs": "Produce",
        "meat": "Meat & seafood",
        "poultry": "Meat & seafood",
        "fish": "Meat & seafood",
        "dairy": "Dairy & eggs",
        "cheese": "Dairy & eggs",
        "bread": "Bakery",
        "grain": "Pasta, rice & grains",
        "canned": "Canned goods",
        "spice": "Baking & spices",
        "sauce": "Condiments & sauces",
        "condiment": "Condiments & sauces",
        "oil": "Condiments & sauces",
        "drinks": "Beverages",
    }
    keywords.update(extra)
    return keywords


_AISLE_KEYWORDS = _aisle_keywords()


def normalize_aisle(aisle: str) -> str:
    cleaned = aisle.strip().lower()
    for known in AISLES:
        if cleaned == known.lower():
            return known
    for word in re.findall(r"[a-z]+", cleaned):
        if word in _AISLE_KEYWORDS:
            return _AISLE_KEYWORDS[word]
    return "Other"


def parse_model_output(text: str) -> list[Ingredient]:
    """Read ``aisle | item | quantity | unit | recipe`` lines; skip anything else."""
    ingredients: list[Ingredient] = []
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line)  # bullets or numbering
        if line.count("|") < 2:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) > 5 and parts[0] == "":  # markdown table row: | a | b | ... |
            parts = parts[1:]
        if len(parts) > 5 and parts[-1] == "":
            parts = parts[:-1]
        parts += [""] * (5 - len(parts))
        aisle, name, qty_text, unit, recipe = parts[:5]
        name = re.sub(r"\s+", " ", name).strip(" .,:;")
        if (
            not name
            or name.lower() in {"item", "items", "ingredient"}
            or not re.search(r"[a-zA-Z]", name)
        ):
            continue  # header or separator row
        qty, rest = parse_quantity(qty_text)
        if not unit.strip() and rest:
            unit = rest  # the model wrote "2 cups" in the quantity column
        ingredients.append(
            Ingredient(
                aisle=normalize_aisle(aisle),
                name=name,
                qty=qty,
                unit=normalize_unit(unit),
                recipe=recipe.strip(" .")[:80],
            )
        )
    return ingredients


# ---------- merging ----------


def name_key(name: str) -> str:
    """Key that treats "Eggs", "egg" and "tomatoes"/"tomato" as the same item."""
    words = re.sub(r"[^a-z0-9 ]+", " ", name.lower()).split()
    if not words:
        return ""
    last = words[-1]
    if len(last) > 4 and last.endswith("ies"):
        last = last[:-3] + "y"
    elif last.endswith(("oes", "ches", "shes", "xes", "sses")):
        last = last[:-2]
    elif len(last) > 3 and last.endswith("s") and not last.endswith(("ss", "us", "is")):
        last = last[:-1]
    words[-1] = last
    return " ".join(words)


_NICE_FRACTIONS = (
    (1 / 8, "1/8"),
    (1 / 4, "1/4"),
    (1 / 3, "1/3"),
    (1 / 2, "1/2"),
    (2 / 3, "2/3"),
    (3 / 4, "3/4"),
)


def format_number(value: float) -> str:
    whole = int(value)
    frac = value - whole
    if frac < 0.02:
        return str(whole)
    if frac > 0.98:
        return str(whole + 1)
    for target, label in _NICE_FRACTIONS:
        if abs(frac - target) < 0.02:
            return f"{whole} {label}" if whole else label
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _format_amount(value: float, unit: str) -> str:
    number = format_number(value)
    if not unit:
        return number
    if value > 1 and unit in _PLURAL_UNITS:
        unit = _PLURAL_UNITS[unit]
    return f"{number} {unit}"


def combine_quantities(parts: list[tuple[float | None, str]]) -> str:
    """Add up quantities, converting within volume and weight units.

    Mixed units of one kind are shown in the largest unit used (1 cup + 4 tbsp
    gives 1 1/4 cups). Different kinds stay separate ("2 cloves + 1 tsp").
    """
    volume = [(q, u) for q, u in parts if q is not None and u in _VOLUME_TSP]
    weight = [(q, u) for q, u in parts if q is not None and u in _WEIGHT_G]
    others: dict[str, float] = {}
    for q, u in parts:
        if q is not None and u not in _VOLUME_TSP and u not in _WEIGHT_G:
            others[u] = others.get(u, 0.0) + q

    pieces: list[str] = []
    for family, table in ((volume, _VOLUME_TSP), (weight, _WEIGHT_G)):
        if not family:
            continue
        units = {u for _, u in family}
        target = max(units, key=lambda u: table[u])
        total = sum(q * table[u] for q, u in family) / table[target]
        pieces.append(_format_amount(total, target))
    pieces += [_format_amount(total, unit) for unit, total in others.items()]
    return " + ".join(pieces) if pieces else "as needed"


def merge_ingredients(ingredients: list[Ingredient]) -> list[dict[str, Any]]:
    """One row per grocery item, sorted by aisle, with the recipes that use it."""
    groups: dict[str, dict[str, Any]] = {}
    for ing in ingredients:
        key = name_key(ing.name)
        if not key:
            continue
        group = groups.setdefault(
            key,
            {
                "name": ing.name[:1].upper() + ing.name[1:],
                "aisles": Counter(),
                "parts": [],
                "sources": [],
            },
        )
        group["aisles"][ing.aisle] += 1
        group["parts"].append((ing.qty, ing.unit))
        if ing.recipe and ing.recipe.lower() not in (s.lower() for s in group["sources"]):
            group["sources"].append(ing.recipe)

    items = []
    for group in groups.values():
        aisles = [a for a, _ in group["aisles"].most_common() if a != "Other"]
        items.append(
            {
                "aisle": aisles[0] if aisles else "Other",
                "name": group["name"][:100],
                "quantity": combine_quantities(group["parts"])[:60],
                "sources": group["sources"][:20],
            }
        )
    items.sort(key=lambda i: (AISLES.index(i["aisle"]), i["name"].lower()))
    return items


# ---------- calling vLLM ----------


@dataclass
class GenerateResult:
    items: list[dict[str, Any]]
    model: str
    latency_ms: int
    prompt_tokens: int | None
    completion_tokens: int | None
    truncated: bool


async def generate_list(recipes_text: str, settings: Settings) -> GenerateResult:
    url = f"{settings.vllm_base_url}/chat/completions"
    payload = {
        "model": settings.vllm_model,
        "messages": build_messages(recipes_text),
        "temperature": 0,
        "max_tokens": settings.vllm_max_tokens,
    }
    headers = {"Authorization": f"Bearer {settings.vllm_api_key}"}

    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(
            timeout=settings.vllm_timeout_s, transport=_transport
        ) as client:
            response = await client.post(url, json=payload, headers=headers)
    except httpx.TimeoutException:
        log.error("vllm timeout after %.0f s url=%s", settings.vllm_timeout_s, url)
        raise LlmError("The model server did not answer in time.", 504) from None
    except httpx.HTTPError as exc:
        log.error("vllm unreachable url=%s error=%r", url, exc)
        raise LlmError("Could not reach the model server.", 502) from None
    latency_ms = round((time.perf_counter() - started) * 1000)

    if response.status_code != 200:
        log.error(
            "vllm HTTP %s latency_ms=%s body=%s",
            response.status_code,
            latency_ms,
            response.text[:500],
        )
        hint = " The recipes may be too long." if response.status_code == 400 else ""
        raise LlmError(f"The model server returned HTTP {response.status_code}.{hint}", 502)

    try:
        data = response.json()
        choice = data["choices"][0]
        content = choice["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError):
        log.error("vllm returned an unexpected body: %s", response.text[:500])
        raise LlmError("The model server returned an unexpected response.", 502) from None

    usage = data.get("usage") or {}
    model = data.get("model") or settings.vllm_model
    finish_reason = choice.get("finish_reason")
    ingredients = parse_model_output(content)
    items = merge_ingredients(ingredients)
    log.info(
        "vllm request model=%s prompt_tokens=%s completion_tokens=%s latency_ms=%s "
        "finish_reason=%s lines=%s items=%s",
        model,
        usage.get("prompt_tokens"),
        usage.get("completion_tokens"),
        latency_ms,
        finish_reason,
        len(ingredients),
        len(items),
    )
    if not items:
        raise LlmError("The model did not return any ingredients. Try again.", 502)
    return GenerateResult(
        items=items,
        model=model,
        latency_ms=latency_ms,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        truncated=finish_reason == "length",
    )
