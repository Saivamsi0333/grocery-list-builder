"""Turn pasted recipes into one aisle-grouped grocery list with the private vLLM server.

The work is split between the model and plain Python:

* Python splits the pasted text into recipes (a title line followed by
  ingredient lines, or one "Title: a, b, c" line per recipe) and sends one
  short request per recipe, a few at a time. A 1.5B model drops ingredients
  when it is given a whole week at once; one recipe per request keeps it
  accurate, and vLLM batches the parallel requests.
* The model (Qwen2.5-1.5B-Instruct on a CPU-only vLLM host) reads free-form
  ingredient text, normalises each ingredient name and suggests a store aisle.
  It answers with one short line per ingredient: ``aisle | item | quantity |
  unit``. That format needs about half the output tokens of JSON, and output
  tokens are what make a CPU deployment slow.
* Python puts common items in their aisle from a keyword table (the model's
  aisle is used only for items the table does not know), then merges duplicate
  ingredients and adds up their quantities, converting between units of the
  same kind. A small model is unreliable at arithmetic, and code is not.

Requests go to vLLM's OpenAI-compatible ``/v1/chat/completions`` endpoint with
the API key from Secrets Manager. Each request logs the model name, token
counts, finish reason and its elapsed time; ``latency_ms`` for a whole list is
the time from the first request until the last response arrives.
"""

from __future__ import annotations

import asyncio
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

# Keeps prompt + answer inside the model's 4096-token context (MaxModelLen),
# even when the text has no recognisable recipe breaks and goes in one request.
MAX_RECIPES_CHARS = 6000

# Requests sent to vLLM at the same time for one list.
MAX_PARALLEL_REQUESTS = 4

# Tests replace this with httpx.MockTransport; None means real network calls.
_transport: httpx.AsyncBaseTransport | None = None


class LlmError(RuntimeError):
    """The model server failed or returned something unusable."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------- prompt ----------

SYSTEM_PROMPT = f"""You turn a recipe's ingredients into grocery list lines.
For every ingredient, write exactly one line in this format:
aisle | item | quantity | unit

Rules:
- aisle: exactly one of: {"; ".join(AISLES)}
- item: the grocery item to buy, lowercase and singular, without preparation \
words such as chopped, minced or sliced
- quantity: a number such as 2, 0.5 or 1/2. Leave it empty if the recipe gives \
no amount, for example "salt to taste"
- unit: for example cup, tbsp, tsp, oz, lb, g, clove or can. Leave it empty for \
whole items, for example 2 onions
- Every ingredient gets its own line, even when several share one line of the \
recipe. Skip water.
- Write only the lines: no headings, numbering or notes."""

EXAMPLE_INPUT = """Garlic toast: 4 slices bread, 2 cloves garlic, minced, 2 tbsp butter,
1/2 cup grated parmesan, salt to taste"""

EXAMPLE_OUTPUT = """Bakery | bread | 4 | slice
Produce | garlic | 2 | clove
Dairy & eggs | butter | 2 | tbsp
Dairy & eggs | parmesan | 1/2 | cup
Baking & spices | salt | |"""


def build_messages(recipe_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": EXAMPLE_INPUT},
        {"role": "assistant", "content": EXAMPLE_OUTPUT},
        {"role": "user", "content": recipe_text.strip()},
    ]


# ---------- splitting the pasted text into recipes ----------


@dataclass
class Recipe:
    title: str  # empty when the text has no recognisable title
    text: str  # what the model sees: the title line (if any) and the ingredients


_INLINE_SEPARATOR = re.compile(r"\s*(?::|--|—|–|\s-\s)\s*")


def _inline_recipe(line: str) -> Recipe | None:
    """Read "Monday - Chili: 1 lb beef, 1 onion" as a titled one-line recipe."""
    first_digit = re.search(r"\d", line)
    head = line[: first_digit.start()] if first_digit else line
    separators = list(_INLINE_SEPARATOR.finditer(head))
    if not separators:
        return None
    last = separators[-1]
    title = line[: last.start()].strip()
    body = line[last.end() :].strip()
    if not title or len(title) > 80 or "," not in body:
        return None
    return Recipe(title=title, text=line)


def _looks_like_title(line: str) -> bool:
    return (
        len(line) <= 80
        and "," not in line
        and not re.match(r"^[\d½⅓⅔¼¾⅛]", line)
        and not re.search(r"\b(?:to taste|as needed)\b", line, re.IGNORECASE)
    )


def split_recipes(text: str) -> list[Recipe]:
    """Split pasted text on blank lines, then on one-line "Title: ingredients" recipes.

    A block whose first line looks like a title (no amount, no commas) is one
    recipe with that title. Anything else stays together as one untitled recipe.
    """
    recipes: list[Recipe] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        inline = [_inline_recipe(line) for line in lines]
        if all(inline):
            recipes.extend(r for r in inline if r)
        elif len(lines) > 1 and _looks_like_title(lines[0]):
            recipes.append(Recipe(title=lines[0].rstrip(":").strip(), text="\n".join(lines)))
        else:
            recipes.append(Recipe(title="", text="\n".join(lines)))
    return recipes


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
    "fillet": "fillet",
    "fillets": "fillet",
    "loaf": "loaf",
    "loaves": "loaf",
    "bag": "bag",
    "bags": "bag",
    "box": "box",
    "boxes": "box",
    "handful": "handful",
    "handfuls": "handful",
    "dozen": "dozen",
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
    "fillet": "fillets",
    "loaf": "loaves",
    "bag": "bags",
    "box": "boxes",
    "handful": "handfuls",
}

# Conversion factors to a common base: teaspoons for volume, grams for weight.
_VOLUME_TSP = {"tsp": 1.0, "tbsp": 3.0, "fl oz": 6.0, "cup": 48.0, "ml": 0.202884, "l": 202.884}
_WEIGHT_G = {"g": 1.0, "oz": 28.3495, "lb": 453.592, "kg": 1000.0}


_KNOWN_UNITS = frozenset(_UNIT_ALIASES.values()) - {""}


def _unit_in_text(unit: str, text: str) -> bool:
    spellings = {alias for alias, known in _UNIT_ALIASES.items() if known == unit}
    pattern = "|".join(re.escape(s) for s in sorted(spellings | {unit}, key=len, reverse=True))
    return re.search(rf"(?<![a-z])(?:{pattern})\.?(?![a-z])", text.lower()) is not None


def check_unit(unit: str, source_text: str | None) -> str:
    """Keep a unit only if it is a real unit that the recipe itself uses.

    A small model sometimes invents one ("6 dozen" for "6 eggs") or puts a word
    such as "red" in the unit column; the item is then counted in whole pieces.
    """
    if unit not in _KNOWN_UNITS:
        return ""
    if source_text is not None and not _unit_in_text(unit, source_text):
        return ""
    return unit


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


def parse_model_output(
    text: str, recipe: str = "", source_text: str | None = None
) -> list[Ingredient]:
    """Read ``aisle | item | quantity | unit`` lines; skip anything else.

    ``recipe`` is the title of the recipe the request was for, and
    ``source_text`` the text the model was given, used to drop invented units.
    A fifth column, if the model adds one, is ignored.
    """
    ingredients: list[Ingredient] = []
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line)  # bullets or numbering
        if line.count("|") < 2:
            continue
        parts = [p.strip() for p in line.split("|")]
        if line.startswith("|") and parts[0] == "":  # markdown table row: | a | b | ... |
            parts = parts[1:]
        if line.endswith("|") and len(parts) > 4 and parts[-1] == "":
            parts = parts[:-1]
        parts += [""] * (4 - len(parts))
        aisle, name, qty_text, unit = parts[:4]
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
        unit = check_unit(normalize_unit(unit), source_text)
        ingredients.append(
            Ingredient(
                aisle=item_aisle(name, unit) or normalize_aisle(aisle),
                name=name,
                qty=qty,
                unit=unit,
                recipe=recipe[:80],
            )
        )
    return ingredients


# ---------- aisles for common items ----------

# Checked before the model's answer. A phrase that ends the item name wins, then
# the longest, so "garlic powder" is a spice and "chicken stock" is canned.
# Phrases are singular.
_ITEM_AISLE_PHRASES: dict[str, str] = {
    "Produce": (
        "garlic, onion, red onion, green onion, scallion, shallot, leek, potato, "
        "sweet potato, tomato, cherry tomato, lettuce, romaine, spinach, kale, arugula, "
        "cabbage, carrot, celery, cucumber, zucchini, squash, eggplant, bell pepper, "
        "jalapeno, avocado, lemon, lime, orange, apple, banana, berry, strawberry, "
        "blueberry, raspberry, grape, mango, pineapple, mushroom, broccoli, cauliflower, "
        "asparagus, green bean, ginger, cilantro, parsley, basil, mint, dill, beet, radish"
    ),
    "Meat & seafood": (
        "chicken, chicken breast, chicken thigh, beef, ground beef, steak, pork, bacon, "
        "sausage, ham, turkey, ground turkey, lamb, chorizo, salmon, salmon fillet, tuna, "
        "shrimp, prawn, fish, cod, tilapia"
    ),
    "Dairy & eggs": (
        "egg, milk, butter, buttermilk, cheese, cheddar, mozzarella, parmesan, feta, "
        "ricotta, cream cheese, cream, heavy cream, sour cream, yogurt, greek yogurt, "
        "half and half"
    ),
    "Bakery": (
        "bread, tortilla, bun, hamburger bun, bagel, pita, naan, baguette, crouton, "
        "croissant, english muffin"
    ),
    "Pasta, rice & grains": (
        "pasta, spaghetti, penne, macaroni, noodle, egg noodle, fettuccine, linguine, "
        "lasagna, rice, jasmine rice, basmati rice, brown rice, quinoa, couscous, oat, "
        "rolled oat, barley"
    ),
    "Canned goods": (
        "canned, crushed tomato, diced tomato, tomato sauce, tomato paste, kidney bean, "
        "black bean, pinto bean, cannellini bean, chickpea, garbanzo bean, broth, stock, "
        "coconut milk"
    ),
    "Baking & spices": (
        "flour, all-purpose flour, sugar, brown sugar, powdered sugar, salt, pepper, "
        "black pepper, baking powder, baking soda, yeast, vanilla, vanilla extract, "
        "cinnamon, cumin, paprika, chili powder, oregano, cornstarch, cocoa, "
        "chocolate chip, sesame seed, nutmeg, red pepper flake, garlic powder, "
        "onion powder, cayenne, curry powder, turmeric, bay leaf, breadcrumb, "
        "bread crumb, panko"
    ),
    "Condiments & sauces": (
        "soy sauce, oil, olive oil, vegetable oil, canola oil, sesame oil, vinegar, "
        "ketchup, mustard, mayonnaise, mayo, dressing, caesar dressing, hot sauce, salsa, "
        "honey, maple syrup, peanut butter, sriracha, worcestershire sauce, bbq sauce, "
        "pesto, jam"
    ),
    "International": "fish sauce, curry paste, hoisin sauce, miso, tahini, nori, kimchi",
    "Frozen": "frozen, ice cream",
    "Snacks": "chip, tortilla chip, cracker, pretzel, popcorn, almond, walnut, peanut, cashew",
    "Beverages": "juice, orange juice, coffee, tea, beer, wine, soda",
}


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("oes", "ches", "shes", "xes", "sses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _item_aisle_table() -> list[tuple[re.Pattern[str], str]]:
    table: list[tuple[str, str]] = []
    for aisle, phrases in _ITEM_AISLE_PHRASES.items():
        table += [(phrase.strip(), aisle) for phrase in phrases.split(",") if phrase.strip()]
    return [(re.compile(rf"(?<![a-z]){re.escape(p)}(?![a-z])"), a) for p, a in table]


_ITEM_AISLES = _item_aisle_table()


def item_aisle(name: str, unit: str = "") -> str | None:
    """The aisle for a well-known item, or None to keep the model's answer."""
    if unit == "can":
        return "Canned goods"
    words = " ".join(_singular(w) for w in re.findall(r"[a-z]+(?:-[a-z]+)*", name.lower()))
    best: tuple[bool, int] | None = None
    best_aisle = None
    for pattern, aisle in _ITEM_AISLES:
        match = pattern.search(words)
        if not match:
            continue
        # The last word names the item ("chicken stock" is stock), so a phrase that
        # ends the name wins, then the longest phrase.
        rank = (match.end() == len(words), match.end() - match.start())
        if best is None or rank > best:
            best, best_aisle = rank, aisle
    return best_aisle


# ---------- merging ----------


def name_key(name: str) -> str:
    """Key that treats "Eggs", "egg" and "tomatoes"/"tomato" as the same item."""
    words = re.sub(r"[^a-z0-9 ]+", " ", name.lower()).split()
    if not words:
        return ""
    words[-1] = _singular(words[-1])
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


@dataclass
class _Reply:
    content: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None


async def _complete(
    client: httpx.AsyncClient, settings: Settings, recipe: Recipe, number: int
) -> _Reply:
    """One chat completion for one recipe."""
    url = f"{settings.vllm_base_url}/chat/completions"
    payload = {
        "model": settings.vllm_model,
        "messages": build_messages(recipe.text),
        "temperature": 0,
        "max_tokens": settings.vllm_max_tokens,
    }
    headers = {"Authorization": f"Bearer {settings.vllm_api_key}"}

    started = time.perf_counter()
    try:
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
    reply = _Reply(
        content=content,
        model=data.get("model") or settings.vllm_model,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        finish_reason=choice.get("finish_reason"),
    )
    log.info(
        "vllm request recipe=%s model=%s prompt_tokens=%s completion_tokens=%s "
        "latency_ms=%s finish_reason=%s",
        number,
        reply.model,
        reply.prompt_tokens,
        reply.completion_tokens,
        latency_ms,
        reply.finish_reason,
    )
    return reply


def _total(values: list[int | None]) -> int | None:
    return None if any(v is None for v in values) else sum(v for v in values if v is not None)


async def generate_list(recipes_text: str, settings: Settings) -> GenerateResult:
    recipes = split_recipes(recipes_text)
    if not recipes:
        raise LlmError("There are no recipes to read.", 422)
    limit = asyncio.Semaphore(MAX_PARALLEL_REQUESTS)

    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=settings.vllm_timeout_s, transport=_transport) as client:

        async def one(number: int, recipe: Recipe) -> _Reply:
            async with limit:
                return await _complete(client, settings, recipe, number)

        outcomes = await asyncio.gather(
            *(one(n, r) for n, r in enumerate(recipes, start=1)), return_exceptions=True
        )
    latency_ms = round((time.perf_counter() - started) * 1000)

    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome
    replies = [o for o in outcomes if isinstance(o, _Reply)]

    ingredients: list[Ingredient] = []
    for recipe, reply in zip(recipes, replies, strict=True):
        ingredients += parse_model_output(reply.content, recipe.title, recipe.text)
    items = merge_ingredients(ingredients)
    result = GenerateResult(
        items=items,
        model=replies[0].model,
        latency_ms=latency_ms,
        prompt_tokens=_total([r.prompt_tokens for r in replies]),
        completion_tokens=_total([r.completion_tokens for r in replies]),
        truncated=any(r.finish_reason == "length" for r in replies),
    )
    log.info(
        "generated list model=%s recipes=%s prompt_tokens=%s completion_tokens=%s "
        "latency_ms=%s lines=%s items=%s truncated=%s",
        result.model,
        len(recipes),
        result.prompt_tokens,
        result.completion_tokens,
        latency_ms,
        len(ingredients),
        len(items),
        result.truncated,
    )
    if not items:
        raise LlmError("The model did not return any ingredients. Try again.", 502)
    return result
