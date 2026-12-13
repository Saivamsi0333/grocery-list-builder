"""Parsing the model's lines and merging quantities (no network)."""

import pytest

from app.llm import (
    build_messages,
    combine_quantities,
    item_aisle,
    merge_ingredients,
    name_key,
    normalize_aisle,
    parse_model_output,
    parse_quantity,
    split_recipes,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2", (2.0, "")),
        ("1 1/2 cups", (1.5, "cups")),
        ("1/2", (0.5, "")),
        ("½ tsp", (0.5, "tsp")),
        ("1½", (1.5, "")),
        ("2-3", (3.0, "")),
        ("0.25", (0.25, "")),
        ("to taste", (None, "to taste")),
        ("", (None, "")),
    ],
)
def test_parse_quantity(text, expected):
    assert parse_quantity(text) == expected


def test_parse_skips_headers_notes_and_markdown():
    text = """Here is your list:
aisle | item | quantity | unit
---|---|---|---
| Produce | Garlic | 2 | cloves |
- Dairy & eggs | eggs | 6 | | burritos
1. Spices | salt | |
Enjoy your cooking!"""
    items = parse_model_output(text, "Pasta")
    assert [(i.aisle, i.name, i.qty, i.unit, i.recipe) for i in items] == [
        ("Produce", "Garlic", 2.0, "clove", "Pasta"),
        ("Dairy & eggs", "eggs", 6.0, "", "Pasta"),  # a fifth column is ignored
        ("Baking & spices", "salt", None, "", "Pasta"),
    ]


def test_quantity_and_unit_in_one_column():
    (item,) = parse_model_output("Pasta, rice & grains | rice | 1 cup |")
    assert (item.qty, item.unit) == (1.0, "cup")


def test_merge_adds_quantities_across_recipes():
    items = merge_ingredients(
        parse_model_output(
            "Produce | garlic | 2 | clove\n"
            "Produce | red bell pepper | 1 |\n"
            "Meat & seafood | chicken breast | 1 | lb\n",
            "Stir-fry",
        )
        + parse_model_output("Produce | Garlic | 3 | cloves", "Pasta")
        + parse_model_output("Produce | red bell peppers | 1 |", "Burritos")
    )
    by_name = {i["name"].lower(): i for i in items}
    assert by_name["garlic"]["quantity"] == "5 cloves"
    assert by_name["garlic"]["sources"] == ["Stir-fry", "Pasta"]
    assert by_name["red bell pepper"]["quantity"] == "2"
    assert [i["aisle"] for i in items] == ["Produce", "Produce", "Meat & seafood"]


def test_split_recipes_with_title_lines():
    recipes = split_recipes(
        "Chicken stir-fry\n1 lb chicken breast\n2 cloves garlic\n\n\n"
        "Tomato pasta:\n8 oz spaghetti\n  \nsalt to taste\n1 onion"
    )
    assert [r.title for r in recipes] == ["Chicken stir-fry", "Tomato pasta", ""]
    assert recipes[0].text == "Chicken stir-fry\n1 lb chicken breast\n2 cloves garlic"
    assert recipes[2].text == "salt to taste\n1 onion"


def test_split_recipes_one_per_line():
    recipes = split_recipes(
        "Monday - Chili: 1 lb ground beef, 1 onion, diced\n"
        "Tuesday: Pancakes -- 2 cups flour, 2 eggs\n"
        "Salad: lettuce, tomato, dressing"
    )
    assert [r.title for r in recipes] == ["Monday - Chili", "Tuesday: Pancakes", "Salad"]
    assert recipes[1].text == "Tuesday: Pancakes -- 2 cups flour, 2 eggs"


def test_split_recipes_without_structure_is_one_request():
    (recipe,) = split_recipes("1 lb beef\n2 onions, chopped\n1 can tomatoes")
    assert recipe.title == ""


@pytest.mark.parametrize(
    ("name", "unit", "aisle"),
    [
        ("onion", "", "Produce"),
        ("red bell peppers", "", "Produce"),
        ("black pepper", "", "Baking & spices"),
        ("garlic powder", "tsp", "Baking & spices"),
        ("peanut butter", "", "Condiments & sauces"),
        ("chicken stock", "", "Canned goods"),
        ("tomatoes", "can", "Canned goods"),
        ("salmon fillets", "", "Meat & seafood"),
        ("Caesar dressing", "", "Condiments & sauces"),
        ("frozen peas", "", "Frozen"),
        ("dragon fruit", "", None),
    ],
)
def test_item_aisle_table(name, unit, aisle):
    assert item_aisle(name, unit) == aisle


def test_table_overrides_model_aisle_only_for_known_items():
    onion, dragon = parse_model_output("Beverages | onion | 1 |\nProduce | dragon fruit | 1 |")
    assert onion.aisle == "Produce"
    assert dragon.aisle == "Produce"


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        ([(1, "cup"), (4, "tbsp")], "1 1/4 cups"),
        ([(1, "tbsp"), (3, "tsp")], "2 tbsp"),
        ([(8, "oz"), (8, "oz")], "16 oz"),
        ([(500, "g"), (1, "kg")], "1 1/2 kg"),
        ([(2, "clove"), (1, "tsp")], "1 tsp + 2 cloves"),
        ([(None, "")], "as needed"),
        ([(None, ""), (2, "")], "2"),
        ([(1, "can")], "1 can"),
        ([(0.3333, "cup")], "1/3 cup"),
    ],
)
def test_combine_quantities(parts, expected):
    assert combine_quantities(parts) == expected


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Eggs", "egg"),
        ("tomatoes", "tomato"),
        ("cherries", "cherry"),
        ("red bell peppers", "red bell pepper"),
    ],
)
def test_name_key_merges_plurals(a, b):
    assert name_key(a) == name_key(b)


def test_name_key_keeps_words_ending_in_s():
    assert name_key("asparagus") == "asparagus"
    assert name_key("hummus") == "hummus"
    assert name_key("couscous") == "couscous"


@pytest.mark.parametrize(
    ("raw", "aisle"),
    [
        ("produce", "Produce"),
        ("Dairy", "Dairy & eggs"),
        ("Meat", "Meat & seafood"),
        ("spices", "Baking & spices"),
        ("Canned", "Canned goods"),
        ("nonsense", "Other"),
    ],
)
def test_normalize_aisle(raw, aisle):
    assert normalize_aisle(raw) == aisle


def test_prompt_has_one_shot_example_and_user_text_last():
    messages = build_messages("  Tacos\n1 lb beef  ")
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1]["content"] == "Tacos\n1 lb beef"
    assert "aisle | item | quantity | unit\n" in messages[0]["content"]


def test_units_the_recipe_never_uses_are_dropped():
    source = "Burritos\n6 eggs\n1 red bell pepper\n2 tablespoons salsa"
    eggs, pepper, salsa = parse_model_output(
        "Dairy & eggs | egg | 6 | dozen\nProduce | bell pepper | 1 | red\n"
        "Condiments & sauces | salsa | 2 | tbsp",
        "Burritos",
        source,
    )
    assert (eggs.qty, eggs.unit) == (6.0, "")
    assert (pepper.qty, pepper.unit) == (1.0, "")
    assert salsa.unit == "tbsp"  # "tablespoons" in the recipe is the same unit
