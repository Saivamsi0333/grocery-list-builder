"""Parsing the model's lines and merging quantities (no network)."""

import pytest

from app.llm import (
    build_messages,
    combine_quantities,
    merge_ingredients,
    name_key,
    normalize_aisle,
    parse_model_output,
    parse_quantity,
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
aisle | item | quantity | unit | recipe
---|---|---|---|---
| Produce | Garlic | 2 | cloves | pasta |
- Dairy & eggs | eggs | 6 | | burritos
1. Spices | salt | | | pasta
Enjoy your cooking!"""
    items = parse_model_output(text)
    assert [(i.aisle, i.name, i.qty, i.unit) for i in items] == [
        ("Produce", "Garlic", 2.0, "clove"),
        ("Dairy & eggs", "eggs", 6.0, ""),
        ("Baking & spices", "salt", None, ""),
    ]


def test_quantity_and_unit_in_one_column():
    (item,) = parse_model_output("Pasta, rice & grains | rice | 1 cup | | stir-fry")
    assert (item.qty, item.unit) == (1.0, "cup")


def test_merge_adds_quantities_across_recipes():
    items = merge_ingredients(
        parse_model_output(
            "Produce | garlic | 2 | clove | stir-fry\n"
            "Produce | Garlic | 3 | cloves | pasta\n"
            "Produce | red bell pepper | 1 | | stir-fry\n"
            "Produce | red bell peppers | 1 | | burritos\n"
            "Meat & seafood | chicken breast | 1 | lb | stir-fry\n"
        )
    )
    by_name = {i["name"].lower(): i for i in items}
    assert by_name["garlic"]["quantity"] == "5 cloves"
    assert by_name["garlic"]["sources"] == ["stir-fry", "pasta"]
    assert by_name["red bell pepper"]["quantity"] == "2"
    assert [i["aisle"] for i in items] == ["Produce", "Produce", "Meat & seafood"]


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
    assert "aisle | item | quantity | unit | recipe" in messages[0]["content"]
