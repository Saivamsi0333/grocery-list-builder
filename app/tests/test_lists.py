"""Generating, saving and reading lists: sign-in required and ownership checked."""

import httpx

from app import llm

from .conftest import ALICE, RECIPES_TEXT, VLLM_KEY, login, reset_app_state

ITEMS = [
    {
        "aisle": "Produce",
        "name": "Garlic",
        "quantity": "5 cloves",
        "sources": ["stir-fry", "pasta"],
    },
    {"aisle": "Dairy & eggs", "name": "Eggs", "quantity": "6", "sources": ["burritos"]},
]


def save(client, title="Week of Dec 14", items=ITEMS):
    return client.post(
        "/api/lists",
        json={
            "title": title,
            "recipes_text": "recipes",
            "items": items,
            "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
            "latency_ms": 4200,
        },
    )


def test_generate_calls_vllm_with_api_key_and_returns_merged_list(alice_client, fake_vllm):
    r = alice_client.post("/api/lists/generate", json={"recipes_text": RECIPES_TEXT})
    assert r.status_code == 200, r.text
    data = r.json()
    assert len(fake_vllm) == 3  # one request per recipe
    for request in fake_vllm:
        assert request["url"] == "http://vllm.internal:8000/v1/chat/completions"
        assert request["auth"] == f"Bearer {VLLM_KEY}"
        assert request["body"]["model"] == "Qwen/Qwen2.5-1.5B-Instruct"
        assert request["body"]["temperature"] == 0
    sent = sorted(request["body"]["messages"][-1]["content"] for request in fake_vllm)
    assert sent[0] == "Breakfast burritos\n6 eggs"
    garlic = next(i for i in data["items"] if i["name"] == "Garlic")
    assert garlic["quantity"] == "5 cloves"
    assert garlic["sources"] == ["Chicken stir-fry", "Tomato pasta"]
    assert [i["aisle"] for i in data["items"]][:2] == ["Produce", "Meat & seafood"]
    assert data["model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert data["prompt_tokens"] == 3 * 480 and data["completion_tokens"] == 3 * 95
    assert data["latency_ms"] >= 0 and data["truncated"] is False


def test_generate_fails_when_one_recipe_request_fails(alice_client):
    def handler(request):
        if "Tomato pasta" in request.content.decode():
            return httpx.Response(500, text="boom")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Produce | onion | 1 |"}}]},
        )

    llm._transport = httpx.MockTransport(handler)
    r = alice_client.post("/api/lists/generate", json={"recipes_text": RECIPES_TEXT})
    assert r.status_code == 502
    assert "HTTP 500" in r.json()["detail"]


def test_generate_requires_sign_in(make_client, fake_vllm):
    r = make_client().post("/api/lists/generate", json={"recipes_text": "1 onion"})
    assert r.status_code == 401
    assert fake_vllm == []  # the model was never called


def test_generate_rejects_empty_and_oversized_input(alice_client, fake_vllm):
    assert alice_client.post("/api/lists/generate", json={"recipes_text": "  "}).status_code == 422
    too_long = "x" * (llm.MAX_RECIPES_CHARS + 1)
    assert (
        alice_client.post("/api/lists/generate", json={"recipes_text": too_long}).status_code == 422
    )
    assert fake_vllm == []


def test_generate_reports_model_server_errors(alice_client):
    llm._transport = httpx.MockTransport(lambda request: httpx.Response(500, text="boom"))
    r = alice_client.post("/api/lists/generate", json={"recipes_text": "1 onion"})
    assert r.status_code == 502

    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    llm._transport = httpx.MockTransport(timeout)
    r = alice_client.post("/api/lists/generate", json={"recipes_text": "1 onion"})
    assert r.status_code == 504


def test_generate_with_no_usable_lines(alice_client):
    llm._transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Sorry, I can't."}, "finish_reason": "stop"}]
            },
        )
    )
    assert alice_client.post("/api/lists/generate", json={"recipes_text": "x"}).status_code == 502


def test_save_and_read_own_list(alice_client):
    r = save(alice_client)
    assert r.status_code == 201
    list_id = r.json()["id"]
    assert alice_client.get("/api/lists").json()[0]["id"] == list_id
    got = alice_client.get(f"/api/lists/{list_id}").json()
    assert got["title"] == "Week of Dec 14"
    assert got["items"][0]["name"] == "Garlic"
    assert got["model_name"] == "Qwen/Qwen2.5-1.5B-Instruct" and got["latency_ms"] == 4200


def test_owner_comes_from_session_not_request(alice_client, bob_client):
    r = alice_client.post("/api/lists", json={"title": "Mine", "items": ITEMS, "owner_id": 999})
    assert r.status_code == 201
    assert bob_client.get(f"/api/lists/{r.json()['id']}").status_code == 404


def test_other_users_cannot_read_or_delete_a_list(alice_client, bob_client, admin_client):
    list_id = save(alice_client).json()["id"]
    assert bob_client.get(f"/api/lists/{list_id}").status_code == 404
    assert bob_client.delete(f"/api/lists/{list_id}").status_code == 404
    assert bob_client.get("/api/lists").json() == []
    assert admin_client.get(f"/api/lists/{list_id}").status_code == 404  # admins too
    assert alice_client.get(f"/api/lists/{list_id}").status_code == 200


def test_saved_list_survives_restart_and_new_login(make_client, alice_client):
    list_id = save(alice_client).json()["id"]
    alice_client.post("/logout")
    assert alice_client.get(f"/api/lists/{list_id}").status_code == 401

    reset_app_state()  # same as restarting the container: new engine, settings, pool
    client = make_client()
    assert login(client, ALICE).status_code == 200
    assert client.get(f"/api/lists/{list_id}").json()["title"] == "Week of Dec 14"


def test_save_validates_items(alice_client):
    assert save(alice_client, items=[]).status_code == 422
    assert save(alice_client, title="").status_code == 422
    r = save(alice_client, items=[{"aisle": "Spices", "name": "Salt"}])
    assert r.json()["items"][0]["aisle"] == "Baking & spices"  # normalised to a known aisle


def test_delete_own_list(alice_client):
    list_id = save(alice_client).json()["id"]
    assert alice_client.delete(f"/api/lists/{list_id}").status_code == 204
    assert alice_client.get(f"/api/lists/{list_id}").status_code == 404
