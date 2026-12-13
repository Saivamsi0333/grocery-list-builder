"""The admin role is enforced on the server for account creation and deletion."""

from sqlalchemy import select

from app.db import SessionLocal
from app.models import GroceryList, User, UserSession

from .conftest import ALICE, login


def usernames() -> list[str]:
    with SessionLocal() as db:
        return list(db.scalars(select(User.username).order_by(User.id)))


def test_admin_creates_regular_user(admin_client):
    r = admin_client.post(
        "/api/admin/users", json={"username": "carol", "password": "carol-pass-1"}
    )
    assert r.status_code == 201
    assert r.json()["role"] == "user"
    assert "carol" in usernames()


def test_duplicate_and_invalid_usernames(admin_client):
    body = {"username": "carol", "password": "carol-pass-1"}
    assert admin_client.post("/api/admin/users", json=body).status_code == 201
    assert admin_client.post("/api/admin/users", json=body).status_code == 409
    bad_name = {"username": "c d", "password": "carol-pass-1"}
    assert admin_client.post("/api/admin/users", json=bad_name).status_code == 422
    short_pw = {"username": "dave", "password": "short"}
    assert admin_client.post("/api/admin/users", json=short_pw).status_code == 422


def test_regular_user_cannot_create_or_delete_accounts(alice_client):
    before = usernames()
    r = alice_client.post("/api/admin/users", json={"username": "eve", "password": "eve-pass-123"})
    assert r.status_code == 403
    assert usernames() == before  # no account was created
    assert alice_client.get("/api/admin/users").status_code == 403
    assert alice_client.delete("/api/admin/users/1").status_code == 403
    assert usernames() == before


def test_role_in_request_body_is_ignored(alice_client):
    # Extra fields cannot smuggle in a role: new accounts are always regular users.
    r = alice_client.post(
        "/api/admin/users", json={"username": "eve", "password": "eve-pass-123", "role": "admin"}
    )
    assert r.status_code == 403


def test_anonymous_cannot_use_admin_routes(make_client):
    client = make_client()
    assert (
        client.post("/api/admin/users", json={"username": "x", "password": "y"}).status_code == 401
    )
    assert client.delete("/api/admin/users/1").status_code == 401


def test_admin_accounts_cannot_be_deleted(admin_client):
    admin_id = admin_client.get("/api/me").json()["id"]
    assert admin_client.delete(f"/api/admin/users/{admin_id}").status_code == 400
    assert admin_client.delete("/api/admin/users/9999").status_code == 404


def test_deleting_user_ends_sessions_and_logins(make_client, admin_client, alice_client, fake_vllm):
    saved = alice_client.post(
        "/api/lists",
        json={"title": "Week", "items": [{"aisle": "Produce", "name": "Garlic"}]},
    ).json()
    alice_id = alice_client.get("/api/me").json()["id"]
    phone = make_client()  # a second, separate session (another browser or device)
    assert login(phone, ALICE).status_code == 200
    assert phone.get(f"/api/lists/{saved['id']}").status_code == 200

    assert admin_client.delete(f"/api/admin/users/{alice_id}").status_code == 204

    # Both of her signed-in sessions lose access immediately...
    for client in (alice_client, phone):
        assert client.get(f"/api/lists/{saved['id']}").status_code == 401
        assert client.post("/api/lists/generate", json={"recipes_text": "x"}).status_code == 401
    # ...a fresh login with the old credentials fails...
    assert login(make_client(), ALICE).status_code == 401
    # ...and her sessions and lists are gone from the database.
    with SessionLocal() as db:
        assert db.scalars(select(UserSession).where(UserSession.user_id == alice_id)).all() == []
        assert db.scalars(select(GroceryList).where(GroceryList.owner_id == alice_id)).all() == []
    assert "alice" not in usernames()
