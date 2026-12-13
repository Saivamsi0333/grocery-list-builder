"""Sign-in, sign-out and server-side sessions."""

from datetime import timedelta

from sqlalchemy import select, update

from app.auth import SESSION_COOKIE
from app.db import SessionLocal
from app.models import UserSession, utcnow

from .conftest import ADMIN, ALICE, login, run_create_admin


def test_login_sets_httponly_session_cookie(make_client):
    run_create_admin(*ADMIN)
    client = make_client()
    r = login(client, ADMIN)
    assert r.status_code == 200
    assert r.json()["role"] == "admin"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    assert client.get("/api/me").json()["username"] == ADMIN[0]


def test_session_stores_only_a_hash_of_the_token(make_client):
    run_create_admin(*ADMIN)
    client = make_client()
    login(client, ADMIN)
    token = client.cookies[SESSION_COOKIE]
    with SessionLocal() as db:
        stored = db.scalars(select(UserSession.token_hash)).one()
    assert stored != token and len(stored) == 64


def test_wrong_password_and_unknown_user_are_rejected(make_client):
    run_create_admin(*ADMIN)
    client = make_client()
    assert login(client, (ADMIN[0], "wrong-password")).status_code == 401
    assert login(client, ("nobody", "whatever-pass")).status_code == 401
    assert client.get("/api/me").status_code == 401


def test_form_login_redirects(make_client):
    run_create_admin(*ADMIN)
    client = make_client()
    bad = client.post(
        "/login", data={"username": ADMIN[0], "password": "nope"}, follow_redirects=False
    )
    assert bad.status_code == 303 and bad.headers["location"] == "/login?error=1"
    ok = client.post(
        "/login", data={"username": ADMIN[0], "password": ADMIN[1]}, follow_redirects=False
    )
    assert ok.status_code == 303 and ok.headers["location"] == "/"
    assert client.get("/api/me").status_code == 200


def test_logout_ends_the_session_on_the_server(make_client, alice_client):
    token = alice_client.cookies[SESSION_COOKIE]
    r = alice_client.post("/logout", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"
    assert alice_client.get("/api/me").status_code == 401
    # Replaying the old cookie from another browser does not work either.
    replay = make_client()
    replay.cookies.set(SESSION_COOKIE, token)
    assert replay.get("/api/me").status_code == 401
    assert replay.post("/api/lists/generate", json={"recipes_text": "x"}).status_code == 401


def test_logout_only_ends_that_browser(make_client, alice_client):
    other = make_client()
    login(other, ALICE)
    alice_client.post("/logout")
    assert other.get("/api/me").status_code == 200


def test_expired_session_is_rejected(alice_client):
    with SessionLocal() as db:
        db.execute(update(UserSession).values(expires_at=utcnow() - timedelta(minutes=1)))
        db.commit()
    assert alice_client.get("/api/me").status_code == 401


def test_forged_cookie_is_rejected(make_client):
    client = make_client()
    client.cookies.set(SESSION_COOKIE, "made-up-token")
    assert client.get("/api/me").status_code == 401
