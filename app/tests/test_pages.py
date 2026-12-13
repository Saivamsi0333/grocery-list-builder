"""HTML pages: login redirects, admin page role check, list ownership."""

from .conftest import ADMIN, run_create_admin


def test_pages_redirect_to_login_when_signed_out(make_client):
    client = make_client()
    for path in ("/", "/lists", "/lists/1", "/admin"):
        r = client.get(path, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/login", path
    assert client.get("/login").status_code == 200


def test_signed_in_user_skips_login_page(alice_client):
    r = alice_client.get("/login", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"


def test_admin_page_is_forbidden_for_regular_users(alice_client, admin_client):
    assert alice_client.get("/admin").status_code == 403
    page = admin_client.get("/admin")
    assert page.status_code == 200 and "alice" in page.text


def test_list_page_checks_ownership(alice_client, bob_client):
    r = alice_client.post(
        "/api/lists",
        json={"title": "Alice's <b>list</b>", "items": [{"aisle": "Produce", "name": "Garlic"}]},
    )
    list_id = r.json()["id"]
    page = alice_client.get(f"/lists/{list_id}")
    assert page.status_code == 200
    assert "Alice&#39;s &lt;b&gt;list&lt;/b&gt;" in page.text  # HTML is escaped
    assert bob_client.get(f"/lists/{list_id}").status_code == 404


def test_login_page_shows_error(make_client):
    run_create_admin(*ADMIN)
    assert "Wrong username or password" in make_client().get("/login?error=1").text


def test_healthz(make_client):
    assert make_client().get("/healthz").json() == {"status": "ok", "database": "ok"}
