"""Test fixtures: a fresh SQLite database per test and a fake vLLM server.

The app code is the same that runs on AWS; only the settings differ
(DATABASE_URL, VLLM_API_KEY and SESSION_SECRET are given directly instead of
being read from Secrets Manager), and httpx.MockTransport stands in for vLLM.

Set TEST_DATABASE_URL (for example postgresql+psycopg://user:pass@localhost/test)
to run the same tests against PostgreSQL; its tables are dropped before each test.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app import config, db, llm
from app.create_admin import main as create_admin_main
from app.models import Base

ADMIN = ("admin", "admin-pass-123")
ALICE = ("alice", "alice-pass-123")
BOB = ("bob", "bob-pass-12345")
VLLM_KEY = "test-vllm-key"

RECIPES_TEXT = """Chicken stir-fry
1 lb chicken breast
2 cloves garlic
1 tbsp soy sauce

Tomato pasta
3 cloves garlic, minced
1 can crushed tomatoes

Breakfast burritos
6 eggs"""

# What the fake model answers, by the first line of the recipe it is sent.
FAKE_MODEL_OUTPUT = {
    "Chicken stir-fry": "Meat & seafood | chicken breast | 1 | lb\n"
    "Produce | garlic | 2 | clove\n"
    "Condiments & sauces | soy sauce | 1 | tbsp",
    "Tomato pasta": "Produce | garlic | 3 | cloves\nCanned goods | crushed tomatoes | 1 | can",
    "Breakfast burritos": "Dairy & eggs | eggs | 6 |",
}
FAKE_DEFAULT_OUTPUT = "Produce | onion | 1 |"


def reset_app_state() -> None:
    """What a process restart does: new settings, engine and session factory."""
    if db.get_engine.cache_info().currsize:
        db.get_engine().dispose()
    db.get_engine.cache_clear()
    db._session_factory.cache_clear()
    config.get_settings.cache_clear()


@pytest.fixture(autouse=True)
def app_env(tmp_path, monkeypatch) -> Iterator[None]:
    for name in (
        "DB_HOST",
        "DB_NAME",
        "DB_SECRET_ARN",
        "VLLM_API_KEY_SECRET_ARN",
        "SESSION_SECRET_ARN",
    ):
        monkeypatch.delenv(name, raising=False)
    test_db = os.environ.get("TEST_DATABASE_URL")
    monkeypatch.setenv("DATABASE_URL", test_db or f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setenv("VLLM_BASE_URL", "http://vllm.internal:8000/v1")
    monkeypatch.setenv("VLLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    monkeypatch.setenv("VLLM_API_KEY", VLLM_KEY)
    monkeypatch.setenv("SESSION_SECRET", "test-session-secret")
    reset_app_state()
    if test_db:
        Base.metadata.drop_all(db.get_engine())
    yield
    llm._transport = None
    reset_app_state()


@pytest.fixture
def make_client() -> Iterator[Callable[[], TestClient]]:
    """Each client has its own cookie jar, like a separate browser."""
    from app.main import app

    clients: list[TestClient] = []

    def factory() -> TestClient:
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


def run_create_admin(username: str, password: str, repeat: str | None = None) -> int:
    answers = iter([password, password if repeat is None else repeat])
    return create_admin_main(input_fn=lambda _: username, getpass_fn=lambda _: next(answers))


def login(client: TestClient, creds: tuple[str, str]) -> httpx.Response:
    return client.post("/api/login", json={"username": creds[0], "password": creds[1]})


@pytest.fixture
def admin_client(make_client) -> TestClient:
    assert run_create_admin(*ADMIN) == 0
    client = make_client()
    assert login(client, ADMIN).status_code == 200
    return client


def _user_client(make_client, admin_client, creds) -> TestClient:
    r = admin_client.post("/api/admin/users", json={"username": creds[0], "password": creds[1]})
    assert r.status_code == 201, r.text
    client = make_client()
    assert login(client, creds).status_code == 200
    return client


@pytest.fixture
def alice_client(make_client, admin_client) -> TestClient:
    return _user_client(make_client, admin_client, ALICE)


@pytest.fixture
def bob_client(make_client, admin_client) -> TestClient:
    return _user_client(make_client, admin_client, BOB)


@pytest.fixture
def fake_vllm() -> list[dict]:
    """Route model calls to a fake OpenAI-compatible endpoint; returns the requests seen."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": body,
            }
        )
        first_line = body["messages"][-1]["content"].splitlines()[0]
        content = FAKE_MODEL_OUTPUT.get(first_line, FAKE_DEFAULT_OUTPUT)
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen2.5-1.5B-Instruct",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 480, "completion_tokens": 95},
            },
        )

    llm._transport = httpx.MockTransport(handler)
    return seen
