"""The one-time admin bootstrap command (python -m app.create_admin)."""

from sqlalchemy import select

from app.db import SessionLocal
from app.models import ROLE_ADMIN, User

from .conftest import ADMIN, run_create_admin


def test_creates_admin_with_hashed_password(capsys):
    assert run_create_admin(*ADMIN) == 0
    with SessionLocal() as db:
        user = db.scalars(select(User)).one()
    assert user.username == ADMIN[0]
    assert user.role == ROLE_ADMIN
    assert user.password_hash.startswith("$argon2id$")
    assert ADMIN[1] not in user.password_hash
    assert "Created admin account" in capsys.readouterr().out


def test_reports_and_exits_when_admin_exists(capsys):
    assert run_create_admin(*ADMIN) == 0
    assert run_create_admin("second-admin", "another-pass-1") == 1
    assert "already exists" in capsys.readouterr().out
    with SessionLocal() as db:
        assert db.scalars(select(User.username)).all() == [ADMIN[0]]


def test_rejects_mismatched_or_weak_password():
    assert run_create_admin("admin", "admin-pass-123", repeat="different-pass") == 2
    assert run_create_admin("admin", "short") == 2
    assert run_create_admin("a", "admin-pass-123") == 2
    with SessionLocal() as db:
        assert db.scalars(select(User)).all() == []
