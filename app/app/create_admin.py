"""One-time setup command that creates the first administrator account.

Run it from a shell on the app host, inside the app container:

    sudo docker compose exec app python -m app.create_admin

It prompts for a username and password, stores the account with the admin role
and an Argon2 password hash, and exits without changes if an admin already
exists.
"""

from __future__ import annotations

import getpass
import sys
from collections.abc import Callable

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from .db import SessionLocal, init_db
from .models import ROLE_ADMIN, User
from .security import hash_password, validate_password, validate_username


def main(
    input_fn: Callable[[str], str] = input,
    getpass_fn: Callable[[str], str] = getpass.getpass,
) -> int:
    init_db()
    with SessionLocal() as db:
        existing = db.scalars(select(User).where(User.role == ROLE_ADMIN).limit(1)).first()
        if existing is not None:
            print(f"An admin account already exists ({existing.username!r}). Nothing to do.")
            return 1

        username = input_fn("Admin username: ").strip()
        if error := validate_username(username):
            print(error, file=sys.stderr)
            return 2
        password = getpass_fn("Admin password: ")
        if error := validate_password(password):
            print(error, file=sys.stderr)
            return 2
        if getpass_fn("Repeat password: ") != password:
            print("Passwords do not match.", file=sys.stderr)
            return 2

        db.add(User(username=username, password_hash=hash_password(password), role=ROLE_ADMIN))
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            print(f"Username {username!r} is already taken.", file=sys.stderr)
            return 2

    print(f"Created admin account {username!r}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
