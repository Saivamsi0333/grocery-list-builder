"""Run the README's verification checks against the deployed app and print the results.

Run it from your own computer (not the app host), with the app's public URL:

    pip install httpx
    python scripts/check_deployment.py http://<AppUrl> \
        --vllm-ip <vllm-private-ip> --db-host <rds-endpoint>

It asks for the admin password, creates a throwaway regular user, and walks
through checks 1 to 8 of README section 5. Check 4 pauses while you restart the
app on the app host. It ends with a Markdown table to paste into the README and
the timing of one traced request. ``--load N`` also sends N list requests at the
same time and reports how long they took, for the design-decision measurement.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import os
import secrets
import socket
import statistics
import sys
import time

import httpx

RECIPES = """Chicken stir-fry
1 lb chicken breast
2 cloves garlic
1 tbsp soy sauce
1 red bell pepper
1 cup rice

Tomato pasta
8 oz spaghetti
3 cloves garlic
1 can crushed tomatoes
1 onion

Breakfast burritos
6 eggs
4 tortillas
1 cup shredded cheddar
1 red bell pepper"""

LOAD_RECIPE = "Tomato pasta\n8 oz spaghetti\n3 cloves garlic\n1 can crushed tomatoes\n1 onion"
MODEL_TIMEOUT = httpx.Timeout(600.0, connect=10.0)

results: list[tuple[str, str, str, str]] = []


def record(number: str, check: str, expected: str, ok: bool, detail: str) -> None:
    mark = "PASS" if ok else "FAIL"
    results.append((number, check, expected, f"{mark}: {detail}"))
    print(f"[{mark}] {number}. {check}: {detail}")


def new_client(base: str) -> httpx.Client:
    return httpx.Client(base_url=base, timeout=MODEL_TIMEOUT, follow_redirects=False)


def sign_in(client: httpx.Client, username: str, password: str) -> httpx.Response:
    return client.post("/api/login", json={"username": username, "password": password})


def tcp_reachable(host: str, port: int, timeout: float = 5.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


async def load_test(base: str, cookies: httpx.Cookies, n: int) -> None:
    async def one(client: httpx.AsyncClient) -> tuple[float, int, int | None]:
        started = time.perf_counter()
        r = await client.post("/api/lists/generate", json={"recipes_text": LOAD_RECIPE})
        server_ms = r.json().get("latency_ms") if r.status_code == 200 else None
        return time.perf_counter() - started, r.status_code, server_ms

    print(f"\nLoad test: {n} list requests at the same time (one recipe each)...")
    async with httpx.AsyncClient(base_url=base, cookies=cookies, timeout=MODEL_TIMEOUT) as client:
        started = time.perf_counter()
        outcomes = await asyncio.gather(*(one(client) for _ in range(n)), return_exceptions=True)
        wall = time.perf_counter() - started
    times = [o[0] for o in outcomes if isinstance(o, tuple) and o[1] == 200]
    failures = [o if isinstance(o, BaseException) else o[1] for o in outcomes]
    failures = [f for f in failures if f != 200]
    print(f"  wall time for all {n}: {wall:.1f} s")
    if times:
        print(
            f"  per request: min {min(times):.1f} s, median {statistics.median(times):.1f} s, "
            f"max {max(times):.1f} s"
        )
    print(f"  succeeded: {len(times)} of {n}; failures: {failures or 'none'}")
    print("  Watch CPU on both hosts while it runs (top, or CloudWatch CPUUtilization).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base_url", help="the app's public URL, for example http://3.80.1.2")
    parser.add_argument("--admin", default="admin", help="admin username (default: admin)")
    parser.add_argument("--vllm-ip", help="vLLM private IP, for check 8")
    parser.add_argument("--db-host", help="RDS endpoint, for check 8")
    parser.add_argument("--load", type=int, default=0, help="also send N requests at once")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    admin_password = os.environ.get("CHECK_ADMIN_PASSWORD") or getpass.getpass(
        f"Password for admin user '{args.admin}': "
    )
    user = f"check{secrets.token_hex(3)}"
    password = secrets.token_urlsafe(12)

    # 1. Admin signs in and creates a regular user.
    admin = new_client(base)
    r = sign_in(admin, args.admin, admin_password)
    if r.status_code != 200 or r.json().get("role") != "admin":
        print(f"Admin sign-in failed: HTTP {r.status_code} {r.text[:200]}")
        return 1
    r = admin.post("/api/admin/users", json={"username": user, "password": password})
    names = [u["username"] for u in admin.get("/api/admin/users").json()]
    record(
        "1",
        f"Admin signs in and creates regular user `{user}`",
        "201, user exists",
        r.status_code == 201 and user in names,
        f"HTTP {r.status_code}, user listed: {user in names}",
    )

    # 2. The user signs in in a separate session, generates and saves a list.
    laptop = new_client(base)
    sign_in(laptop, user, password)
    started = time.perf_counter()
    gen = laptop.post("/api/lists/generate", json={"recipes_text": RECIPES})
    round_trip = time.perf_counter() - started
    if gen.status_code != 200:
        record("2", f"`{user}` generates and saves a list", "list saved", False, gen.text[:200])
        return 1
    g = gen.json()
    saved = laptop.post(
        "/api/lists",
        json={
            "title": "Deployment check",
            "recipes_text": RECIPES,
            "items": g["items"],
            "model_name": g["model"],
            "latency_ms": g["latency_ms"],
        },
    )
    list_id = saved.json().get("id") if saved.status_code == 201 else None
    record(
        "2",
        f"`{user}` signs in from a separate session, generates and saves a list",
        "list saved for that user",
        saved.status_code == 201,
        f"{len(g['items'])} items, saved as list {list_id} (HTTP {saved.status_code})",
    )
    print("  Items:")
    for item in g["items"]:
        print(f"    {item['aisle']:22} {item['name']:24} {item['quantity']}")

    # 3. Logging out ends that session.
    laptop.post("/logout")
    r = laptop.post("/api/lists/generate", json={"recipes_text": "1 onion"})
    page = laptop.get("/")
    record(
        "3",
        f"`{user}` logs out, then submits recipes",
        "401, redirected to login",
        r.status_code == 401 and page.status_code == 303,
        f"API HTTP {r.status_code}; page HTTP {page.status_code} to {page.headers.get('location')}",
    )

    # 4. Saved work survives an app restart.
    input(
        "\nNow restart the app: on the app host, in grocery-list-builder/app, run\n"
        "  sudo docker compose restart\nthen press Enter here... "
    )
    for _ in range(30):
        try:
            if httpx.get(f"{base}/healthz", timeout=5).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(2)
    laptop = new_client(base)
    sign_in(laptop, user, password)
    r = laptop.get(f"/api/lists/{list_id}")
    record(
        "4",
        f"Restart the app, then `{user}` signs in and opens the saved list",
        "list returned",
        r.status_code == 200 and len(r.json().get("items", [])) == len(g["items"]),
        f"HTTP {r.status_code}, {len(r.json().get('items', []))} items",
    )

    # 5. A regular user cannot use admin endpoints.
    intruder = f"{user}x"
    r = laptop.post("/api/admin/users", json={"username": intruder, "password": password})
    names = [u["username"] for u in admin.get("/api/admin/users").json()]
    record(
        "5",
        f"`{user}` calls `POST /api/admin/users`",
        "403, no row added",
        r.status_code == 403 and intruder not in names,
        f"HTTP {r.status_code}, user added: {intruder in names}",
    )

    # 6. Deleting the account ends both existing sessions...
    phone = new_client(base)
    sign_in(phone, user, password)
    before = [c.get(f"/api/lists/{list_id}").status_code for c in (laptop, phone)]
    user_id = next(u["id"] for u in admin.get("/api/admin/users").json() if u["username"] == user)
    deleted = admin.delete(f"/api/admin/users/{user_id}")
    after = [c.get(f"/api/lists/{list_id}").status_code for c in (laptop, phone)]
    record(
        "6",
        f"Admin deletes `{user}`; both of their signed-in sessions request the list",
        "401 for both",
        deleted.status_code == 204 and after == [401, 401],
        f"before {before}, delete HTTP {deleted.status_code}, after {after}",
    )

    # 7. ...and new logins.
    r = sign_in(new_client(base), user, password)
    record(
        "7",
        f"Fresh login with `{user}`'s credentials",
        "fails",
        r.status_code == 401,
        f"HTTP {r.status_code}",
    )

    # 8. The model server and database are not reachable from outside the VPC.
    targets = []
    if args.vllm_ip:
        targets.append(("vLLM", args.vllm_ip, 8000))
    if args.db_host:
        targets.append(("RDS", args.db_host, 5432))
    if targets:
        reach = {name: tcp_reachable(host, port) for name, host, port in targets}
        record(
            "8",
            "Connect to the vLLM private IP and the RDS endpoint from outside the VPC",
            "times out",
            not any(reach.values()),
            ", ".join(f"{name} {'REACHABLE' if ok else 'timed out'}" for name, ok in reach.items()),
        )

    print("\n| # | Check | Expected | Result |\n|---|---|---|---|")
    for row in results:
        print("| " + " | ".join(row) + " |")

    print("\nOperational measurement (check 2's request):")
    print(f"  model: {g['model']}")
    print(f"  prompt tokens: {g['prompt_tokens']}, completion tokens: {g['completion_tokens']}")
    print(f"  latency_ms (first vLLM request sent to last response received): {g['latency_ms']}")
    print(f"  browser-side round trip: {round_trip * 1000:.0f} ms")
    print("  Per-request lines: sudo docker compose logs app | grep 'vllm request'")

    if args.load > 0:
        admin_cookies = admin.cookies  # the admin may generate lists too
        asyncio.run(load_test(base, admin_cookies, args.load))

    return 0 if all(row[3].startswith("PASS") for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
