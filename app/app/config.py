"""Application settings.

Non-secret settings come from environment variables. On the app host they are
written to /etc/grocery/app.env by the CloudFormation user data and passed to
the container by docker compose. That file holds only Secrets Manager ARNs; the
secret values are fetched at runtime with the EC2 instance role, so no
credential is ever stored in the repository or on disk.

For local development and tests the secrets can be given directly with
DATABASE_URL, VLLM_API_KEY and SESSION_SECRET.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from functools import lru_cache


class ConfigError(RuntimeError):
    """A required setting is missing."""


@dataclass(frozen=True)
class Settings:
    aws_region: str
    # Database: either a full URL (local dev/tests) or the RDS host plus the
    # ARN of the RDS-managed master user secret.
    database_url: str | None
    db_host: str | None
    db_port: int
    db_sslmode: str
    db_name: str | None
    db_secret_arn: str | None
    # vLLM OpenAI-compatible server (private subnet).
    vllm_base_url: str
    vllm_model: str
    vllm_api_key: str
    vllm_timeout_s: float
    vllm_max_tokens: int
    # Sessions.
    session_secret: str
    session_ttl_hours: int
    cookie_secure: bool


_secret_cache: dict[str, str] = {}
_secret_lock = threading.Lock()


def get_secret(arn: str, region: str, *, refresh: bool = False) -> str:
    """Return a SecretString from Secrets Manager, cached in memory.

    ``refresh=True`` bypasses the cache, e.g. after RDS rotates the DB password.
    """
    with _secret_lock:
        if not refresh and arn in _secret_cache:
            return _secret_cache[arn]
    import boto3  # imported lazily so local runs and tests do not need AWS

    client = boto3.client("secretsmanager", region_name=region)
    value = client.get_secret_value(SecretId=arn)["SecretString"]
    with _secret_lock:
        _secret_cache[arn] = value
    return value


def db_credentials(settings: Settings, *, refresh: bool = False) -> tuple[str, str]:
    """Username and password from the RDS-managed secret (JSON)."""
    if not settings.db_secret_arn:
        raise ConfigError("DB_SECRET_ARN is not set")
    data = json.loads(get_secret(settings.db_secret_arn, settings.aws_region, refresh=refresh))
    return data["username"], data["password"]


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigError(f"Missing required setting {name}")
    return value


def _secret_setting(plain_name: str, arn_name: str, region: str) -> str:
    """Use the plain env var if set (local dev), else fetch the secret by ARN."""
    plain = os.environ.get(plain_name, "").strip()
    if plain:
        return plain
    arn = os.environ.get(arn_name, "").strip()
    if not arn:
        raise ConfigError(f"Set {arn_name} (or {plain_name} for local development)")
    return get_secret(arn, region)


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_settings() -> Settings:
    env = os.environ
    region = env.get("AWS_REGION", "").strip() or "us-east-1"
    database_url = env.get("DATABASE_URL", "").strip() or None
    if database_url is None:
        db_host = _require("DB_HOST")
        db_name = _require("DB_NAME")
        db_secret_arn = _require("DB_SECRET_ARN")
    else:
        db_host = db_name = db_secret_arn = None

    return Settings(
        aws_region=region,
        database_url=database_url,
        db_host=db_host,
        db_port=int(env.get("DB_PORT", "").strip() or 5432),
        # RDS for PostgreSQL 15+ rejects unencrypted connections (rds.force_ssl=1).
        db_sslmode=env.get("DB_SSLMODE", "").strip() or "require",
        db_name=db_name,
        db_secret_arn=db_secret_arn,
        vllm_base_url=_require("VLLM_BASE_URL").rstrip("/"),
        vllm_model=_require("VLLM_MODEL"),
        vllm_api_key=_secret_setting("VLLM_API_KEY", "VLLM_API_KEY_SECRET_ARN", region),
        vllm_timeout_s=float(env.get("VLLM_TIMEOUT_S", "").strip() or 300),
        vllm_max_tokens=int(env.get("VLLM_MAX_TOKENS", "").strip() or 1536),
        session_secret=_secret_setting("SESSION_SECRET", "SESSION_SECRET_ARN", region),
        session_ttl_hours=int(env.get("SESSION_TTL_HOURS", "").strip() or 12),
        cookie_secure=_bool("COOKIE_SECURE", False),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
