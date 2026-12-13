"""Settings: secrets come from Secrets Manager by ARN when not given directly."""

import json

import pytest

from app import config


class FakeSecretsManager:
    def __init__(self, values):
        self.values = values
        self.calls = []

    def get_secret_value(self, SecretId):  # noqa: N803 - boto3's parameter name
        self.calls.append(SecretId)
        return {"SecretString": self.values[SecretId]}


@pytest.fixture
def fake_sm(monkeypatch):
    fake = FakeSecretsManager(
        {
            "arn:db": json.dumps({"username": "grocery_admin", "password": "db-pass"}),
            "arn:vllm": "vllm-key-from-sm",
            "arn:session": "session-key-from-sm",
        }
    )
    import boto3

    monkeypatch.setattr(boto3, "client", lambda service, region_name=None: fake)
    config._secret_cache.clear()
    yield fake
    config._secret_cache.clear()


def test_aws_settings_read_secrets_by_arn(monkeypatch, fake_sm):
    monkeypatch.delenv("DATABASE_URL")
    monkeypatch.delenv("VLLM_API_KEY")
    monkeypatch.delenv("SESSION_SECRET")
    # The same variables /etc/grocery/app.env provides on the app host.
    for name, value in {
        "AWS_REGION": "us-east-1",
        "DB_HOST": "grocery-db.example.us-east-1.rds.amazonaws.com",
        "DB_PORT": "5432",
        "DB_NAME": "grocery",
        "DB_SECRET_ARN": "arn:db",
        "VLLM_API_KEY_SECRET_ARN": "arn:vllm",
        "SESSION_SECRET_ARN": "arn:session",
    }.items():
        monkeypatch.setenv(name, value)

    settings = config.load_settings()
    assert settings.vllm_api_key == "vllm-key-from-sm"
    assert settings.session_secret == "session-key-from-sm"
    assert settings.database_url is None
    assert config.db_credentials(settings) == ("grocery_admin", "db-pass")
    # Cached after the first read; refresh=True re-reads (used after RDS rotates the password).
    config.db_credentials(settings)
    assert fake_sm.calls.count("arn:db") == 1
    config.db_credentials(settings, refresh=True)
    assert fake_sm.calls.count("arn:db") == 2


def test_missing_settings_fail_fast(monkeypatch):
    monkeypatch.delenv("VLLM_BASE_URL")
    with pytest.raises(config.ConfigError, match="VLLM_BASE_URL"):
        config.load_settings()
    monkeypatch.setenv("VLLM_BASE_URL", "http://x/v1")
    monkeypatch.delenv("SESSION_SECRET")
    with pytest.raises(config.ConfigError, match="SESSION_SECRET_ARN"):
        config.load_settings()
