import pytest

from app.core.config import Settings, get_settings


def test_cors_origin_list_parses_comma_separated_origins() -> None:
    settings = Settings(
        CORS_ORIGINS="http://localhost:5173, http://127.0.0.1:5173, ",
    )
    assert settings.cors_origin_list == [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


def test_bedrock_api_key_falls_back_to_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEDROCK_API_KEY", "")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "fallback-token")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.bedrock_api_key == "fallback-token"
