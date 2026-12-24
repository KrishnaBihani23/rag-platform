"""The structlog redaction processor hides credential-ish values."""

from __future__ import annotations

from app.core.logging import REDACTED, redact_sensitive


def _run(event_dict: dict[str, object]) -> dict[str, object]:
    return dict(redact_sensitive(None, "info", dict(event_dict)))


def test_sensitive_top_level_keys_are_redacted() -> None:
    result = _run(
        {
            "event": "login",
            "password": "hunter2",
            "token": "abc123",
            "cookie": "rs_session=xyz",
            "authorization": "Bearer abc",
            "email": "user@example.com",
        }
    )

    assert result["password"] == REDACTED
    assert result["token"] == REDACTED
    assert result["cookie"] == REDACTED
    assert result["authorization"] == REDACTED
    # Non-sensitive fields must survive, or the logs become useless.
    assert result["email"] == "user@example.com"
    assert result["event"] == "login"


def test_key_variants_are_matched_by_substring() -> None:
    result = _run({"new_password": "x", "session_token": "y", "api_key": "z"})
    assert result["new_password"] == REDACTED
    assert result["session_token"] == REDACTED
    assert result["api_key"] == REDACTED


def test_nested_structures_are_redacted() -> None:
    result = _run(
        {
            "event": "signup",
            "payload": {"email": "a@example.com", "password": "hunter2"},
            "attempts": [{"token": "t1"}, {"token": "t2"}],
        }
    )

    assert result["payload"] == {"email": "a@example.com", "password": REDACTED}
    assert result["attempts"] == [{"token": REDACTED}, {"token": REDACTED}]


def test_raw_secret_value_never_appears_in_the_rendered_event() -> None:
    result = _run({"event": "login", "password": "hunter2", "token": "abc123"})
    assert "hunter2" not in str(result)
    assert "abc123" not in str(result)
