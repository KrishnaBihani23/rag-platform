"""structlog configuration: JSON logs, with request_id bound automatically
when a log happens inside a request (see middleware.py)."""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog
from structlog.typing import EventDict, WrappedLogger

REDACTED = "[redacted]"

# Substring match, lowercased: `password`, `new_password` and `password_confirm`
# all redact. Anything whose name suggests a credential never reaches a log sink,
# no matter which call site passed it.
_SENSITIVE_KEY_PARTS = (
    "password",
    "token",
    "cookie",
    "authorization",
    "secret",
    "api_key",
    "apikey",
    "session_token",
)


def _is_sensitive(key: str) -> bool:
    lowered = key.lower()
    return any(part in lowered for part in _SENSITIVE_KEY_PARTS)


def redact_sensitive(_logger: WrappedLogger, _method_name: str, event_dict: EventDict) -> EventDict:
    """Replaces the value of any credential-ish key with a placeholder, recursing
    into nested dicts and lists of dicts.

    Defence in depth, not a licence to log secrets: the rule is still never to
    pass them in. This exists because one careless `logger.info("login",
    **payload)` should not put a password in a log aggregator forever.
    """

    def _scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: (REDACTED if _is_sensitive(str(key)) else _scrub(inner))
                for key, inner in value.items()
            }
        if isinstance(value, list | tuple):
            scrubbed = [_scrub(item) for item in value]
            return type(value)(scrubbed) if isinstance(value, tuple) else scrubbed
        return value

    for key in list(event_dict.keys()):
        if _is_sensitive(key):
            event_dict[key] = REDACTED
        else:
            event_dict[key] = _scrub(event_dict[key])
    return event_dict


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog + stdlib logging to emit one-JSON-object-per-line logs."""
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=log_level)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            redact_sensitive,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping().get(log_level.upper(), logging.INFO)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = "") -> structlog.BoundLogger:
    return structlog.get_logger(name)  # type: ignore[no-any-return]
