"""Mail sending behind a narrow interface.

Only the console backend exists today: it logs the verification link instead of
sending anything, so local development needs no SMTP credentials and no outbound
network. A real provider (SES/Postmark/Resend) becomes another MailSender later
without touching any caller.
"""

from __future__ import annotations

from typing import Protocol
from urllib.parse import quote

import structlog

logger = structlog.get_logger(__name__)


class MailSender(Protocol):
    async def send_verification_email(self, *, to_email: str, verification_url: str) -> None: ...


class ConsoleMailSender:
    """Dev backend: writes the link to the structured log.

    The verification URL contains a single-use token, so this is also the reason
    the log redaction processor exists - the URL is logged under `verification_url`
    on purpose (that is the whole feature in dev), but anything passed as
    `token=` would be redacted.
    """

    async def send_verification_email(self, *, to_email: str, verification_url: str) -> None:
        logger.info(
            "email_verification_link",
            backend="console",
            to_email=to_email,
            verification_url=verification_url,
        )


def build_verification_url(dashboard_origin: str, token: str) -> str:
    return f"{dashboard_origin.rstrip('/')}/verify-email?token={quote(token)}"


_sender: MailSender = ConsoleMailSender()


def get_mail_sender() -> MailSender:
    return _sender
