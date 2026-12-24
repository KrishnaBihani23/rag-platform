"""Password hashing: argon2id, the current OWASP recommendation for new systems."""

from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

MIN_PASSWORD_LENGTH = 10

_hasher = PasswordHasher()

# Hashed on an unknown email so login spends roughly the same time whether or not
# the account exists - otherwise response latency alone enumerates valid users.
_DUMMY_HASH = _hasher.hash("timing-equalizer-not-a-real-password")


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str | None) -> bool:
    """False (never an exception) for a wrong password, a user with no password
    set, or a malformed stored hash."""
    if password_hash is None:
        return False
    try:
        return _hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def consume_dummy_verification() -> None:
    """Burns one argon2 verification against a throwaway hash, for the
    unknown-email branch of login."""
    verify_password("timing-equalizer-not-a-real-password", _DUMMY_HASH)
