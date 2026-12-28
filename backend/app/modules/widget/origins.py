"""Deciding whether a web page is allowed to embed a given bot.

This is the whole security boundary of the widget. A session token is issued on
the strength of an `Origin` header, and anybody who can get a token can spend the
tenant's message quota and read their knowledge base through the bot. So the
matching has to be strict in the one direction that matters: a host that is not
the customer's must never match, however much it looks like theirs.

The attacks this is written against are all suffix and prefix confusion:

    allowed: example.com
    attacker: example.com.evil.com   - theirs is a PREFIX of the attacker's host
    attacker: evilexample.com        - theirs is a SUFFIX of the attacker's host
    attacker: notexample.com
    attacker: example.com.           - trailing dot, same host to a browser
    attacker: EXAMPLE.COM            - case

Matching on `endswith` or `in` fails every one of those, which is why comparison
is on an exact, normalised host, and the only inexactness permitted is the two
cases a customer actually needs:

* www/apex equivalence. Someone who types "example.com" means their site, and
  their site serves both "example.com" and "www.example.com". Requiring both
  entries would produce a support ticket a week and teach people to paste
  wildcards instead.
* An EXPLICIT wildcard, "*.example.com", matching one label deep. Never implied:
  entering "example.com" must not silently permit "anything.example.com",
  because on shared hosting - which Indian institutes use constantly - a
  neighbouring subdomain is somebody else's site.

http is rejected except for localhost, because a token sent over http can be read
off the wire, and the only legitimate http origin is a developer's own machine.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

# Hosts that may be served over plain http. A developer's own machine, and
# nothing else: everything here resolves to the loopback interface.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})

# A hostname label: letters, digits and hyphens, not starting or ending with one.
_LABEL = r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"
_HOSTNAME_RE = re.compile(rf"^{_LABEL}(?:\.{_LABEL})*$")

MAX_ALLOWED_DOMAINS = 20


class InvalidOrigin(ValueError):
    """An entry a customer typed that cannot be stored as an allowed origin."""


@dataclass(frozen=True)
class AllowedOrigin:
    """One normalised entry from a bot's allowed_domains."""

    scheme: str
    host: str
    port: int | None
    # True only when the customer explicitly typed "*.example.com".
    wildcard: bool = False

    @property
    def canonical(self) -> str:
        """How it is stored and shown back to the customer."""
        host = f"*.{self.host}" if self.wildcard else self.host
        if self.port is None:
            return f"{self.scheme}://{host}"
        return f"{self.scheme}://{host}:{self.port}"

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.canonical


def _default_port(scheme: str) -> int:
    return 443 if scheme == "https" else 80


def _strip_www(host: str) -> str:
    return host[4:] if host.startswith("www.") else host


def normalise_entry(raw: str) -> AllowedOrigin:
    """Parses what a customer typed into a storable origin.

    Accepts "example.com", "https://example.com", "https://example.com:8443",
    "*.example.com" and "http://localhost:5173". Rejects paths, query strings,
    credentials, IP literals other than loopback, and anything that is not a
    hostname - all of which are either a mistake or an attempt to widen the rule.
    """
    text = (raw or "").strip().lower()
    if not text:
        raise InvalidOrigin("Enter a web address, for example www.yourinstitute.com")

    wildcard = False
    # The wildcard is stripped before parsing, so "*.example.com" without a
    # scheme still works - which is how people will type it.
    if text.startswith("*."):
        wildcard = True
        text = text[2:]
    elif "://" in text and text.split("://", 1)[1].startswith("*."):
        scheme, rest = text.split("://", 1)
        wildcard = True
        text = f"{scheme}://{rest[2:]}"

    if "://" not in text:
        # Bare host: assume https, which is what a real site serves.
        text = f"https://{text}"

    parts = urlsplit(text)
    scheme = parts.scheme
    if scheme not in {"http", "https"}:
        raise InvalidOrigin(f"{raw!r} must start with https:// (or http:// for localhost)")
    if parts.username or parts.password:
        raise InvalidOrigin("A web address with a username or password is not allowed")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise InvalidOrigin(
            f"Enter just the address, without a page or query - for example "
            f"https://{parts.hostname or 'www.yourinstitute.com'}"
        )

    host = (parts.hostname or "").rstrip(".")
    if not host:
        raise InvalidOrigin(f"{raw!r} has no web address in it")

    try:
        port = parts.port
    except ValueError as exc:
        raise InvalidOrigin(f"{raw!r} has an invalid port") from exc

    is_local = host in LOCAL_HOSTS
    if not is_local:
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            # An IP literal is never a customer's website, and allowing one would
            # let a token be issued to anything on that address.
            raise InvalidOrigin(
                f"{raw!r} is an IP address. Enter the domain name your website uses."
            )
        if not _HOSTNAME_RE.match(host):
            raise InvalidOrigin(f"{raw!r} is not a valid web address")
        if "." not in host:
            raise InvalidOrigin(f"{raw!r} is missing a domain ending, for example .com or .edu.in")

    if scheme == "http" and not is_local:
        raise InvalidOrigin(
            f"{raw!r} must use https. A visitor's session would otherwise be "
            f"readable on the network."
        )

    if wildcard and is_local:
        raise InvalidOrigin("A wildcard is not allowed for localhost")

    # The port is kept only when it is not the scheme's default, so
    # "https://example.com" and "https://example.com:443" are one entry.
    explicit_port = port if port is not None and port != _default_port(scheme) else None
    return AllowedOrigin(scheme=scheme, host=host, port=explicit_port, wildcard=wildcard)


def normalise_entries(raws: list[str]) -> list[AllowedOrigin]:
    """Normalises a whole list, de-duplicated, order preserved."""
    if len(raws) > MAX_ALLOWED_DOMAINS:
        raise InvalidOrigin(f"At most {MAX_ALLOWED_DOMAINS} addresses can be added")
    seen: set[str] = set()
    out: list[AllowedOrigin] = []
    for raw in raws:
        entry = normalise_entry(raw)
        if entry.canonical in seen:
            continue
        seen.add(entry.canonical)
        out.append(entry)
    return out


def parse_request_origin(header: str | None) -> AllowedOrigin | None:
    """Parses the browser's `Origin` header. None when it is absent or unusable.

    Deliberately NOT the same function as normalise_entry: this one must never
    guess. A browser sends a complete origin, so a bare host, a path or a missing
    scheme means the header did not come from a browser doing a normal
    cross-origin request, and the right answer is to refuse rather than to repair.
    """
    text = (header or "").strip()
    if not text or text == "null":
        return None
    if "://" not in text:
        return None

    parts = urlsplit(text.lower())
    if parts.scheme not in {"http", "https"}:
        return None
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return None
    host = (parts.hostname or "").rstrip(".")
    if not host:
        return None
    try:
        port = parts.port
    except ValueError:
        return None

    explicit_port = port if port is not None and port != _default_port(parts.scheme) else None
    return AllowedOrigin(scheme=parts.scheme, host=host, port=explicit_port)


def origin_matches(request_origin: AllowedOrigin, allowed: AllowedOrigin) -> bool:
    """Whether one allowed entry permits this request origin."""
    if request_origin.scheme != allowed.scheme:
        return False
    if request_origin.port != allowed.port:
        return False

    if allowed.wildcard:
        # One label deep, and the apex itself does not match: "*.example.com"
        # permits "app.example.com", not "example.com" and not
        # "a.b.example.com". Deeper nesting is a different site again.
        suffix = f".{allowed.host}"
        if not request_origin.host.endswith(suffix):
            return False
        label = request_origin.host[: -len(suffix)]
        return bool(label) and "." not in label

    # The exact host, or its www/apex twin. Compared on the whole normalised
    # host - never endswith, which is what lets "example.com.evil.com" through.
    return _strip_www(request_origin.host) == _strip_www(allowed.host)


def is_origin_allowed(header: str | None, allowed: list[AllowedOrigin]) -> AllowedOrigin | None:
    """The matching entry, or None. None means refuse."""
    request_origin = parse_request_origin(header)
    if request_origin is None:
        return None
    for entry in allowed:
        if origin_matches(request_origin, entry):
            return entry
    return None
