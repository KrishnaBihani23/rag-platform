"""Test group 2: origin matching.

This is the widget's entire security boundary. Anyone who can get a session
token can spend the tenant's quota and read their knowledge base through the
bot, and the only thing standing between an attacker and a token is this
comparison - so the negative cases matter more than the positive ones.
"""

from __future__ import annotations

import pytest

from app.modules.widget.origins import (
    AllowedOrigin,
    InvalidOrigin,
    is_origin_allowed,
    normalise_entries,
    normalise_entry,
    parse_request_origin,
)


def allow(*entries: str) -> list[AllowedOrigin]:
    return normalise_entries(list(entries))


# --- what a customer may type -------------------------------------------


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("example.com", "https://example.com"),
        ("  Example.COM  ", "https://example.com"),
        ("example.com.", "https://example.com"),
        ("https://example.com", "https://example.com"),
        ("https://example.com/", "https://example.com"),
        ("www.example.com", "https://www.example.com"),
        ("*.example.com", "https://*.example.com"),
        ("https://*.example.com", "https://*.example.com"),
        ("https://example.com:8443", "https://example.com:8443"),
        # The scheme's default port is dropped, so these are one entry.
        ("https://example.com:443", "https://example.com"),
        ("http://localhost:5173", "http://localhost:5173"),
        ("http://127.0.0.1:3000", "http://127.0.0.1:3000"),
        ("sub.example.co.in", "https://sub.example.co.in"),
    ],
)
def test_entries_are_normalised(raw: str, canonical: str) -> None:
    assert normalise_entry(raw).canonical == canonical


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "ftp://example.com",
        "javascript:alert(1)",
        "https://user:pass@example.com",
        "https://example.com/page",
        "https://example.com?a=1",
        "example",  # no domain ending
        "https://203.0.113.5",  # an IP is never a customer's website
        "*.localhost",
    ],
)
def test_bad_entries_are_refused_with_something_actionable(raw: str) -> None:
    with pytest.raises(InvalidOrigin) as caught:
        normalise_entry(raw)
    assert str(caught.value)


def test_http_is_refused_except_for_localhost() -> None:
    """A token sent over http can be read off the wire."""
    with pytest.raises(InvalidOrigin, match="https"):
        normalise_entry("http://example.com")
    assert normalise_entry("http://localhost:5173").scheme == "http"


def test_duplicates_collapse() -> None:
    entries = allow("example.com", "https://example.com", "https://example.com:443")
    assert len(entries) == 1


def test_the_list_is_capped() -> None:
    with pytest.raises(InvalidOrigin, match="At most"):
        normalise_entries([f"site{n}.example.com" for n in range(25)])


# --- the request header ---------------------------------------------------


@pytest.mark.parametrize(
    "header", [None, "", "null", "example.com", "https://a.com/p", "ftp://a.com"]
)
def test_an_unusable_origin_header_is_not_repaired(header: str | None) -> None:
    """A browser sends a complete origin. Anything else did not come from one
    doing a normal cross-origin request, so the answer is refuse, not repair."""
    assert parse_request_origin(header) is None


# --- matching: the cases a customer needs ----------------------------------


def test_an_exact_origin_matches() -> None:
    assert is_origin_allowed("https://example.com", allow("example.com"))


def test_www_and_apex_are_equivalent_in_both_directions() -> None:
    """Someone who types one means their site, and their site serves both."""
    assert is_origin_allowed("https://www.example.com", allow("example.com"))
    assert is_origin_allowed("https://example.com", allow("www.example.com"))


def test_an_explicit_wildcard_matches_one_label() -> None:
    entries = allow("*.example.com")
    assert is_origin_allowed("https://app.example.com", entries)
    assert is_origin_allowed("https://admissions.example.com", entries)


def test_a_wildcard_does_not_match_deeper_nesting_or_the_apex() -> None:
    """ "a.b.example.com" is a different site again, and the apex is not a
    subdomain of itself."""
    entries = allow("*.example.com")
    assert not is_origin_allowed("https://a.b.example.com", entries)
    assert not is_origin_allowed("https://example.com", entries)


def test_a_wildcard_is_never_implied() -> None:
    """On the shared hosting Indian institutes use constantly, a neighbouring
    subdomain is somebody else's site."""
    entries = allow("example.com")
    assert not is_origin_allowed("https://app.example.com", entries)
    assert not is_origin_allowed("https://anything.example.com", entries)


def test_the_port_must_match() -> None:
    assert is_origin_allowed("https://example.com:8443", allow("https://example.com:8443"))
    assert not is_origin_allowed("https://example.com:8443", allow("example.com"))
    assert not is_origin_allowed("https://example.com", allow("https://example.com:8443"))


def test_the_scheme_must_match() -> None:
    assert not is_origin_allowed("http://example.com", allow("example.com"))


def test_case_and_trailing_dots_do_not_defeat_matching() -> None:
    """A browser treats these as the same host, so this must too."""
    entries = allow("example.com")
    assert is_origin_allowed("HTTPS://EXAMPLE.COM", entries)
    assert is_origin_allowed("https://example.com.", entries)


# --- matching: the attacks -------------------------------------------------


@pytest.mark.parametrize(
    "attacker",
    [
        # Their host is a PREFIX of the attacker's: defeats `startswith`.
        "https://example.com.evil.com",
        "https://example.com.attacker.co",
        # Their host is a SUFFIX of the attacker's: defeats `endswith`, which is
        # the single most likely way to write this wrong.
        "https://evilexample.com",
        "https://notexample.com",
        "https://myexample.com",
        # Substring: defeats `in`.
        "https://evil-example.com-attack.net",
        # A different TLD entirely.
        "https://example.com.co",
        "https://example.org",
        # Hyphen and separator tricks.
        "https://example-com.evil.com",
        "https://wwwexample.com",
    ],
)
def test_lookalike_origins_are_refused(attacker: str) -> None:
    assert not is_origin_allowed(attacker, allow("example.com", "www.example.com"))


@pytest.mark.parametrize(
    "attacker",
    [
        "https://app.example.com.evil.com",
        "https://evil.com",
        "https://app.evilexample.com",
    ],
)
def test_lookalike_origins_are_refused_under_a_wildcard(attacker: str) -> None:
    assert not is_origin_allowed(attacker, allow("*.example.com"))


def test_a_missing_origin_is_refused() -> None:
    """A request with no Origin is not a browser doing a cross-origin POST, and
    the widget's token endpoint exists only for that."""
    assert not is_origin_allowed(None, allow("example.com"))
    assert not is_origin_allowed("", allow("example.com"))


def test_an_empty_allowlist_permits_nothing() -> None:
    """A bot nobody has configured a domain for is not embeddable anywhere."""
    assert not is_origin_allowed("https://example.com", [])


def test_the_matching_entry_is_returned_so_it_can_be_reflected() -> None:
    """CORS must echo the request's origin only when it is allowed, so the
    caller needs to know WHICH entry matched."""
    matched = is_origin_allowed("https://www.example.com", allow("example.com"))
    assert matched is not None
    assert matched.canonical == "https://example.com"
