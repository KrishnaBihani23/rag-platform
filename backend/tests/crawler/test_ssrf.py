"""Test group 1: SSRF. The most important tests in the project.

Everything here runs with CRAWLER_ALLOW_PRIVATE_HOSTS=false, which is the
production setting. A failure in this file means a customer can make our server
fetch something on our own network.
"""

from __future__ import annotations

import socket
from typing import Any

import pytest

from app.core.config import Settings, UnsafeConfiguration, assert_crawler_config, get_settings
from app.modules.ingestion.crawler.safe_fetch import (
    UnsafeUrl,
    is_public_address,
    validate_url,
)


@pytest.fixture(autouse=True)
def _production_ssrf_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exactly the production rules, whatever the surrounding test env relaxes.

    The crawler suite's conftest widens both of these so it can crawl a local
    server on an ephemeral port; this file is about what ships, so both go back to
    their defaults.
    """
    monkeypatch.setenv("CRAWLER_ALLOW_PRIVATE_HOSTS", "false")
    monkeypatch.setenv("CRAWLER_ALLOWED_PORTS", "80,443")
    get_settings.cache_clear()


def _fake_dns(mapping: dict[str, list[str]]) -> Any:
    """Resolves only the named hosts, delegating everything else to the real DNS.

    Delegation matters: a blanket patch also captures the test suite's own
    connections (Redis, Postgres), which then fail in teardown with a confusing
    error that has nothing to do with the test.
    """
    real = socket.getaddrinfo

    def resolver(host: str, *args: Any, **kwargs: Any) -> list[Any]:
        if host in mapping:
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0))
                for address in mapping[host]
            ]
        return real(host, *args, **kwargs)

    return resolver


# --- address classification ------------------------------------------------


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "127.1.2.3",
        "10.0.0.1",
        "172.16.5.4",
        "172.31.255.255",
        "192.168.1.1",
        "169.254.169.254",  # the cloud metadata endpoint
        "169.254.1.1",
        "100.64.0.1",  # carrier-grade NAT
        "100.127.255.255",
        "0.0.0.0",
        "0.1.2.3",  # 0.0.0.0/8 "this network"
        "224.0.0.1",  # multicast
        "240.0.0.1",  # reserved
        "255.255.255.255",
        "::1",
        "fc00::1",
        "fd12:3456::1",
        "fe80::1",
        "::",
        "::ffff:127.0.0.1",  # IPv4-mapped loopback
        "::ffff:10.0.0.1",
        "2002:7f00:1::",  # 6to4 wrapping 127.0.0.1
    ],
)
def test_private_addresses_are_not_public(address: str) -> None:
    assert is_public_address(address) is False, f"{address} must be rejected"


@pytest.mark.parametrize("address", ["93.184.216.34", "8.8.8.8", "2606:2800:220:1::1", "1.1.1.1"])
def test_public_addresses_are_public(address: str) -> None:
    assert is_public_address(address) is True


# --- URL shape ----------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/x",
        "gopher://example.com:70/_test",
        "dict://example.com:11211/",
        "jar:http://example.com!/",
        "//example.com/no-scheme",
        "data:text/html,<h1>hi</h1>",
    ],
)
def test_non_http_schemes_are_rejected(url: str) -> None:
    with pytest.raises(UnsafeUrl) as caught:
        validate_url(url)
    assert caught.value.reason in {"scheme_not_allowed", "invalid_url"}


@pytest.mark.parametrize(
    "url",
    [
        "http://user:pass@example.com/",
        "https://admin:secret@example.com/path",
        "http://user@example.com/",
        # The classic parser-confusion payload: naive code reads the host as
        # example.com, the browser (and we) read it as 127.0.0.1.
        "http://example.com@127.0.0.1/",
    ],
)
def test_urls_with_credentials_are_rejected(url: str) -> None:
    with pytest.raises(UnsafeUrl) as caught:
        validate_url(url)
    assert caught.value.reason in {"credentials_in_url", "private_address", "internal_host"}


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:8080/",
        "https://example.com:22/",
        "http://example.com:5432/",
        "https://example.com:6379/",
    ],
)
def test_non_standard_ports_are_rejected(url: str) -> None:
    with pytest.raises(UnsafeUrl) as caught:
        validate_url(url)
    assert caught.value.reason == "port_not_allowed"


# --- hosts ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://127.0.0.1:80/admin",
        "http://localhost/",
        "http://localhost:80/",
        "http://10.0.0.5/",
        "http://172.16.0.1/",
        "http://192.168.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/",
        "http://0.0.0.0/",
        "http://[::1]/",
        "http://[fc00::1]/",
        "http://[::ffff:127.0.0.1]/",
    ],
)
def test_private_hosts_are_rejected(url: str) -> None:
    with pytest.raises(UnsafeUrl) as caught:
        validate_url(url)
    assert caught.value.reason in {"private_address", "internal_host"}


@pytest.mark.parametrize(
    "url",
    [
        "http://2130706433/",  # decimal 127.0.0.1
        "http://0x7f000001/",  # hex
        "http://0177.0.0.1/",  # octal first octet
        "http://3232235521/",  # decimal 192.168.0.1
        "http://2852039166/",  # decimal 169.254.169.254
    ],
)
def test_numeric_host_forms_are_rejected(url: str) -> None:
    """These bypass any check that matches on the string "127.0.0.1"."""
    with pytest.raises(UnsafeUrl) as caught:
        validate_url(url)
    assert caught.value.reason == "private_address", caught.value.reason


@pytest.mark.parametrize("host", ["postgres", "redis", "api", "worker", "worker-crawl"])
def test_docker_service_names_are_rejected(host: str) -> None:
    with pytest.raises(UnsafeUrl) as caught:
        validate_url(f"http://{host}/")
    assert caught.value.reason == "internal_host"


def test_a_hostname_that_resolves_to_a_private_ip_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real attack: a public, innocuous-looking name under the attacker's
    control, whose DNS answers with an internal address."""

    monkeypatch.setattr(socket, "getaddrinfo", _fake_dns({"evil.example.com": ["10.1.2.3"]}))

    with pytest.raises(UnsafeUrl) as caught:
        validate_url("http://evil.example.com/")
    assert caught.value.reason == "private_address"
    # The message must not leak the internal address back to the caller.
    assert "10.1.2.3" not in caught.value.message


def test_a_host_resolving_to_both_public_and_private_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checking only the first address would pass this. One private answer among
    several is an attack, not a coincidence."""

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        _fake_dns({"mixed.example.com": ["93.184.216.34", "127.0.0.1"]}),
    )

    with pytest.raises(UnsafeUrl) as caught:
        validate_url("http://mixed.example.com/")
    assert caught.value.reason == "private_address"


def test_a_public_host_is_accepted_and_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", _fake_dns({"example.com": ["93.184.216.34"]}))

    target = validate_url("https://example.com/courses?a=1")

    assert target.host == "example.com"
    assert target.ip == "93.184.216.34"
    assert target.port == 443
    # The request goes to the ADDRESS we validated, not to a second DNS lookup.
    assert target.pinned_url == "https://93.184.216.34:443/courses?a=1"


def test_an_unresolvable_host_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = socket.getaddrinfo

    def resolver(host: str, *args: Any, **kwargs: Any) -> list[Any]:
        if host == "does-not-exist.invalid":
            raise socket.gaierror("nope")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolver)

    with pytest.raises(UnsafeUrl) as caught:
        validate_url("http://does-not-exist.invalid/")
    # A resolver failure is classified now: a name that does not exist is
    # permanent, anything else is a moment worth retrying. This test's resolver
    # raises a bare gaierror with no errno, which is the "we do not know" case -
    # and "we do not know" has to mean transient, because marking a live host
    # permanently dead is the expensive mistake.
    assert caught.value.reason == "dns_unavailable"


# --- the kill switch ---------------------------------------------------------------


@pytest.mark.parametrize("env", ["production", "prod", "staging", "PRODUCTION"])
def test_startup_refuses_private_hosts_in_production(env: str) -> None:
    settings = Settings(  # type: ignore[call-arg]
        ENV=env,
        DATABASE_URL="postgresql+psycopg://u:p@h/db",
        MIGRATION_DATABASE_URL="postgresql+psycopg://u:p@h/db",
        REDIS_URL="redis://h:6379/0",
        CRAWLER_ALLOW_PRIVATE_HOSTS=True,
    )
    with pytest.raises(UnsafeConfiguration) as caught:
        assert_crawler_config(settings)
    assert "CRAWLER_ALLOW_PRIVATE_HOSTS" in str(caught.value)


def test_startup_allows_private_hosts_in_a_test_environment() -> None:
    settings = Settings(  # type: ignore[call-arg]
        ENV="test",
        DATABASE_URL="postgresql+psycopg://u:p@h/db",
        MIGRATION_DATABASE_URL="postgresql+psycopg://u:p@h/db",
        REDIS_URL="redis://h:6379/0",
        CRAWLER_ALLOW_PRIVATE_HOSTS=True,
    )
    assert_crawler_config(settings)  # must not raise


def test_production_with_the_guard_on_is_fine() -> None:
    settings = Settings(  # type: ignore[call-arg]
        ENV="production",
        DATABASE_URL="postgresql+psycopg://u:p@h/db",
        MIGRATION_DATABASE_URL="postgresql+psycopg://u:p@h/db",
        REDIS_URL="redis://h:6379/0",
        CRAWLER_ALLOW_PRIVATE_HOSTS=False,
        # Set explicitly, not left to the environment: Settings reads .env, and a
        # developer with CRAWLER_PRIVATE_HOST_ALLOWLIST set locally (to crawl the
        # demo site) would otherwise fail this test for the right reason in the
        # wrong place. This case is about the blunt flag.
        CRAWLER_PRIVATE_HOST_ALLOWLIST="",
    )
    assert_crawler_config(settings)
