"""The narrow private-host allowlist, and the holes it must NOT open.

CRAWLER_PRIVATE_HOST_ALLOWLIST lets one named hostname resolve to a private
address so that a bundled demo site on a container network can be crawled. The
blunt alternative, CRAWLER_ALLOW_PRIVATE_HOSTS, disables the SSRF guard for every
URL a customer can submit - which turns the crawler into an internal port
scanner.

The tests that matter here are the negative ones. An exception is only as narrow
as its edges, and the edges are: another private host, a redirect off the
allowlisted host, a sub-request made by the page, and production.
"""

from __future__ import annotations

import pytest

from app.core.config import Settings, UnsafeConfiguration, assert_crawler_config, get_settings
from app.modules.ingestion.crawler.safe_fetch import UnsafeUrl, validate_url

# The cloud metadata endpoint: the single address this whole guard exists for.
METADATA = "http://169.254.169.254/latest/meta-data/"


def _settings(**overrides: object) -> Settings:
    """A settings object with the allowlist configured, without touching the env."""
    base = get_settings()
    return base.model_copy(
        update={
            "env": "development",
            "crawler_allow_private_hosts": False,
            "crawler_private_host_allowlist": "demo-site",
            **overrides,
        }
    )


@pytest.fixture(autouse=True)
def _resolve_demo_site(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolves the test hostnames without needing real DNS.

    demo-site and other-private both resolve to private addresses; only the
    allowlist decides which may be crawled, which is exactly what is under test.
    """
    import app.modules.ingestion.crawler.safe_fetch as safe_fetch

    def fake_resolve(host: str) -> list[str]:
        mapping = {
            "demo-site": ["172.18.0.9"],
            "other-private": ["172.18.0.10"],
            "public-site": ["93.184.216.34"],
        }
        if host in mapping:
            return mapping[host]
        raise UnsafeUrl("dns_failed", f"could not resolve {host}")

    monkeypatch.setattr(safe_fetch, "resolve_host", fake_resolve)


# --- the exception works ------------------------------------------------------


def test_an_allowlisted_host_may_resolve_privately_in_development() -> None:
    target = validate_url("http://demo-site/index.html", _settings(), allow_private_host=True)
    assert target.host == "demo-site"
    assert target.ip == "172.18.0.9"
    # The connection is still pinned to the resolved address, exactly as for a
    # public host - the exception relaxes classification, not the pinning.
    assert "172.18.0.9" in target.pinned_url


def test_the_exception_is_not_granted_unless_the_caller_asks_for_it() -> None:
    """A caller that does not opt in gets the full rules, which is what keeps
    Playwright sub-requests and off-host redirects strict."""
    with pytest.raises(UnsafeUrl) as caught:
        validate_url("http://demo-site/index.html", _settings())
    assert caught.value.reason == "private_address"


def test_an_empty_allowlist_grants_nothing_even_when_asked() -> None:
    with pytest.raises(UnsafeUrl) as caught:
        validate_url(
            "http://demo-site/index.html",
            _settings(crawler_private_host_allowlist=""),
            allow_private_host=True,
        )
    assert caught.value.reason == "private_address"


def test_the_allowlist_is_matched_case_and_dot_insensitively() -> None:
    """A host is normalised before comparison, so "Demo-Site." is the same entry."""
    target = validate_url(
        "http://Demo-Site./index.html",
        _settings(crawler_private_host_allowlist="DEMO-SITE"),
        allow_private_host=True,
    )
    assert target.host == "demo-site"


# --- the edges it must not open -------------------------------------------------


def test_a_different_private_host_is_still_rejected() -> None:
    """The exception names one host. Another private host is not covered by it,
    even for a caller that asked."""
    with pytest.raises(UnsafeUrl) as caught:
        validate_url("http://other-private/secrets", _settings(), allow_private_host=True)
    assert caught.value.reason == "private_address"


def test_the_metadata_endpoint_is_still_rejected() -> None:
    """Asked for or not, allowlisted or not."""
    for asked in (False, True):
        with pytest.raises(UnsafeUrl) as caught:
            validate_url(METADATA, _settings(), allow_private_host=asked)
        assert caught.value.reason == "private_address"


def test_an_allowlisted_metadata_ip_is_still_rejected() -> None:
    """Even naming the metadata address in the allowlist does not help, because
    169.254.169.254 is an IP literal and never reaches the hostname branch."""
    with pytest.raises(UnsafeUrl) as caught:
        validate_url(
            METADATA,
            _settings(crawler_private_host_allowlist="169.254.169.254"),
            allow_private_host=True,
        )
    assert caught.value.reason == "private_address"


def test_an_internal_service_name_is_still_rejected() -> None:
    with pytest.raises(UnsafeUrl) as caught:
        validate_url("http://postgres:5432/", _settings(), allow_private_host=True)
    # Caught on the port before the host even matters, which is the right order.
    assert caught.value.reason in {"port_not_allowed", "internal_host"}


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("file:///etc/passwd", "scheme_not_allowed"),
        ("http://user:pass@demo-site/", "credentials_in_url"),
        # Port 22, not 9200: the crawler suite widens CRAWLER_ALLOWED_PORTS to
        # 1024-65535 so its local test server can bind an ephemeral port, and
        # SSH is the more pointed example anyway.
        ("http://demo-site:22/", "port_not_allowed"),
    ],
)
def test_the_exception_does_not_relax_scheme_credentials_or_port(url: str, reason: str) -> None:
    """Only the private-address and internal-hostname checks are relaxed."""
    with pytest.raises(UnsafeUrl) as caught:
        validate_url(url, _settings(), allow_private_host=True)
    assert caught.value.reason == reason


# --- redirects ------------------------------------------------------------------


@pytest.mark.db
async def test_a_redirect_from_the_allowlisted_host_to_metadata_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The case this exception would be dangerous for.

    fetch() withdraws the exception on any hop that leaves the original host, so
    a demo-site page that 302s to 169.254.169.254 is blocked at the second hop.
    """
    import httpx

    from app.modules.ingestion.crawler.safe_fetch import FetchError, fetch

    config = _settings()
    hops: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hops.append(str(request.url))
        # The first hop is the pinned demo-site address; redirect it at the
        # metadata endpoint.
        if "172.18.0.9" in str(request.url):
            return httpx.Response(302, headers={"location": METADATA})
        return httpx.Response(200, text="should never be reached")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises((FetchError, UnsafeUrl)) as caught:
            await fetch(
                client,
                "http://demo-site/redirect-to-metadata",
                settings=config,
                allow_private_host=True,
            )
    finally:
        await client.aclose()

    reason = getattr(caught.value, "reason", "")
    assert reason == "private_address", reason
    # The metadata endpoint was never actually requested.
    assert not any("169.254.169.254" in hop for hop in hops)


@pytest.mark.db
async def test_a_redirect_that_stays_on_the_allowlisted_host_is_followed() -> None:
    """Otherwise a site that redirects /page to /page/ would be uncrawlable."""
    import httpx

    from app.modules.ingestion.crawler.safe_fetch import fetch

    config = _settings()
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/page":
            return httpx.Response(302, headers={"location": "http://demo-site/page/"})
        return httpx.Response(
            200, text="<html><body>arrived</body></html>", headers={"content-type": "text/html"}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await fetch(
            client, "http://demo-site/page", settings=config, allow_private_host=True
        )
    finally:
        await client.aclose()

    assert result.status_code == 200
    assert b"arrived" in result.content
    assert seen == ["/page", "/page/"]


# --- the production kill switch ----------------------------------------------------


@pytest.mark.parametrize("env", ["production", "prod", "staging", "PRODUCTION", " Prod "])
def test_a_non_empty_allowlist_refuses_to_start_in_production(env: str) -> None:
    """Same kill switch as the blunt flag. A hostname that resolves privately in
    production is an internal service, and the crawler must not reach it."""
    with pytest.raises(UnsafeConfiguration) as caught:
        assert_crawler_config(_settings(env=env))
    assert "CRAWLER_PRIVATE_HOST_ALLOWLIST" in str(caught.value)


@pytest.mark.parametrize("env", ["development", "dev", "test", "local"])
def test_the_allowlist_is_permitted_outside_production(env: str) -> None:
    # Returns None; the assertion is that it does not raise.
    assert_crawler_config(_settings(env=env))


def test_an_empty_allowlist_starts_in_production() -> None:
    """The default must not block a deploy."""
    assert_crawler_config(_settings(env="production", crawler_private_host_allowlist=""))


def test_the_blunt_flag_is_still_refused_in_production() -> None:
    with pytest.raises(UnsafeConfiguration) as caught:
        assert_crawler_config(_settings(env="production", crawler_allow_private_hosts=True))
    assert "CRAWLER_ALLOW_PRIVATE_HOSTS" in str(caught.value)


# --- the reranker build arg ------------------------------------------------


def test_an_onnx_reranker_without_the_model_in_the_image_refuses_to_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Day 14 made RERANKER=noop the default and the model an opt-in build arg.

    Without this check the first question of a fresh process would try to fetch
    88 MB from huggingface.co - on a visitor's first question, or not at all if
    the network is closed. Failing at boot with a message naming the build arg is
    something someone can act on.
    """
    from app.core.config import RERANKER_MARKER, assert_reranker_config

    monkeypatch.setattr("os.path.exists", lambda path: path != RERANKER_MARKER)

    for name in ("onnx", "cross-encoder", "CROSS_ENCODER"):
        with pytest.raises(UnsafeConfiguration) as caught:
            assert_reranker_config(_settings(reranker=name))
        assert "INCLUDE_RERANKER=true" in str(caught.value)
        assert "RERANKER=noop" in str(caught.value)


def test_the_noop_reranker_needs_no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import RERANKER_MARKER, assert_reranker_config

    monkeypatch.setattr("os.path.exists", lambda path: path != RERANKER_MARKER)
    assert_reranker_config(_settings(reranker="noop"))


def test_an_onnx_reranker_starts_when_the_model_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import RERANKER_MARKER, assert_reranker_config

    monkeypatch.setattr("os.path.exists", lambda path: path == RERANKER_MARKER)
    assert_reranker_config(_settings(reranker="onnx"))
