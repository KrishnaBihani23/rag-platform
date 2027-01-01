"""The ONE place the crawler is allowed to touch the network.

Our server fetches URLs typed in by customers. Without care that is a
server-side request forgery engine: paste `http://169.254.169.254/latest/meta-data/`
into the website box and we would dutifully fetch the cloud metadata endpoint -
with our own credentials, from inside our own network - and then helpfully index
the result into a chatbot the customer can query. The same applies to
`http://postgres:5432`, `http://10.0.0.5/admin`, and anything else our network
can route but the public internet cannot.

So every single request - robots.txt, sitemaps, pages, linked PDFs, and the
browser's own sub-requests - goes through this module. No library is allowed to
fetch on its own behalf; that is why the sitemap code takes bytes rather than a
URL, and why the Playwright integration installs a route handler instead of
trusting the browser.

Four defences, in order:

1. SHAPE. http/https only. No credentials in the URL (`user:pass@host` is how you
   smuggle a host past a naive parser). Only ports on the allowlist.

2. RESOLUTION. We resolve the hostname ourselves and reject if ANY returned
   address is private, loopback, link-local, multicast, reserved, unspecified or
   carrier-grade NAT - v4 and v6, including IPv4-mapped v6 and the numeric host
   forms (`http://2130706433`, `http://0x7f000001`) that bypass string matching.
   "Any" rather than "the first" matters: a host that resolves to one public and
   one private address is an attack, not a coincidence.

3. PINNING. We then connect to the address we validated, not to whatever DNS says
   at connect time. Otherwise a TOCTOU window remains: an attacker's DNS can
   answer `93.184.216.34` for our check and `127.0.0.1` for the real request. The
   request goes to the IP, with the original hostname kept in the Host header and
   in the TLS SNI, so virtual hosting and certificate validation still work.

4. REDIRECTS. Followed manually, one hop at a time, re-validating every hop. A
   library that follows redirects internally does so without any of the above -
   which makes "a public URL that redirects to 127.0.0.1" the classic bypass.

Read-side limits (body size, content type, timeouts) are enforced here too, since
a 2 GB "HTML page" is a denial of service whether or not it is an SSRF.
"""

from __future__ import annotations

import contextlib
import ipaddress
import re
import socket
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import httpx
import structlog

from app.core.config import Settings, get_settings

logger = structlog.get_logger(__name__)

ALLOWED_SCHEMES: Final[frozenset[str]] = frozenset({"http", "https"})

# Decides whether a redirect target is still the same site. Injected so this
# module holds no crawl-scope logic; its only job is safety.
SameSiteCheck = Callable[[str], bool]

# Hostnames that are ours. They resolve to private addresses anyway and would be
# caught at step 2, but naming them gives a precise reason in the logs instead of
# a generic "private address", and keeps working if someone ever puts a service on
# a public address.
INTERNAL_HOSTNAMES: Final[frozenset[str]] = frozenset(
    {
        "postgres",
        "redis",
        "api",
        "worker",
        "worker-test",
        "worker-crawl",
        "frontend",
        "localhost",
        "localhost.localdomain",
        "host.docker.internal",
        "gateway.docker.internal",
        "metadata",
        "metadata.google.internal",
        "instance-data",
    }
)

# Carrier-grade NAT. `ipaddress` does not treat it as private, but it is not
# reachable from the public internet and is used for internal infrastructure.
_CGNAT_V4: Final = ipaddress.ip_network("100.64.0.0/10")
# 0.0.0.0/8 is "this network"; is_unspecified only covers the single address.
_THIS_NETWORK_V4: Final = ipaddress.ip_network("0.0.0.0/8")

# A bare number (decimal, octal or hex) is a valid IPv4 address to the resolver:
# http://2130706433/ and http://0x7f000001/ are both 127.0.0.1.
_NUMERIC_HOST_RE: Final = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)$")

DEFAULT_PORTS: Final[dict[str, int]] = {"http": 80, "https": 443}


class UnsafeUrl(Exception):
    """A URL that must not be fetched. `reason` is recorded on the crawl page."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(f"{reason}: {message}")
        self.reason = reason
        self.message = message


class FetchError(Exception):
    """A request that failed for a non-security reason (timeout, too large, ...)."""

    def __init__(self, reason: str, message: str, status_code: int | None = None) -> None:
        super().__init__(f"{reason}: {message}")
        self.reason = reason
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedTarget:
    """A URL that passed validation, together with the address to connect to."""

    url: str
    scheme: str
    host: str
    port: int
    ip: str

    @property
    def pinned_url(self) -> str:
        """The URL rewritten to the validated IP, so the connection cannot be
        redirected by a second DNS answer. The hostname travels in the Host header
        and the TLS SNI instead."""
        parts = urlsplit(self.url)
        literal = f"[{self.ip}]" if ":" in self.ip else self.ip
        return urlunsplit(
            (parts.scheme, f"{literal}:{self.port}", parts.path or "/", parts.query, "")
        )


@dataclass(frozen=True)
class FetchResult:
    url: str
    status_code: int
    headers: dict[str, str]
    content: bytes
    content_type: str
    truncated: bool = False
    fetch_method: str = "http"
    redirect_chain: list[str] = field(default_factory=list)

    @property
    def etag(self) -> str | None:
        return self.headers.get("etag")

    @property
    def last_modified(self) -> str | None:
        return self.headers.get("last-modified")


# --- address classification ---------------------------------------------------


IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def _unwrap_ipv6(address: ipaddress.IPv6Address) -> IPAddress:
    """IPv6 addresses that embed an IPv4 address must be judged on the v4 inside.

    ::ffff:127.0.0.1 is loopback written in v6; so is a 6to4 or Teredo wrapper
    around a private v4 address.
    """
    for embedded in (address.ipv4_mapped, address.sixtofour, address.teredo):
        if embedded is None:
            continue
        if isinstance(embedded, tuple):
            # sixtofour/teredo return a tuple; the embedded v4 address is what
            # decides whether this is reachable.
            return embedded[1]
        return embedded
    return address


def is_public_address(raw: str) -> bool:
    """True only for an address reachable from, and belonging to, the public net."""
    try:
        address: IPAddress = ipaddress.ip_address(raw)
    except ValueError:
        return False

    if isinstance(address, ipaddress.IPv6Address):
        address = _unwrap_ipv6(address)

    if (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    ):
        return False

    # Neither range is "private" to the ipaddress module, but neither is
    # reachable from the public internet either.
    return not (
        isinstance(address, ipaddress.IPv4Address)
        and (address in _CGNAT_V4 or address in _THIS_NETWORK_V4)
    )


def _coerce_numeric_host(host: str) -> str | None:
    """Turns a numeric host into dotted-quad form, or None if it is not numeric.

    getaddrinfo accepts these forms on some platforms and not others, so they are
    normalised here rather than left to the resolver.
    """
    if not _NUMERIC_HOST_RE.match(host):
        return None
    try:
        value = int(host, 0) if host.lower().startswith("0x") or host.startswith("0") else int(host)
    except ValueError:
        return None
    if not 0 <= value <= 0xFFFFFFFF:
        return None
    return str(ipaddress.IPv4Address(value))


# A resolver failure is not one thing. EAI_NONAME / EAI_NODATA mean the name does
# not exist, which will be just as true on the third attempt. Everything else -
# SERVFAIL, a timeout talking to the resolver, a temporary network outage - is
# worth retrying, and was not being retried: a laptop waking from sleep marked 22
# pages of a real crawl as permanently failed, including cdnjs.cloudflare.com and
# google.com. Those hosts plainly exist.
_PERMANENT_DNS_ERRNOS: Final[frozenset[int]] = frozenset(
    value
    for value in (
        getattr(socket, "EAI_NONAME", None),
        getattr(socket, "EAI_NODATA", None),
        # Windows reports a missing name as WSAHOST_NOT_FOUND (11001).
        11001,
    )
    if isinstance(value, int)
)

DNS_PERMANENT_REASON: Final[str] = "dns_nxdomain"
DNS_TRANSIENT_REASON: Final[str] = "dns_unavailable"

# One crawl resolves the same handful of hosts hundreds of times: every page of
# the site, plus every sub-request Chromium's route handler screens. A ContextVar
# rather than a global dict so the cache lives exactly as long as one crawl and
# two concurrent crawls cannot see each other's answers; the crawl's tasks inherit
# it, Playwright's route handler included.
_dns_cache: ContextVar[dict[str, list[str] | UnsafeUrl] | None] = ContextVar(
    "crawl_dns_cache", default=None
)


@contextlib.contextmanager
def dns_cache_scope() -> Iterator[None]:
    """Caches DNS answers - successes AND failures - for the duration of a crawl."""
    token = _dns_cache.set({})
    try:
        yield
    finally:
        _dns_cache.reset(token)


def _resolve_uncached(host: str) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        permanent = exc.errno in _PERMANENT_DNS_ERRNOS
        raise UnsafeUrl(
            DNS_PERMANENT_REASON if permanent else DNS_TRANSIENT_REASON,
            f"Could not resolve {host!r}.",
        ) from exc

    addresses = []
    for info in infos:
        address = info[4][0]
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        # Resolved to nothing at all: that is the name having no address, which is
        # a property of the name, not of the moment.
        raise UnsafeUrl(DNS_PERMANENT_REASON, f"Could not resolve {host!r}.")
    return addresses


def resolve_host(host: str) -> list[str]:
    """Every address `host` resolves to. Raises UnsafeUrl if it resolves to none.

    Inside `dns_cache_scope()` the answer is remembered for the rest of the crawl.
    A transient failure is deliberately NOT cached: caching it would turn one
    unlucky moment into a whole crawl's worth of failures, which is the bug this
    was written for.
    """
    cache = _dns_cache.get()
    if cache is not None:
        cached = cache.get(host)
        if isinstance(cached, UnsafeUrl):
            raise cached
        if cached is not None:
            return list(cached)

    try:
        addresses = _resolve_uncached(host)
    except UnsafeUrl as exc:
        if cache is not None and exc.reason == DNS_PERMANENT_REASON:
            cache[host] = exc
        raise

    if cache is not None:
        cache[host] = addresses
    return addresses


# --- URL validation ------------------------------------------------------------


def _is_ip_literal(host: str) -> bool:
    """Whether the host is already an address rather than a name."""
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def validate_url(
    url: str,
    settings: Settings | None = None,
    *,
    allow_private_host: bool = False,
) -> ValidatedTarget:
    """Runs steps 1 and 2 and returns the address to pin the connection to.

    Raises UnsafeUrl with a machine-readable reason; the caller records it.

    `allow_private_host` asks for the narrow CRAWLER_PRIVATE_HOST_ALLOWLIST
    exception to be considered for THIS url. It is a parameter rather than
    something read from config, and that is the whole point: the exception has to
    apply to the top-level crawl of an allowlisted host and to nothing else, so
    the decision belongs to the caller that knows which of those it is. A
    Playwright sub-request and a redirect to a different host both pass False and
    get the full rules, whatever the allowlist says.

    Even when it is granted, only the private-address and internal-hostname
    checks are relaxed. Scheme, credentials-in-url and port are still enforced.
    """
    config = settings or get_settings()

    try:
        parts = urlsplit(url.strip())
    except ValueError as exc:
        raise UnsafeUrl("invalid_url", "That does not look like a web address.") from exc

    scheme = (parts.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise UnsafeUrl(
            "scheme_not_allowed",
            f"Only http and https addresses can be crawled (got {scheme or 'none'!r}).",
        )

    # Credentials in a URL are both a smuggling trick and something we must never
    # transmit on a customer's behalf.
    if parts.username or parts.password or "@" in (parts.netloc.split("/")[0]):
        raise UnsafeUrl(
            "credentials_in_url", "Web addresses with a username or password are not allowed."
        )

    host = (parts.hostname or "").strip().rstrip(".").lower()
    if not host:
        raise UnsafeUrl("invalid_url", "That web address has no host name.")

    try:
        port = parts.port or DEFAULT_PORTS[scheme]
    except ValueError as exc:
        raise UnsafeUrl("invalid_url", "That web address has an invalid port.") from exc
    if port not in config.crawler_allowed_ports_set:
        raise UnsafeUrl(
            "port_not_allowed",
            f"Only ports {sorted(config.crawler_allowed_ports_set)} can be crawled (got {port}).",
        )

    if config.crawler_allow_private_hosts:
        # Test environments only; assert_crawler_config refuses this in production.
        resolved = resolve_host(host)
        return ValidatedTarget(url=url, scheme=scheme, host=host, port=port, ip=resolved[0])

    # The narrow exception: this exact host, named in the allowlist, and only
    # because the caller said this is the top-level crawl of it.
    #
    # NAMES ONLY. An IP literal is never eligible, however it is spelled and
    # whatever the allowlist says, because otherwise putting "169.254.169.254" in
    # the allowlist would hand the crawler the cloud metadata endpoint - the one
    # address this entire guard exists to keep it away from. A hostname has to be
    # resolved and its answer classified; an address that is written down
    # directly skips straight past that, so it is refused here and falls through
    # to the ordinary classification below.
    if allow_private_host and host in config.crawler_private_hosts_set:
        if _is_ip_literal(host) or _coerce_numeric_host(host):
            logger.warning("crawler_allowlisted_ip_literal_refused", host=host)
        else:
            resolved = resolve_host(host)
            logger.info("crawler_private_host_allowlisted", host=host)
            return ValidatedTarget(url=url, scheme=scheme, host=host, port=port, ip=resolved[0])

    if host in INTERNAL_HOSTNAMES:
        raise UnsafeUrl("internal_host", f"{host!r} is an internal address and cannot be crawled.")

    numeric = _coerce_numeric_host(host)
    candidates = [numeric] if numeric else None

    if candidates is None:
        try:
            # An IP literal needs no DNS, but still needs classifying.
            ipaddress.ip_address(host.strip("[]"))
            candidates = [host.strip("[]")]
        except ValueError:
            candidates = resolve_host(host)

    unsafe = [address for address in candidates if not is_public_address(address)]
    if unsafe:
        # Deliberately vague to the user, precise in the log: the resolved address
        # of an internal host is itself information.
        logger.warning("crawler_blocked_private_target", host=host, addresses=candidates)
        raise UnsafeUrl(
            "private_address",
            "That address points to a private or internal network, so it cannot be "
            "crawled. Please use a public website address.",
        )

    return ValidatedTarget(url=url, scheme=scheme, host=host, port=port, ip=candidates[0])


# --- fetching --------------------------------------------------------------------


def _is_redirect(status_code: int) -> bool:
    return status_code in {301, 302, 303, 307, 308}


def build_client(settings: Settings | None = None) -> httpx.AsyncClient:
    """A client with redirects OFF.

    Not a detail: httpx's own redirect following would skip every check in this
    module, which is exactly the bypass this module exists to prevent.
    """
    config = settings or get_settings()
    return httpx.AsyncClient(
        follow_redirects=False,
        timeout=httpx.Timeout(config.crawler_read_timeout, connect=config.crawler_connect_timeout),
        headers={
            "User-Agent": config.crawler_user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en",
        },
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        # Certificate verification stays ON. With the connection pinned to an IP,
        # the hostname for verification comes from the SNI extension below.
        verify=True,
    )


async def _read_limited(response: httpx.Response, max_bytes: int) -> tuple[bytes, bool]:
    """Reads at most `max_bytes`, reporting whether it stopped early.

    Streamed rather than `.content`: the point is to stop transferring, not to
    download the whole thing and then measure it.
    """
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        chunks.append(chunk)
        total += len(chunk)
        if total > max_bytes:
            return b"".join(chunks)[:max_bytes], True
    return b"".join(chunks), False


async def fetch(
    client: httpx.AsyncClient,
    url: str,
    *,
    settings: Settings | None = None,
    extra_headers: dict[str, str] | None = None,
    allowed_content_types: tuple[str, ...] | None = ("text/html", "application/xhtml+xml"),
    max_bytes: int | None = None,
    same_site_check: SameSiteCheck | None = None,
    allow_private_host: bool = False,
) -> FetchResult:
    """Fetches `url` safely, following redirects by hand and re-validating each hop.

    `same_site_check` is called with each redirect target; returning False records
    `offsite_redirect` and stops. It is injected rather than imported so this
    module stays free of crawl-scope logic - its only job is safety.

    `allow_private_host` is passed through to validate_url for the FIRST url only,
    and thereafter only for a redirect that stays on that same host. A redirect
    from an allowlisted host to anywhere else - 169.254.169.254 being the case
    that matters - is validated with the exception withdrawn.
    """
    config = settings or get_settings()
    limit = max_bytes if max_bytes is not None else config.crawler_max_body_bytes

    current = url
    chain: list[str] = []
    # The host the exception was granted for, if any. A redirect elsewhere loses
    # it; a redirect back to the same host keeps it, so a site that redirects
    # /page to /page/ is still crawlable.
    origin_host = (urlsplit(url.strip()).hostname or "").strip().rstrip(".").lower()

    for hop in range(config.crawler_max_redirects + 1):
        hop_host = (urlsplit(current.strip()).hostname or "").strip().rstrip(".").lower()
        target = validate_url(
            current,
            config,
            allow_private_host=allow_private_host and hop_host == origin_host,
        )

        headers = {
            "Host": target.host if target.port in (80, 443) else f"{target.host}:{target.port}"
        }
        if extra_headers:
            headers.update(extra_headers)

        try:
            request = client.build_request(
                "GET",
                target.pinned_url,
                headers=headers,
                # Keeps TLS verification against the real hostname even though the
                # connection goes to a literal IP.
                extensions={"sni_hostname": target.host},
            )
            response = await client.send(request, stream=True)
        except httpx.TimeoutException as exc:
            raise FetchError("timeout", f"{target.host} did not respond in time.") from exc
        except httpx.HTTPError as exc:
            raise FetchError("fetch_failed", f"Could not reach {target.host}.") from exc

        try:
            if _is_redirect(response.status_code):
                location = response.headers.get("location")
                if not location:
                    raise FetchError("fetch_failed", "Redirect without a destination.")
                next_url = str(httpx.URL(current).join(location))
                chain.append(next_url)
                if hop >= config.crawler_max_redirects:
                    raise FetchError("too_many_redirects", "Too many redirects.")
                if same_site_check is not None and not same_site_check(next_url):
                    raise FetchError(
                        "offsite_redirect",
                        "This address redirects to a different website.",
                    )
                current = next_url
                continue

            content_type = (
                (response.headers.get("content-type") or "").split(";")[0].strip().lower()
            )
            if (
                allowed_content_types is not None
                and response.status_code == 200
                and content_type
                and not content_type.startswith(allowed_content_types)
            ):
                raise FetchError("not_html", f"{content_type} is not a web page.")

            content, truncated = await _read_limited(response, limit)
            return FetchResult(
                url=current,
                status_code=response.status_code,
                headers={k.lower(): v for k, v in response.headers.items()},
                content=content,
                content_type=content_type,
                truncated=truncated,
                redirect_chain=chain,
            )
        finally:
            await response.aclose()

    raise FetchError("too_many_redirects", "Too many redirects.")
