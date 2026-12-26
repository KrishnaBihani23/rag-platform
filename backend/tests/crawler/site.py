"""A local website with every awkward case the crawler must handle.

Served by the stdlib's http.server in a thread, bound to 0.0.0.0 so that the
real-worker integration test can reach it from ANOTHER container on the compose
network - 127.0.0.1 would only work inside the pytest process.

Everything here is a deliberate hazard: a robots Disallow, a sitemap index with a
gzipped child, shared nav/footer boilerplate, an exact duplicate, a near
duplicate, utm variants, a calendar trap, a thin page, a linked PDF, a JS-only
page, a flaky 500, a 429 with Retry-After, an oversized body, a non-HTML URL, and
three redirects - offsite, to loopback, and to the cloud metadata address.
"""

from __future__ import annotations

import gzip
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

NAV = (
    '<nav><a href="/">Home</a> <a href="/courses">Courses</a> '
    '<a href="/fees">Fees</a> <a href="/contact">Contact</a></nav>'
)
# Repeated on every page, so phase 2 must strip it: a <p> rather than a <footer>,
# because trafilatura already removes <footer> and the interesting case is the
# boilerplate an extractor leaves behind.
FOOTER = (
    "<p>Call us now on 98765 43210 for admissions. Sunrise Institute, "
    "12 MG Road, Pune. All rights reserved.</p>"
)


def page(title: str, body: str, *, extra_head: str = "") -> bytes:
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
        f"{extra_head}</head><body>{NAV}<main>{body}</main>{FOOTER}</body></html>"
    ).encode()


# Long enough to clear the 50-word thin-content floor and the 200-word browser
# threshold is deliberately NOT cleared by every page - the JS page relies on that.
_FILLER = (
    "Our programme runs across six months with weekend batches available for "
    "working professionals. Every module includes practical lab work, a capstone "
    "project and placement support from our dedicated training and placement "
    "cell. Students receive printed study material, access to recorded lectures "
    "and one-to-one mentoring from industry practitioners throughout the course. "
    "Scholarships are available for meritorious candidates from the district."
)

COURSES_BODY = (
    "<h1>Courses</h1><p>We offer the following programmes for the 2026 intake.</p>"
    f"<p>{_FILLER}</p>"
    "<h2>Full Stack Java</h2><p>The Full Stack Java programme costs 45000 rupees "
    f"and runs for six months. {_FILLER}</p>"
    "<table><tr><th>Course</th><th>Fees</th></tr>"
    "<tr><td>Full Stack Java</td><td>45000</td></tr>"
    "<tr><td>Data Science</td><td>55000</td></tr></table>"
    '<p>See our <a href="/brochure.pdf">brochure</a> for details.</p>'
    '<p><a href="/events/2027/03/14">March events</a></p>'
    '<p><a href="/courses?utm_source=newsletter&utm_medium=email">Share this</a></p>'
)

# Long and DISTINCT. Repeating the same filler would not help: shingles are a
# set, so duplicated text adds no new members and the similarity is unchanged.
_FEES_DETAIL = " ".join(
    f"Instalment {n} falls due in month {n} of the programme and may be settled by "
    f"cash, cheque or online transfer at the campus accounts office."
    for n in range(1, 16)
)

FEES_BODY = (
    "<h1>Fees</h1><p>Fees are payable in three instalments across the duration of "
    f"the programme. {_FEES_DETAIL}</p>"
    '<p><a href="/fees-copy">Printable version</a></p>'
    '<p><a href="/fees-similar">Fees for the evening batch</a></p>'
    '<p><a href="/thin">Short note</a></p>'
    '<p><a href="/private-area">Staff area</a></p>'
    '<p><a href="/spa">Student portal</a></p>'
)

# Identical content to /fees, at a different URL: an exact duplicate.
FEES_COPY_BODY = (
    FEES_BODY.replace('<p><a href="/fees-copy">Printable version</a></p>', "")
    .replace('<p><a href="/fees-similar">Fees for the evening batch</a></p>', "")
    .replace('<p><a href="/thin">Short note</a></p>', "")
    .replace('<p><a href="/private-area">Staff area</a></p>', "")
    .replace('<p><a href="/spa">Student portal</a></p>', "")
)

# One word changed in a long body: Jaccard stays comfortably above the 0.9
# threshold, which is what makes this a NEAR duplicate rather than simply a
# different page. (With a short body the single change moves similarity to ~0.87
# and the pair is correctly treated as distinct - the threshold is doing its job,
# so the fixture has to be a genuine near-duplicate to exercise it.)
FEES_SIMILAR_BODY = FEES_COPY_BODY.replace("three instalments", "four instalments")

ROBOTS = (
    "User-agent: *\n"
    "Disallow: /private-area\n"
    "Crawl-delay: 0\n"
    "\n"
    "Sitemap: {base}/sitemap.xml\n"
)

SITEMAP_INDEX = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
    "  <sitemap><loc>{base}/sitemap-pages.xml</loc></sitemap>\n"
    "  <sitemap><loc>{base}/sitemap-more.xml.gz</loc></sitemap>\n"
    "</sitemapindex>\n"
)

SITEMAP_PAGES = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
    "  <url><loc>{base}/</loc><lastmod>2026-11-01</lastmod></url>\n"
    "  <url><loc>{base}/courses</loc><lastmod>2026-12-01</lastmod></url>\n"
    "  <url><loc>{base}/fees</loc><lastmod>2026-12-02</lastmod></url>\n"
    "  <url><loc>{base}/private-area</loc></url>\n"
    "</urlset>\n"
)

SITEMAP_MORE = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
    "  <url><loc>{base}/contact</loc><lastmod>2026-10-15</lastmod></url>\n"
    "  <url><loc>{base}/fees-copy</loc></url>\n"
    "  <url><loc>{base}/fees-similar</loc></url>\n"
    "  <url><loc>{base}/thin</loc></url>\n"
    "  <url><loc>{base}/flaky</loc></url>\n"
    "</urlset>\n"
)


class LocalSite:
    """A running test website. `base_url` is reachable from this process;
    `network_url` is reachable from another container on the compose network."""

    def __init__(self) -> None:
        self.request_counts: dict[str, int] = {}
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port = 0
        self.host_ip = "127.0.0.1"

    # --- lifecycle -----------------------------------------------------

    def start(self) -> None:
        site = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def _send(
                self,
                status: int,
                body: bytes,
                content_type: str = "text/html; charset=utf-8",
                headers: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802 - http.server's naming
                path = self.path.split("?", 1)[0]
                query = self.path.split("?", 1)[1] if "?" in self.path else ""
                site._count(path)
                base = f"http://{self.headers.get('Host', f'127.0.0.1:{site.port}')}"
                site._route(self, path, query, base)

        self._server = ThreadingHTTPServer(("0.0.0.0", 0), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def network_url(self) -> str:
        """Reachable from a sibling container, via this container's own address."""
        return f"http://{self.host_ip}:{self.port}"

    def _count(self, path: str) -> None:
        with self._lock:
            self.request_counts[path] = self.request_counts.get(path, 0) + 1

    def hits(self, path: str) -> int:
        with self._lock:
            return self.request_counts.get(path, 0)

    # --- routes ---------------------------------------------------------

    def _route(self, handler: Any, path: str, query: str, base: str) -> None:
        send = handler._send

        if path == "/robots.txt":
            send(200, ROBOTS.format(base=base).encode(), "text/plain; charset=utf-8")
        elif path == "/sitemap.xml":
            send(200, SITEMAP_INDEX.format(base=base).encode(), "application/xml")
        elif path == "/sitemap-pages.xml":
            send(200, SITEMAP_PAGES.format(base=base).encode(), "application/xml")
        elif path == "/sitemap-more.xml.gz":
            # A gzipped child sitemap, served as a gzip BODY (not
            # Content-Encoding), which is how real sitemaps do it.
            send(
                200,
                gzip.compress(SITEMAP_MORE.format(base=base).encode()),
                "application/x-gzip",
            )
        elif path == "/":
            send(
                200,
                page(
                    "Sunrise Institute",
                    "<h1>Sunrise Institute</h1>"
                    f"<p>Welcome to Sunrise Institute. {_FILLER}</p>"
                    '<p><a href="/courses">Our courses</a> and '
                    '<a href="/fees">fees</a>.</p>'
                    '<p><a href="/offsite">Partner site</a></p>'
                    '<p><a href="/data.json">Data</a></p>',
                ),
            )
        elif path == "/courses":
            send(200, page("Courses", COURSES_BODY))
        elif path == "/fees":
            send(200, page("Fees", FEES_BODY))
        elif path == "/fees-copy":
            send(200, page("Fees", FEES_COPY_BODY))
        elif path == "/fees-similar":
            send(200, page("Fees (evening)", FEES_SIMILAR_BODY))
        elif path == "/contact":
            send(
                200,
                page(
                    "Contact",
                    "<h1>Contact us</h1>"
                    f"<p>Our campus is on MG Road in Pune. {_FILLER}</p>"
                    "<table><tr><th>Office</th><th>Phone</th></tr>"
                    "<tr><td>Admissions</td><td>98765 43210</td></tr></table>",
                ),
            )
        elif path == "/thin":
            # Under the 50-word floor once boilerplate is stripped.
            send(200, page("Short note", "<h1>Note</h1><p>Closed on Sunday.</p>"))
        elif path == "/private-area":
            send(200, page("Staff", "<h1>Staff only</h1><p>Internal notices.</p>"))
        elif path.startswith("/events/"):
            # The calendar trap: every date links to the next one, for ever.
            send(
                200,
                page(
                    "Events",
                    f"<h1>Events</h1><p>Events for this month. {_FILLER}</p>"
                    '<p><a href="/events/2027/03/15">Next day</a> '
                    '<a href="/events/2027/04/01">Next month</a></p>',
                ),
            )
        elif path == "/spa":
            # Server response is an empty shell; the text arrives via script.
            send(
                200,
                page(
                    "Student portal",
                    '<div id="root"></div>',
                    extra_head=(
                        "<script>window.addEventListener('DOMContentLoaded',"
                        "function(){document.getElementById('root').innerHTML="
                        "'<h1>Student portal<\\/h1><p>The portal lets students "
                        "download their hall tickets, view attendance records and "
                        "pay the balance of their course fees online through the "
                        "payment gateway. Support is available on weekdays between "
                        "ten in the morning and six in the evening.<\\/p>';});"
                        "</script>"
                    ),
                ),
            )
        elif path == "/spa-ssrf":
            # A page whose script tries to read the cloud metadata endpoint.
            send(
                200,
                page(
                    "Portal",
                    '<div id="root">Loading</div>',
                    extra_head=(
                        "<script>fetch('http://169.254.169.254/latest/meta-data/')"
                        ".then(function(r){return r.text()})"
                        ".then(function(t){document.getElementById('root')"
                        ".textContent=t;});</script>"
                    ),
                ),
            )
        elif path == "/flaky":
            # 500 on the first request, 200 afterwards: the retry must recover.
            if self.hits(path) <= 1:
                send(500, b"<h1>Server error</h1>")
            else:
                send(
                    200,
                    page(
                        "Flaky",
                        f"<h1>Recovered</h1><p>This page works now. {_FILLER}</p>",
                    ),
                )
        elif path == "/throttled":
            if self.hits(path) <= 1:
                send(429, b"slow down", "text/plain", {"Retry-After": "1"})
            else:
                send(
                    200,
                    page(
                        "Throttled",
                        f"<h1>Throttled then fine</h1><p>{_FILLER}</p>",
                    ),
                )
        elif path == "/huge":
            # Larger than the 5 MB body cap.
            body = b"<html><body>" + (b"x" * (6 * 1024 * 1024)) + b"</body></html>"
            send(200, body)
        elif path == "/data.json":
            send(200, b'{"not": "html"}', "application/json")
        elif path == "/brochure.pdf":
            send(200, _MINIMAL_PDF, "application/pdf")
        elif path == "/challenge":
            send(
                503,
                b"<html><head><title>Just a moment...</title></head>"
                b"<body><div class='cf-chl-widget'>Checking your browser before "
                b"accessing the site.</div></body></html>",
                headers={"cf-mitigated": "challenge"},
            )
        elif path == "/offsite":
            send(302, b"", headers={"Location": "https://example.net/elsewhere"})
        elif path == "/redirect-loopback":
            send(302, b"", headers={"Location": "http://127.0.0.1:1/secret"})
        elif path == "/redirect-metadata":
            send(
                302,
                b"",
                headers={"Location": "http://169.254.169.254/latest/meta-data/"},
            )
        elif path == "/redirect-ok":
            send(302, b"", headers={"Location": f"{base}/courses"})
        else:
            send(404, page("Not found", "<h1>Not found</h1>"))


# A genuinely valid, tiny PDF, so the file pipeline can actually extract it.
_MINIMAL_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]"
    b"/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>endobj\n"
    b"4 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
    b"5 0 obj<</Length 120>>stream\n"
    b"BT /F1 12 Tf 72 720 Td (Sunrise Institute brochure. The Full Stack Java "
    b"course fee is 45000 rupees for six months.) Tj ET\n"
    b"endstream endobj\n"
    b"trailer<</Root 1 0 R>>\n"
)
