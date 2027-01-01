"""A second local website, shaped like the real college site that broke things.

The existing LocalSite covers the crawler's original hazards. This one covers the
ones a real crawl of pict.edu found, and it is separate rather than bolted onto
LocalSite so the older tests keep their exact page counts:

  * PDFs published behind `view.php?id=<name>.pdf` - a .php path that is really a
    file. The old crawler handed these to Chromium, which waited out the full
    timeout on every one.
  * `download.php?id=4821` - no filename anywhere in the URL, so the only evidence
    is the response's Content-Type and Content-Disposition.
  * A viewer page that returns HTML wrapping `<iframe src="...pdf">`.
  * A footer carrying the ADDRESS, repeated on every page, which boilerplate
    removal used to delete - taking "where is the college" with it.
  * Pages worth having (/admissions, /fee-structure) linked AFTER pages that are
    not (/gallery, /news), so a plain breadth-first crawl under a small page cap
    spends the cap on the gallery.
  * A seven-level deep chain, to exercise the depth limit and what is recorded
    when it is reached.
  * No sitemap at all, which is the case that made the crawl card sit at 0/0/0.
"""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# The footer every page repeats. This is the thing boilerplate removal must keep:
# a PIN code, a phone number and office timings, which between them answer three
# of the most common questions an institute is asked.
FOOTER = (
    "<p>Pune Institute of Computer Technology, Survey No. 27, Near Trimurti Chowk, "
    "Dhankawadi, Pune 411043. Phone: +91 20 2437 1101. Email: info@example-pict.edu. "
    "Office hours 10:00 am to 5:30 pm, Monday to Saturday.</p>"
)
# Repeated too, and worth nothing: it must be removed and must NOT end up in the
# site-wide information document.
JUNK_FOOTER = "<p>Copyright 2027. All rights reserved. Designed by a web agency.</p>"

NAV = (
    '<nav><a href="/">Home</a> <a href="/gallery">Photo Gallery</a> '
    '<a href="/news">News</a> <a href="/admissions">Admissions</a> '
    '<a href="/fee-structure">Fee Structure</a></nav>'
)


def filler(topic: str) -> str:
    """Body text that is DIFFERENT on every page.

    Learned the hard way: an earlier version of this fixture reused one paragraph
    everywhere, which made the paragraph itself site-wide boilerplate. The
    crawler correctly stripped it, correctly decided the resulting pages were
    thin, and correctly indexed almost nothing - and the fixture, not the code,
    was what was wrong.
    """
    return (
        f"This page covers {topic} at the institute in detail. "
        f"The {topic} arrangements are reviewed by the academic council each year "
        f"and published for students and parents. Queries about {topic} should be "
        f"addressed to the relevant coordinator, whose office is on the first "
        f"floor of the main building. Records relating to {topic} are retained "
        f"for five years in accordance with university regulations, and a summary "
        f"of {topic} is included in the annual report laid before the governing "
        f"body at its meeting in August."
    )


def page(title: str, body: str, *, extra_head: str = "") -> bytes:
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
        f"{extra_head}</head><body>{NAV}<main>{body}</main>{FOOTER}{JUNK_FOOTER}"
        "</body></html>"
    ).encode()


# Minimal but genuinely valid PDFs, so the file pipeline really extracts them.
def _pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    return (
        b"%PDF-1.4\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]"
        b"/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>endobj\n"
        b"4 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        b"5 0 obj<</Length "
        + str(len(stream)).encode()
        + b">>stream\n"
        + stream
        + b"\nendstream endobj\n"
        b"trailer<</Root 1 0 R>>\n"
    )


ROBOTS_NO_SITEMAP = "User-agent: *\nDisallow: /staff-login\nCrawl-delay: 0\n"


class CollegeSite:
    """A running test website shaped like a real college site."""

    def __init__(self) -> None:
        self.request_counts: dict[str, int] = {}
        self.order: list[str] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port = 0
        self.host_ip = "127.0.0.1"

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
                site._count(self.path)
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

    def _count(self, path: str) -> None:
        with self._lock:
            self.request_counts[path] = self.request_counts.get(path, 0) + 1
            self.order.append(path)

    def hits(self, path: str) -> int:
        with self._lock:
            return self.request_counts.get(path, 0)

    def fetch_order(self) -> list[str]:
        """Paths fetched, in order, excluding robots.txt and sitemap probes."""
        with self._lock:
            return [path for path in self.order if not path.startswith(("/robots.txt", "/sitemap"))]

    def _route(self, handler: Any, path: str, query: str, base: str) -> None:
        send = handler._send

        if path == "/robots.txt":
            send(200, ROBOTS_NO_SITEMAP.encode(), "text/plain; charset=utf-8")
            return
        if path.startswith("/sitemap"):
            # No sitemap at all - the case that left the crawl card at 0/0/0.
            send(404, b"not found")
            return

        if path == "/":
            send(
                200,
                page(
                    "Home",
                    "<h1>Pune Institute of Computer Technology</h1>"
                    f"<p>{filler('the institute as a whole')}</p>"
                    # Deliberately worst-first: a breadth-first crawl under a
                    # small cap spends it on these.
                    '<p><a href="/gallery">Photo Gallery</a></p>'
                    '<p><a href="/news">Latest News</a></p>'
                    '<p><a href="/events">Events</a></p>'
                    '<p><a href="/alumni">Alumni</a></p>'
                    '<p><a href="/admissions">Admissions</a></p>'
                    '<p><a href="/fee-structure">Fee Structure</a></p>'
                    '<p><a href="/departments">Departments</a></p>'
                    '<p><a href="/viewer">Approval letter</a></p>'
                    '<p><a href="/view.php?id=prospectus.pdf">Prospectus</a></p>'
                    '<p><a href="/download.php?id=4821">Mandatory disclosure</a></p>'
                    '<p><a href="/staff-login">Staff login</a></p>'
                    '<p><a href="/deep/1">Department notices</a></p>',
                ),
            )
        elif path == "/admissions":
            send(
                200,
                page(
                    "Admissions",
                    "<h1>Admissions</h1>"
                    "<p>Admission is through the state CET. </p>"
                    f"<p>{filler('admissions')}</p>",
                ),
            )
        elif path == "/fee-structure":
            send(
                200,
                page(
                    "Fee Structure",
                    "<h1>Fee Structure</h1>"
                    "<p>The tuition fee for Computer Engineering is Rs. 1,25,000 per "
                    "year for the open category.</p>"
                    f"<p>{filler('the fee structure')}</p>",
                ),
            )
        elif path in ("/gallery", "/news", "/events", "/alumni", "/departments"):
            send(
                200,
                page(
                    path.strip("/").title(),
                    f"<h1>{path.strip('/').title()}</h1>" f"<p>{filler(path.strip('/'))}</p>",
                ),
            )
        elif path == "/staff-login":
            send(200, page("Staff", "<h1>Staff login</h1><p>Internal.</p>"))
        elif path == "/view.php":
            # The pict.edu shape: a .php path whose query names a PDF.
            send(200, _pdf("Prospectus 2027. Intake approved 180 seats."), "application/pdf")
        elif path == "/download.php":
            # No filename anywhere in the URL. Only the headers give it away.
            send(
                200,
                _pdf("Mandatory disclosure. Full/Part Time: Full Time."),
                "application/pdf",
                {"Content-Disposition": 'attachment; filename="disclosure.pdf"'},
            )
        elif path == "/viewer":
            # HTML wrapping a PDF.
            send(
                200,
                b"<!doctype html><html><head><title>Approval</title></head><body>"
                b'<iframe src="/uploads/approval.pdf" width="100%"></iframe>'
                b"</body></html>",
            )
        elif path == "/uploads/approval.pdf":
            send(200, _pdf("AICTE approval 2027. Intake Approved 180."), "application/pdf")
        elif path.startswith("/deep/"):
            level = int(path.rsplit("/", 1)[1] or "1")
            send(
                200,
                page(
                    f"Level {level}",
                    f"<h1>Level {level}</h1><p>{filler(f'notices at level {level}')}</p>"
                    f'<p><a href="/deep/{level + 1}">Deeper</a></p>',
                ),
            )
        else:
            send(404, page("Not found", "<h1>Not found</h1>"))
