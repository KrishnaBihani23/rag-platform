"""Why a page is not in the chatbot, in words its owner can act on.

The source card used to read "78 pages in your chatbot - 63 pages added, some
pages skipped". Three numbers that do not reconcile and one that is not a number
at all. The owner's real question after a crawl is never "how many" - it is
"is my fee page in there, and if not, what do I do about it". So every reason the
crawler can record is mapped here to a sentence and, where one exists, an action
the dashboard can offer.

ONE DEFINITION OF EACH WORD, used by the card, the drawer and the API:

  web pages added  - HTML pages now searchable (crawl_pages.status = 'indexed')
  documents added  - PDFs/Word files from this site, via the file pipeline
  skipped          - deliberately not read (a duplicate, a trap, over the limit)
  failed           - we tried and could not (a timeout, a 404, a block)

"Skipped" and "failed" are kept apart because they mean opposite things to the
owner: skipped is usually correct behaviour, failed is usually worth retrying.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

# Actions the dashboard knows how to offer. The API returns the key; the frontend
# owns the button label and what it does.
ACTION_READ_MORE: Final = "read_more_pages"
ACTION_ADD_PAGE: Final = "add_page"
ACTION_RETRY: Final = "retry"
ACTION_UPLOAD: Final = "upload_files"


@dataclass(frozen=True)
class ReasonMeaning:
    label: str
    bucket: str
    action: str | None = None
    # Shown under the label when the count is non-zero; why this happened.
    detail: str | None = None


# Keyed by the reason string stored on crawl_pages.
REASONS: Final[dict[str, ReasonMeaning]] = {
    "page_limit": ReasonMeaning(
        "Page limit reached",
        "skipped",
        ACTION_READ_MORE,
        "These pages were found but not read because the crawl hit its page limit.",
    ),
    "depth_limit": ReasonMeaning(
        "Too deep in the website",
        "skipped",
        ACTION_ADD_PAGE,
        "More than five clicks from the start page. Paste the link to add one directly.",
    ),
    "robots_disallowed": ReasonMeaning(
        "Blocked by the website's robots.txt",
        "skipped",
        None,
        "The website asks crawlers not to read these, and we respect that.",
    ),
    "login_required": ReasonMeaning(
        "Needs login",
        "skipped",
        ACTION_UPLOAD,
        "We cannot sign in. Upload the document instead.",
    ),
    "filtered": ReasonMeaning(
        "Not a content page",
        "skipped",
        None,
        "Logins, carts, feeds, tags and images - nothing a student would ask about.",
    ),
    "is_document": ReasonMeaning(
        "A PDF or Word file",
        "skipped",
        None,
        "Read as a document instead of a web page.",
    ),
    "crawl_trap": ReasonMeaning(
        "An endless part of the website",
        "skipped",
        None,
        "Calendars and filter pages go on forever; we stop rather than spend the limit there.",
    ),
    "excluded_by_pattern": ReasonMeaning("Excluded by your rules", "skipped"),
    "not_included_by_pattern": ReasonMeaning("Outside your rules", "skipped"),
    "thin_content": ReasonMeaning(
        "Too little text",
        "skipped",
        ACTION_UPLOAD,
        "Fewer than 50 words once menus and footers were removed - often an image-only page.",
    ),
    "too_large": ReasonMeaning("Too big to read", "skipped"),
    "not_html": ReasonMeaning("Not a web page", "skipped"),
    "cloudflare_challenge": ReasonMeaning(
        "The website blocked us",
        "failed",
        ACTION_UPLOAD,
        "A bot challenge stood in the way. Upload your brochure PDFs instead.",
    ),
    "timeout": ReasonMeaning("Could not load", "failed", ACTION_RETRY, "The page did not respond."),
    "fetch_failed": ReasonMeaning("Could not load", "failed", ACTION_RETRY),
    "dns_unavailable": ReasonMeaning(
        "Could not load",
        "failed",
        ACTION_RETRY,
        "A temporary network problem. Worth trying again.",
    ),
    "dns_nxdomain": ReasonMeaning(
        "Address does not exist",
        "failed",
        None,
        "That hostname could not be found anywhere.",
    ),
    "http_404": ReasonMeaning("Page not found", "failed", None, "The website returned 404."),
    "http_5xx": ReasonMeaning(
        "The website had an error", "failed", ACTION_RETRY, "The website returned a 500 error."
    ),
    "offsite_redirect": ReasonMeaning(
        "Redirects to another website", "skipped", None, "We stay on your own domain."
    ),
    "too_many_redirects": ReasonMeaning("Too many redirects", "failed"),
    "private_host": ReasonMeaning("Not a public address", "skipped"),
    "blocked_port": ReasonMeaning("Not a web address", "skipped"),
}

# Duplicates carry the winning URL in the reason, so they need prefix matching.
_DUPLICATE_PREFIXES: Final[tuple[tuple[str, ReasonMeaning], ...]] = (
    (
        "duplicate_of:",
        ReasonMeaning(
            "Duplicate of another page",
            "skipped",
            None,
            "The same text was already added from a different address.",
        ),
    ),
    (
        "near_duplicate_of:",
        ReasonMeaning(
            "Nearly the same as another page",
            "skipped",
            None,
            "Differs only in a name or a date from a page already added.",
        ),
    ),
)


def meaning_of(reason: str | None) -> ReasonMeaning:
    if not reason:
        return ReasonMeaning("Unknown", "skipped")
    for prefix, meaning in _DUPLICATE_PREFIXES:
        if reason.startswith(prefix):
            return meaning
    if reason.startswith("http_"):
        return REASONS.get(reason, ReasonMeaning("Could not load", "failed", ACTION_RETRY))
    return REASONS.get(reason, ReasonMeaning(reason.replace("_", " ").capitalize(), "skipped"))


def coverage_summary(reason_counts: dict[str, int]) -> list[dict[str, object]]:
    """Groups raw reason counts into the rows the Coverage panel shows.

    Several reasons collapse into one row on purpose: a timeout, a connection
    failure and a temporary DNS failure are all "Could not load - Retry" to the
    person reading it, and splitting them into three rows of one would be
    accurate and useless.
    """
    grouped: dict[tuple[str, str, str | None], int] = {}
    details: dict[tuple[str, str, str | None], str | None] = {}
    for reason, count in reason_counts.items():
        if not count:
            continue
        meaning = meaning_of(reason)
        key = (meaning.label, meaning.bucket, meaning.action)
        grouped[key] = grouped.get(key, 0) + count
        # The detail is keyed on the ROW, not the reason, so three reasons that
        # collapse into "Could not load" produce one row with the first
        # explanation rather than three rows of one.
        if details.get(key) is None:
            details[key] = meaning.detail

    # Largest first: the owner wants to know where most of the site went.
    ordered = sorted(grouped.items(), key=lambda entry: (-entry[1], entry[0][0]))
    return [
        {
            "label": label,
            "bucket": bucket,
            "action": action,
            "detail": details[(label, bucket, action)],
            "count": count,
        }
        for (label, bucket, action), count in ordered
    ]
