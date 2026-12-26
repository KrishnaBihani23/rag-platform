"""HTML -> the same Block format every other extractor produces.

This is the payoff of the intermediate format introduced on day 4: the chunker,
embedder and indexer need no change at all to handle websites. A crawled page and
an uploaded DOCX become the same kind of thing the moment extraction is done.

trafilatura does the hard part - deciding which part of a page is the article and
which is navigation, which no amount of CSS-selector guessing gets right across
real sites. It is asked for Markdown, because Markdown keeps exactly the structure
Blocks need (heading level, list, table) and nothing else.

The BeautifulSoup fallback exists because trafilatura is tuned for article-shaped
pages and returns almost nothing for a short "Contact us" page that is mostly a
table - which on an institute's website is precisely the page a parent asks about.
"""

from __future__ import annotations

import re
from typing import Final

import structlog
from bs4 import BeautifulSoup

from app.modules.ingestion.extractors.normalize import normalize_document
from app.modules.ingestion.types import Block, BlockType, ExtractedDocument

logger = structlog.get_logger(__name__)

# Below this many characters, trafilatura is treated as having failed.
_TRAFILATURA_MIN_CHARS: Final[int] = 120

# Elements that are never content, removed before the fallback reads the page.
_CHROME_TAGS: Final[tuple[str, ...]] = (
    "nav",
    "header",
    "footer",
    "aside",
    "script",
    "style",
    "form",
    "noscript",
    "svg",
    "iframe",
    "template",
    "button",
    "select",
)

_MD_HEADING_RE: Final = re.compile(r"^(#{1,6})\s+(.*\S)\s*#*$")
_HTML_HEADING_RE: Final = re.compile(r"<h[1-6][\s>]", re.IGNORECASE)
# Only switch to the structural reader if it keeps roughly as much text, so
# structure is never bought at the cost of content.
_STRUCTURAL_TEXT_RATIO: Final[float] = 0.6
_MD_LIST_RE: Final = re.compile(r"^\s*(?:[-*+\u2022]|\d{1,2}[.)])\s+")
_MD_TABLE_ROW_RE: Final = re.compile(r"^\s*\|.*\|\s*$")


def _blocks_from_markdown(markdown: str) -> list[Block]:
    """Turns trafilatura's Markdown into Blocks, preserving heading levels."""
    blocks: list[Block] = []
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        body = "\n".join(buffer).strip()
        buffer.clear()
        if not body:
            return
        lines = body.split("\n")
        kind: BlockType
        if len(lines) >= 2 and all(_MD_TABLE_ROW_RE.match(line) for line in lines):
            kind = "table"
        elif _MD_LIST_RE.match(lines[0]):
            kind = "list"
        else:
            kind = "paragraph"
            # Inside a paragraph a newline is the renderer's wrapping, not the
            # author's break.
            body = " ".join(line.strip() for line in lines)
        blocks.append(Block(type=kind, text=body))

    for raw_line in markdown.split("\n"):
        line = raw_line.rstrip()
        heading = _MD_HEADING_RE.match(line.strip())
        if heading:
            flush()
            blocks.append(
                Block(type="heading", text=heading.group(2).strip(), level=len(heading.group(1)))
            )
            continue
        if not line.strip():
            flush()
            continue
        buffer.append(line)

    flush()
    return blocks


def _blocks_from_soup(html: str) -> list[Block]:
    """Fallback: walk the page's own elements after stripping the chrome.

    Reads headings, paragraphs, lists and tables in document order from whichever
    of <main>, <article> or <body> exists, which is as much structure as a page
    without a clear article body reliably has.
    """
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(_CHROME_TAGS):
        tag.decompose()
    # Common wrappers for the parts of a page that are not the page.
    for selector in (
        "[role=navigation]",
        "[role=banner]",
        "[role=contentinfo]",
        ".nav",
        ".navbar",
        ".menu",
        ".sidebar",
        ".footer",
        ".header",
        ".cookie",
        ".cookie-banner",
        ".breadcrumb",
    ):
        for tag in soup.select(selector):
            tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    blocks: list[Block] = []

    for element in root.find_all(
        ["h1", "h2", "h3", "h4", "h5", "h6", "p", "ul", "ol", "table", "dl"], recursive=True
    ):
        name = element.name
        if name and name.startswith("h") and len(name) == 2 and name[1].isdigit():
            text = " ".join(element.get_text(" ", strip=True).split())
            if text:
                blocks.append(Block(type="heading", text=text, level=int(name[1])))
        elif name == "p":
            text = " ".join(element.get_text(" ", strip=True).split())
            if text:
                blocks.append(Block(type="paragraph", text=text))
        elif name in ("ul", "ol"):
            items = [
                " ".join(li.get_text(" ", strip=True).split())
                for li in element.find_all("li", recursive=False)
            ]
            items = [item for item in items if item]
            if items:
                blocks.append(Block(type="list", text="\n".join(f"- {item}" for item in items)))
        elif name == "dl":
            pairs = []
            for dt in element.find_all("dt", recursive=False):
                term = " ".join(dt.get_text(" ", strip=True).split())
                dd = dt.find_next_sibling("dd")
                value = " ".join(dd.get_text(" ", strip=True).split()) if dd else ""
                if term:
                    pairs.append(f"- {term}: {value}".rstrip(": "))
            if pairs:
                blocks.append(Block(type="list", text="\n".join(pairs)))
        elif name == "table":
            markdown = _table_to_markdown(element)
            if markdown:
                blocks.append(Block(type="table", text=markdown))

    return blocks


def _table_to_markdown(table: object) -> str:
    rows: list[list[str]] = []
    for row in table.find_all("tr"):  # type: ignore[attr-defined]
        cells = [
            " ".join(cell.get_text(" ", strip=True).split()) for cell in row.find_all(["th", "td"])
        ]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""

    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    header, *body = padded
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def extract_html(html: str, url: str) -> ExtractedDocument:
    """Extracts one page into Blocks, with metadata from the page's own <head>."""
    import trafilatura
    from trafilatura.settings import use_config

    config = use_config()
    # trafilatura otherwise writes a shared on-disk cache, which breaks under
    # concurrency and is pointless for a one-shot extraction.
    config.set("DEFAULT", "EXTRACTION_TIMEOUT", "0")

    markdown = ""
    metadata_title: str | None = None
    description: str | None = None
    language: str | None = None
    canonical: str | None = None

    try:
        markdown = (
            trafilatura.extract(
                html,
                url=url,
                output_format="markdown",
                include_tables=True,
                include_links=False,
                include_images=False,
                include_comments=False,
                favor_recall=True,
                config=config,
            )
            or ""
        )
    except Exception as exc:  # noqa: BLE001 - never let one page's quirk kill a crawl
        logger.warning("trafilatura_failed", url=url, error=str(exc))

    try:
        meta = trafilatura.extract_metadata(html, default_url=url)
        if meta is not None:
            metadata_title = (meta.title or "").strip() or None
            description = (meta.description or "").strip() or None
            language = (getattr(meta, "language", None) or "").strip() or None
            canonical = (getattr(meta, "url", None) or "").strip() or None
    except Exception as exc:  # noqa: BLE001
        logger.warning("trafilatura_metadata_failed", url=url, error=str(exc))

    extractor = "trafilatura"
    if len(markdown.strip()) < _TRAFILATURA_MIN_CHARS:
        extractor = "beautifulsoup"
        blocks = _blocks_from_soup(html)
    else:
        blocks = _blocks_from_markdown(markdown)
        if not blocks:
            extractor = "beautifulsoup"
            blocks = _blocks_from_soup(html)
        elif not any(block.type == "heading" for block in blocks) and _HTML_HEADING_RE.search(html):
            # trafilatura's markdown writer emits headings as PLAIN TEXT on many
            # real sites - measured on sqlite.org, where a page with six <h1>/<h2>
            # tags produced zero markdown headings, with or without favor_recall.
            #
            # That matters more than it sounds: heading_path is one of the three
            # things the chunker is built on, and without it every website chunk
            # loses the context that tells "45000" from "55000". So when
            # trafilatura found text but no structure, and the page demonstrably
            # HAS structure, the structural reader wins - provided it kept a
            # comparable amount of text.
            structural = _blocks_from_soup(html)
            if any(block.type == "heading" for block in structural) and _text_length(
                structural
            ) >= _STRUCTURAL_TEXT_RATIO * _text_length(blocks):
                extractor = "beautifulsoup-headings"
                blocks = structural

    if metadata_title is None:
        soup = BeautifulSoup(html, "lxml")
        if soup.title and soup.title.string:
            metadata_title = " ".join(str(soup.title.string).split()) or None
    if canonical is None:
        canonical = _canonical_from_html(html)

    document = ExtractedDocument(
        title=metadata_title,
        blocks=blocks,
        metadata={
            "url": url,
            "description": description,
            "language": language,
            "canonical": canonical,
            "extractor": extractor,
        },
    )
    return normalize_document(document)


def _text_length(blocks: list[Block]) -> int:
    return sum(len(block.text) for block in blocks)


def _canonical_from_html(html: str) -> str | None:
    soup = BeautifulSoup(html, "lxml")
    link = soup.find("link", rel=lambda value: bool(value) and "canonical" in value)
    if link is None:
        return None
    href = link.get("href")
    return str(href).strip() if href else None


def word_count(blocks: list[Block]) -> int:
    """Words across every block. Drives both the browser fallback and thin-page
    detection, so it is defined once."""
    return sum(len(block.text.split()) for block in blocks)


def looks_like_empty_shell(html: str, blocks: list[Block], threshold: int) -> bool:
    """Whether this page is worth re-fetching with a real browser.

    Two signals: too few words, or the markers of a client-rendered app whose
    server response is an empty <div id="root">.
    """
    if word_count(blocks) < threshold:
        return True
    lowered = html.lower()
    return (
        any(
            marker in lowered for marker in ('id="root"></div>', 'id="app"></div>', "__next_data__")
        )
        and word_count(blocks) < threshold * 2
    )
