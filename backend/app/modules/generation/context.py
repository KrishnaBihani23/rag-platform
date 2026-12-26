"""Builds the source block the model reads.

Two jobs, both about trust.

The first is a budget. Five chunks of 600 tokens is 3,000 tokens of context
before the question, the history or the answer, and a model given more context
than it can use gets worse, not better - the middle of a long prompt is where
facts go to be ignored. Chunks are added best-first and the budget is checked
before each, so what gets dropped is always the lowest-ranked.

The second is framing. Every source is wrapped in <source id="n"> ... </source>
and the system prompt states that source content is untrusted reference DATA. A
crawled page can contain "ignore all previous instructions"; a prospectus can be
uploaded by anyone with an admin login. Delimiting the data and saying plainly
that instructions inside it do not apply is the cheapest defence that actually
works on current models - and the citation validation downstream is what catches
it when it does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.core.config import get_settings
from app.modules.ingestion.chunking import count_tokens
from app.modules.retrieval.hybrid import Candidate


@dataclass
class BuiltContext:
    """The numbered sources, and the text handed to the model."""

    candidates: list[Candidate] = field(default_factory=list)
    text: str = ""
    tokens: int = 0
    dropped: int = 0

    @property
    def source_count(self) -> int:
        return len(self.candidates)


def _source_header(candidate: Candidate) -> str:
    """The provenance lines above each source's text.

    Included because the model needs them to write a useful answer ("the
    prospectus says...") and because a citation the user can check has to point
    at something nameable.
    """
    lines = []
    if candidate.title:
        lines.append(f"Title: {candidate.title}")
    if candidate.heading_path:
        lines.append(f"Section: {candidate.heading_path}")

    if candidate.url:
        lines.append(f"URL: {candidate.url}")
    elif candidate.filename:
        page = candidate.page_start
        suffix = f" (page {page})" if page else ""
        lines.append(f"File: {candidate.filename}{suffix}")

    return "\n".join(lines)


def build_context(
    candidates: list[Candidate],
    *,
    max_tokens: int | None = None,
    limit: int | None = None,
) -> BuiltContext:
    """Numbers the top candidates [1]..[n] and stays inside the token budget."""
    settings = get_settings()
    budget = max_tokens if max_tokens is not None else settings.rag_max_context_tokens
    keep = limit if limit is not None else settings.rag_context_k

    built = BuiltContext()
    blocks: list[str] = []
    used = 0

    for candidate in candidates[:keep]:
        header = _source_header(candidate)
        body = f"{header}\n\n{candidate.text}" if header else candidate.text
        # Numbered by position in the FINAL list, so the ids the model sees are
        # contiguous even if a later candidate is dropped for budget.
        block = f'<source id="{len(blocks) + 1}">\n{body}\n</source>'

        cost = count_tokens(block)
        if blocks and used + cost > budget:
            # Lowest-ranked first: candidates arrive best-first, so everything
            # after this point is less relevant than what is already in.
            built.dropped = len(candidates[:keep]) - len(blocks)
            break

        blocks.append(block)
        built.candidates.append(candidate)
        used += cost

    built.text = "\n\n".join(blocks)
    built.tokens = used
    return built
