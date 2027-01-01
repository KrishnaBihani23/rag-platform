"""Verifying a citation without leaving the page, and copy that fits the customer.

Two unrelated things found in the same test session:

  * A citation card showed a 200-character snippet, which was not enough to check
    a number against its own sentence - the fee was visible and the year was not.
  * The welcome message talked about "batch timings", which is right for a
    coaching class and wrong for a college, and it is the first sentence anyone
    reads.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.core.tenancy import tenant_session
from app.modules.ingestion.models import Chunk, Document, KnowledgeBase, Source
from app.modules.retrieval.hybrid import LOW_QUALITY_FLAG
from app.modules.widget.config import LEGACY_DEFAULT_WELCOME, WidgetConfig
from app.modules.widget.defaults import (
    DEFAULT_INSTITUTE_TYPE,
    INSTITUTE_TYPES,
    default_suggested_questions,
    default_welcome,
)

pytestmark = pytest.mark.db


async def _a_chunk(tenant_id: UUID, *, text: str, flags: list[str] | None = None) -> UUID:
    async with tenant_session(tenant_id) as session:
        kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.tenant_id == tenant_id))
        assert kb is not None
        # A real source row: documents carry a composite FK to (source, tenant),
        # which is the whole point of that constraint.
        source = await session.scalar(select(Source).where(Source.kb_id == kb.id).limit(1))
        if source is None:
            source = Source(
                tenant_id=tenant_id,
                kb_id=kb.id,
                type="website",
                url="https://example-pict.edu/",
                crawl_config={"start_url": "https://example-pict.edu/"},
                status="ready",
            )
            session.add(source)
            await session.flush()

        document = Document(
            tenant_id=tenant_id,
            kb_id=kb.id,
            source_id=source.id,
            url="https://example-pict.edu/fee-structure",
            canonical_url="https://example-pict.edu/fee-structure",
            filename=None,
            title="Fee Structure",
            content_hash="abc",
            metadata_={"kind": "html"},
            status="indexed",
            version=1,
        )
        session.add(document)
        await session.flush()
        chunk = Chunk(
            tenant_id=tenant_id,
            kb_id=kb.id,
            document_id=document.id,
            ordinal=0,
            heading_path="Fee Structure",
            text=text,
            token_count=40,
            embedding=None,
            metadata_={"page_start": 2, "source_type": "website"},
            flags=flags or [],
            index_version=kb.active_index_version,
        )
        session.add(chunk)
        await session.flush()
        return chunk.id


# --- D1: the full text of a cited chunk -------------------------------------


async def test_a_citation_can_be_expanded_to_the_whole_chunk(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    long_text = (
        "The tuition fee for Computer Engineering is Rs. 1,25,000 per year for the "
        "open category in the academic year 2027-28. "
    ) * 6
    chunk_id = await _a_chunk(UUID(owner["tenant_id"]), text=long_text)

    response = await api.get(f"/api/v1/chunks/{chunk_id}")
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["text"] == long_text
    assert len(body["text"]) > 200, "the snippet length was the problem"
    assert body["title"] == "Fee Structure"
    assert body["url"] == "https://example-pict.edu/fee-structure"
    assert body["page_start"] == 2
    assert body["low_quality"] is False


async def test_a_chunk_that_could_not_be_read_is_labelled_rather_than_hidden(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    """The owner needs to SEE that a file came out badly."""
    chunk_id = await _a_chunk(
        UUID(owner["tenant_id"]),
        text="xqzf mnbvt plkjh wrtyu zxcvb qwert",
        flags=[LOW_QUALITY_FLAG],
    )
    body = (await api.get(f"/api/v1/chunks/{chunk_id}")).json()
    assert body["low_quality"] is True
    assert LOW_QUALITY_FLAG in body["flags"]


async def test_another_tenants_chunk_is_invisible_rather_than_forbidden(
    api: AsyncClient, origin_headers: dict[str, str], owner: dict[str, Any]
) -> None:
    """404, not 403: a 403 would confirm the id exists."""
    chunk_id = await _a_chunk(UUID(owner["tenant_id"]), text="Our fee structure for 2027.")

    from tests.ingestion.helpers import signup_owner

    stranger = await signup_owner(api, origin_headers, email="stranger-pict@example.com")
    assert stranger["tenant_id"] != owner["tenant_id"]

    response = await api.get(f"/api/v1/chunks/{chunk_id}")
    assert response.status_code == 404, response.text


async def test_a_chunk_id_that_does_not_exist_is_a_404(
    api: AsyncClient, owner: dict[str, Any]
) -> None:
    response = await api.get(f"/api/v1/chunks/{uuid4()}")
    assert response.status_code == 404


def test_the_citation_carries_enough_text_for_the_widget_to_expand_it() -> None:
    """The visitor is on someone else's page; a second round trip there is a
    second chance to fail."""
    from app.modules.generation.citations import EXPANDED_CHARS, SNIPPET_CHARS

    assert EXPANDED_CHARS == 1000
    assert EXPANDED_CHARS > SNIPPET_CHARS


# --- D2: copy that fits the institute ----------------------------------------


@pytest.mark.parametrize("institute_type", INSTITUTE_TYPES)
def test_every_institute_type_has_a_welcome_and_four_questions(institute_type: str) -> None:
    welcome = default_welcome(institute_type, "PICT")
    assert "PICT" in welcome
    assert "{" not in welcome, "the template must be filled, not shown"
    questions = default_suggested_questions(institute_type)
    assert len(questions) == 4
    assert all(question.endswith("?") for question in questions)


def test_a_college_is_never_told_about_batch_timings() -> None:
    """A batch IS the product at a coaching class and means nothing at a college."""
    assert "batch" not in default_welcome("college", "PICT").lower()
    assert not any("batch" in q.lower() for q in default_suggested_questions("college"))
    # ...and a coaching class still gets it, because there it is the right word.
    assert "batch" in default_welcome("coaching", "Acme").lower()


def test_a_new_bot_defaults_to_a_college() -> None:
    assert DEFAULT_INSTITUTE_TYPE == "college"
    assert WidgetConfig().institute_type == "college"


def test_an_unknown_institute_type_falls_back_rather_than_breaking() -> None:
    assert default_welcome("spaceship", "PICT") == default_welcome("college", "PICT")
    assert default_welcome(None, "PICT") == default_welcome("college", "PICT")


def test_a_welcome_the_owner_wrote_is_never_replaced() -> None:
    config = WidgetConfig(welcome_message="Namaste! Poochiye kuch bhi.", institute_type="college")
    assert config.effective_welcome("PICT") == "Namaste! Poochiye kuch bhi."


def test_the_old_shipped_default_counts_as_never_customised() -> None:
    """An owner who never touched the field should get the better copy, and that
    is only knowable by recognising the string nobody chose."""
    config = WidgetConfig(welcome_message=LEGACY_DEFAULT_WELCOME, institute_type="college")
    assert config.effective_welcome("PICT") != LEGACY_DEFAULT_WELCOME
    assert "PICT" in config.effective_welcome("PICT")


def test_suggested_questions_the_owner_chose_are_never_replaced() -> None:
    config = WidgetConfig(suggested_questions=["Where is the campus?"])
    assert config.effective_suggested_questions() == ["Where is the campus?"]


def test_the_public_config_shows_the_effective_copy() -> None:
    public = WidgetConfig(institute_type="college").public_fields(
        institute_name="PICT", status="live"
    )
    assert "PICT" in public["welcome_message"]
    assert len(public["suggested_questions"]) == 4


def test_the_institute_name_and_aliases_are_configurable_and_bounded() -> None:
    config = WidgetConfig(
        institute_name="PICT", institute_aliases=["Pune Institute of Computer Technology", ""]
    )
    assert config.institute_name == "PICT"
    assert config.institute_aliases == ["Pune Institute of Computer Technology"]

    with pytest.raises(ValueError, match="At most 5"):
        WidgetConfig(institute_aliases=[f"name {n}" for n in range(6)])
