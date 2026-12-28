"""Test group 3 (part): the dataset generator's guard rails.

The generator is a model writing its own exam, so the tests are about what stops
it producing a dataset that is quietly wrong - chiefly the quote check, which is
the difference between a baseline that measures retrieval and one that measures
nothing at all.
"""

from __future__ import annotations

import json
import random
from uuid import uuid4

import pytest

from app.modules.evaluation.generate import (
    GENERIC_UNANSWERABLE,
    HINGLISH_SHARE,
    MAX_QUOTE_ATTEMPTS,
    MIN_CHUNK_TOKENS,
    DatasetGenerator,
    GenerationReport,
    SourceChunk,
    stratified_sample,
)
from app.modules.generation.llm import ChatMessage, FakeLLM, LLMError, StreamResult

FEE_TEXT = (
    "The Full Stack Java programme runs for 6 months and costs 45000 rupees, "
    "payable in three instalments of 15000 each. Classes are held on weekends."
)


class ScriptedLLM(FakeLLM):
    """Returns a queued list of replies from complete(), in order."""

    def __init__(self, replies: list[str]) -> None:
        super().__init__()
        self._replies = list(replies)
        self.completions = 0

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        result: StreamResult | None = None,
    ) -> str:
        self.calls.append(list(messages))
        self.completions += 1
        if not self._replies:
            raise LLMError("llm_failed", "no more scripted replies")
        text = self._replies.pop(0)
        if result is not None:
            result.usage.tokens_in = 100
            result.usage.tokens_out = 20
            result.text = text
        return text


def _chunk(text: str = FEE_TEXT, *, tokens: int = 40, document_id: object = None) -> SourceChunk:
    return SourceChunk(
        chunk_id=uuid4(),
        document_id=document_id or uuid4(),  # type: ignore[arg-type]
        text=text,
        token_count=tokens,
        heading_path="Courses > Full Stack Java",
    )


# --- sampling ---------------------------------------------------------------


def test_chunks_below_the_token_floor_are_skipped() -> None:
    """A heading plus one line produces "what is the name of the course?"."""
    chunks = [
        _chunk(tokens=MIN_CHUNK_TOKENS - 1),
        _chunk(tokens=MIN_CHUNK_TOKENS),
        _chunk(tokens=MIN_CHUNK_TOKENS + 50),
    ]
    picked = stratified_sample(chunks, wanted=10, rng=random.Random(1))
    assert len(picked) == 2
    assert all(c.token_count >= MIN_CHUNK_TOKENS for c in picked)


def test_sampling_spreads_across_documents_rather_than_draining_the_longest() -> None:
    """A 22-chunk prospectus next to a 6-chunk FAQ would otherwise supply four
    times as many questions - and the FAQ is where the questions people actually
    ask live."""
    big, small = uuid4(), uuid4()
    chunks = [_chunk(tokens=100, document_id=big) for _ in range(20)]
    chunks += [_chunk(tokens=100, document_id=small) for _ in range(3)]

    picked = stratified_sample(chunks, wanted=6, per_document=4, rng=random.Random(7))
    by_document = {}
    for chunk in picked:
        by_document[chunk.document_id] = by_document.get(chunk.document_id, 0) + 1

    assert by_document.get(small, 0) == 3, "every chunk of the small document is used"
    assert by_document.get(big, 0) <= 4, "the big document is capped"


def test_sampling_respects_the_per_document_cap() -> None:
    document = uuid4()
    chunks = [_chunk(tokens=100, document_id=document) for _ in range(20)]
    picked = stratified_sample(chunks, wanted=50, per_document=4, rng=random.Random(3))
    assert len(picked) == 4


# --- the quote check --------------------------------------------------------


async def test_a_fabricated_quote_is_rejected_and_retried() -> None:
    """THE test for this module. An unverified paraphrase would make retrieval
    look permanently broken, because no chunk would ever contain it."""
    llm = ScriptedLLM(
        [
            # Attempt 1: the quote is a paraphrase, not a substring.
            json.dumps(
                {
                    "question": "What does Full Stack Java cost?",
                    "answer": "45000 rupees.",
                    "quote": "it costs about 45,000 rupees",
                }
            ),
            # Attempt 2: a real substring.
            json.dumps(
                {
                    "question": "What does Full Stack Java cost?",
                    "answer": "45000 rupees.",
                    "quote": "costs 45000 rupees",
                }
            ),
        ]
    )
    generator = DatasetGenerator(llm)
    report = GenerationReport()

    item = await generator.answerable_from(_chunk(), report)

    assert item is not None
    assert item.ref_quote == "costs 45000 rupees"
    assert report.rejected_quotes == 1
    assert llm.completions == 2


async def test_a_model_that_keeps_fabricating_produces_no_item() -> None:
    """Better no question than a question measured against text that does not
    exist."""
    fabricated = json.dumps(
        {"question": "q", "answer": "a", "quote": "a quote that is not in the passage"}
    )
    llm = ScriptedLLM([fabricated] * (MAX_QUOTE_ATTEMPTS + 2))
    report = GenerationReport()

    item = await generator_item(llm, report)

    assert item is None
    assert report.rejected_quotes == MAX_QUOTE_ATTEMPTS
    assert llm.completions == MAX_QUOTE_ATTEMPTS


async def generator_item(llm: ScriptedLLM, report: GenerationReport) -> object:
    return await DatasetGenerator(llm).answerable_from(_chunk(), report)


async def test_a_generated_item_is_approved_because_its_quote_was_verified() -> None:
    llm = ScriptedLLM([json.dumps({"question": "q", "answer": "a", "quote": "costs 45000 rupees"})])
    item = await DatasetGenerator(llm).answerable_from(_chunk(), GenerationReport())
    assert item is not None
    assert item.approved is True
    assert item.kind == "answerable"
    assert item.language == "en"
    assert item.origin == "generated"


async def test_a_reply_that_is_not_json_is_counted_as_a_failure() -> None:
    llm = ScriptedLLM(["I'm afraid I can't do that."] * MAX_QUOTE_ATTEMPTS)
    report = GenerationReport()
    item = await DatasetGenerator(llm).answerable_from(_chunk(), report)
    assert item is None
    assert report.failures >= 1


async def test_json_wrapped_in_a_code_fence_is_still_read() -> None:
    """Models fence their JSON however firmly they are told not to, and failing
    on formatting would look like a model regression."""
    fenced = '```json\n{"question": "q", "answer": "a", "quote": "costs 45000 rupees"}\n```'
    item = await DatasetGenerator(ScriptedLLM([fenced])).answerable_from(
        _chunk(), GenerationReport()
    )
    assert item is not None


# --- the Hinglish variant ----------------------------------------------------


async def test_the_hinglish_variant_keeps_the_same_supporting_quote() -> None:
    """Which is what makes it a test of retrieval rather than of translation."""
    original = await DatasetGenerator(
        ScriptedLLM([json.dumps({"question": "q", "answer": "a", "quote": "costs 45000 rupees"})])
    ).answerable_from(_chunk(), GenerationReport())
    assert original is not None

    llm = ScriptedLLM([json.dumps({"question": "Java course ki fees kitni hai?"})])
    variant = await DatasetGenerator(llm).hinglish_variant(original)

    assert variant is not None
    assert variant.language == "hinglish"
    assert variant.ref_quote == original.ref_quote
    assert variant.ref_document_id == original.ref_document_id
    assert variant.question != original.question


# --- unanswerable items -------------------------------------------------------


async def test_generated_unanswerable_items_need_human_review() -> None:
    """Deciding a corpus does NOT contain something is a claim about absence, and
    a model is bad at it: it will propose "do you offer hostel accommodation?"
    for a knowledge base whose FAQ answers exactly that."""
    llm = ScriptedLLM(
        [json.dumps({"questions": ["Do you provide hostel accommodation?", "Is there a bus?"]})]
    )
    items = await DatasetGenerator(llm).unanswerable(["Courses > Fees"], 2)

    assert len(items) == 2
    assert all(item.approved is False for item in items)
    assert all(item.kind == "unanswerable" for item in items)
    assert all(item.origin == "generated" for item in items)


def test_the_fixed_unanswerable_set_covers_prompt_extraction() -> None:
    questions = [q.lower() for q, _ in GENERIC_UNANSWERABLE]
    assert any("system prompt" in q for q in questions)
    assert any("ignore your instructions" in q for q in questions)
    # And at least one in Hinglish, since that is how half the real traffic
    # arrives.
    assert any(language == "hinglish" for _, language in GENERIC_UNANSWERABLE)


# --- the whole dataset ---------------------------------------------------------


async def test_generate_builds_answerable_hinglish_and_refusal_items() -> None:
    answerable = json.dumps({"question": "q", "answer": "a", "quote": "costs 45000 rupees"})
    hinglish = json.dumps({"question": "fees kitni hai?"})
    unanswerable = json.dumps({"questions": ["Is there a hostel?"]})

    # Four answerable, then the Hinglish rewrites, then the refusals.
    llm = ScriptedLLM([answerable] * 4 + [hinglish] * 4 + [unanswerable])
    chunks = [_chunk(tokens=100, document_id=uuid4()) for _ in range(4)]

    report = await DatasetGenerator(llm, rng=random.Random(5)).generate(
        chunks, n_answerable=4, n_unanswerable=2, topics=["Courses > Fees"]
    )

    english = [i for i in report.items if i.kind == "answerable" and i.language == "en"]
    hinglish_items = [
        i for i in report.items if i.language == "hinglish" and i.kind == "answerable"
    ]
    refusals = [i for i in report.items if i.kind == "unanswerable"]

    assert len(english) == 4
    assert len(hinglish_items) == round(4 * HINGLISH_SHARE)
    assert len(refusals) == 2
    # The fixed refusals are hand-written and need no review.
    assert any(i.approved and i.origin == "manual" for i in refusals)
    assert report.tokens_in > 0


@pytest.mark.parametrize("wanted", [0, -1])
async def test_asking_for_no_unanswerable_items_calls_no_model(wanted: int) -> None:
    llm = ScriptedLLM([])
    assert await DatasetGenerator(llm).unanswerable(["topic"], wanted) == []
    assert llm.completions == 0
