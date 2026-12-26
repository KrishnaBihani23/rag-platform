"""Test groups 2, 3, 4, 6: reranker, context, conversation handling, citations.

All pure logic - no database, no network - which is why none of them is marked
`db`.
"""

from __future__ import annotations

import pytest

from app.modules.generation.citations import (
    FALLBACK_ANSWER,
    validate_citations,
)
from app.modules.generation.condense import condense_question
from app.modules.generation.context import build_context
from app.modules.generation.llm import ChatMessage, FakeLLM
from app.modules.generation.smalltalk import detect_smalltalk
from app.modules.retrieval.rerank import NoopReranker, Reranker
from tests.rag.conftest import make_candidate

# --- group 2: the reranker interface -------------------------------


def test_noop_reranker_keeps_the_fusion_order() -> None:
    """The control arm: the order must be untouched, and rerank_score must still
    be populated so downstream code has one field to read."""
    candidates = [make_candidate(text_=f"chunk {i}") for i in range(4)]
    for position, candidate in enumerate(candidates):
        candidate.rrf_score = 1.0 - position * 0.1

    ordered = NoopReranker().rerank("anything", candidates)

    assert [c.text for c in ordered] == [f"chunk {i}" for i in range(4)]
    assert [c.rerank_score for c in ordered] == [c.rrf_score for c in candidates]


def test_the_reranker_interface_reports_timing_and_model() -> None:
    reranker: Reranker = NoopReranker()
    outcome = reranker.rerank_timed("q", [make_candidate()])
    assert outcome.model == "noop"
    assert outcome.rerank_ms >= 0
    assert outcome.best_score is not None


def test_reranking_an_empty_candidate_list_is_safe() -> None:
    outcome = NoopReranker().rerank_timed("q", [])
    assert outcome.candidates == []
    assert outcome.best_score is None


# --- group 3: the context builder -------------------------------------


def test_context_numbers_wraps_and_labels_each_source() -> None:
    candidates = [
        make_candidate(
            text_="Fee is 45000.",
            title="Prospectus",
            heading_path="Courses > Java",
            filename="prospectus.docx",
            page_start=3,
        ),
        make_candidate(
            text_="Batches run on weekends.",
            title="Website",
            heading_path="Admissions",
            filename=None,
            url="https://demo.example/admissions",
        ),
    ]

    built = build_context(candidates, max_tokens=3000, limit=5)

    assert built.source_count == 2
    assert '<source id="1">' in built.text
    assert '<source id="2">' in built.text
    assert built.text.count("</source>") == 2
    # Provenance a reader can check.
    assert "Title: Prospectus" in built.text
    assert "Section: Courses > Java" in built.text
    assert "File: prospectus.docx (page 3)" in built.text
    assert "URL: https://demo.example/admissions" in built.text
    assert "Fee is 45000." in built.text


def test_context_respects_the_token_budget_and_drops_the_lowest_ranked() -> None:
    """Candidates arrive best-first, so what gets dropped must be the tail."""
    long_text = " ".join(["word"] * 400)
    candidates = [make_candidate(text_=f"{n} {long_text}") for n in range(5)]

    built = build_context(candidates, max_tokens=900, limit=5)

    assert built.source_count < 5
    assert built.dropped == 5 - built.source_count
    assert built.tokens <= 900
    # The first candidate is always kept; the last is the first to go.
    assert built.candidates[0] is candidates[0]
    assert candidates[-1] not in built.candidates


def test_context_keeps_at_least_one_source_even_if_oversized() -> None:
    """An answer with one over-budget source beats no answer at all."""
    huge = make_candidate(text_=" ".join(["word"] * 5000))
    built = build_context([huge], max_tokens=100, limit=5)
    assert built.source_count == 1


def test_context_honours_the_k_limit() -> None:
    candidates = [make_candidate(text_=f"chunk {i}") for i in range(10)]
    built = build_context(candidates, max_tokens=10_000, limit=3)
    assert built.source_count == 3


# --- group 4: smalltalk and condensing ------------------------------------


@pytest.mark.parametrize(
    "message",
    ["hi", "Hello!", "hey", "namaste", "Good morning", "HI THERE", "hello sir"],
)
def test_greetings_are_smalltalk(message: str) -> None:
    match = detect_smalltalk(message, {})
    assert match is not None and match.kind == "greeting"


@pytest.mark.parametrize("message", ["thanks", "thank you", "dhanyavad", "ok thanks", "tysm"])
def test_thanks_is_smalltalk(message: str) -> None:
    match = detect_smalltalk(message, {})
    assert match is not None and match.kind == "thanks"


@pytest.mark.parametrize("message", ["ok", "theek hai", "got it", "achha"])
def test_acknowledgements_are_smalltalk(message: str) -> None:
    assert detect_smalltalk(message, {}) is not None


@pytest.mark.parametrize("message", ["bye", "alvida", "good night"])
def test_farewells_are_smalltalk(message: str) -> None:
    match = detect_smalltalk(message, {})
    assert match is not None and match.kind == "farewell"


@pytest.mark.parametrize(
    "message",
    [
        "hi, what are the fees?",
        "hello can you tell me about the java course",
        "What is the fee for Full Stack Java?",
        "thanks but what about instalments",
        "ok so how long is the data science course",
    ],
)
def test_a_greeting_with_a_question_attached_is_not_smalltalk(message: str) -> None:
    """The greeting is not what the user wants; the question is."""
    assert detect_smalltalk(message, {}) is None


def test_smalltalk_replies_come_from_the_bot_configuration() -> None:
    config = {
        "welcome_message": "Namaste! Demo Tech Academy mein aapka swagat hai.",
        "thanks_message": "Khushi hui madad karke!",
    }
    assert detect_smalltalk("hi", config).reply == config["welcome_message"]  # type: ignore[union-attr]
    assert detect_smalltalk("thanks", config).reply == config["thanks_message"]  # type: ignore[union-attr]


async def test_condense_is_skipped_without_history() -> None:
    """The first message is already standalone; calling the model to be told so
    would add latency to the most common path."""
    llm = FakeLLM()
    result = await condense_question(llm, [], "What is the fee?")
    assert result is None
    assert llm.calls == []


async def test_condense_runs_with_history_and_uses_the_last_turns() -> None:
    llm = FakeLLM()
    history = [
        ChatMessage(role="user", content="What is the fee for Full Stack Java?"),
        ChatMessage(role="assistant", content="It is 45000 rupees [1]."),
    ]

    result = await condense_question(llm, history, "Can I pay it in instalments?")

    assert result is not None and result.startswith("condensed:")
    assert len(llm.calls) == 1
    prompt = llm.calls[0][-1].content
    assert "Full Stack Java" in prompt
    assert "Latest message: Can I pay it in instalments?" in prompt


async def test_condense_memory_is_limited_to_three_turns() -> None:
    """A long conversation must not grow the prompt without bound."""
    llm = FakeLLM()
    history = []
    for n in range(10):
        history.append(ChatMessage(role="user", content=f"question {n}"))
        history.append(ChatMessage(role="assistant", content=f"answer {n}"))

    await condense_question(llm, history, "and that one?", turns=3)

    prompt = llm.calls[0][-1].content
    assert "question 9" in prompt
    assert "question 7" in prompt
    # Older turns are outside the window.
    assert "question 6" not in prompt
    assert "question 0" not in prompt


async def test_a_failed_condense_falls_back_to_the_original() -> None:
    """Degraded retrieval beats a failed request."""
    llm = FakeLLM(mode="error")
    history = [ChatMessage(role="user", content="earlier")]
    assert await condense_question(llm, history, "and this?") is None


# --- group 6: citation validation ----------------------------------------------


def test_valid_citations_are_kept_and_mapped_to_sources() -> None:
    candidates = [
        make_candidate(text_="Fee is 45000 rupees.", title="Prospectus", page_start=3),
        make_candidate(
            text_="The course runs six months.",
            title="Website",
            url="https://demo.example/courses",
            filename=None,
        ),
    ]

    result = validate_citations(
        "The fee is 45000 rupees [1]. It runs for six months [2].", candidates
    )

    assert result.answer_status == "answered"
    assert [c.n for c in result.citations] == [1, 2]
    assert result.citations[0].title == "Prospectus"
    assert result.citations[0].page_start == 3
    assert result.citations[1].url == "https://demo.example/courses"
    assert result.citations[0].snippet.startswith("Fee is 45000")
    assert len(result.cited_chunk_ids) == 2


def test_markers_pointing_at_missing_sources_are_removed() -> None:
    """A wrong pointer is worse than none: it looks checkable and is not."""
    candidates = [make_candidate(text_="Fee is 45000 rupees.")]

    result = validate_citations(
        "The fee is 45000 rupees [1]. The hostel costs extra [7].", candidates
    )

    assert "[7]" not in result.text
    assert "[1]" in result.text
    assert [c.n for c in result.citations] == [1]
    assert result.changed is True


def test_valid_markers_are_renumbered_in_order_of_first_use() -> None:
    """[3] then [1] of four sources becomes [1] then [2], so the cards a reader
    sees are numbered 1 and 2 rather than 3 and 1."""
    candidates = [make_candidate(text_=f"chunk {i}") for i in range(4)]

    result = validate_citations("First fact [3]. Second fact [1]. Third fact [3].", candidates)

    assert result.text == "First fact [1]. Second fact [2]. Third fact [1]."
    assert [c.n for c in result.citations] == [1, 2]
    # Mapped back to the right chunks: [3] -> source index 2, [1] -> index 0.
    assert result.citations[0].snippet.startswith("chunk 2")
    assert result.citations[1].snippet.startswith("chunk 0")


def test_a_combined_marker_is_split_and_renumbered() -> None:
    candidates = [make_candidate(text_=f"chunk {i}") for i in range(3)]
    result = validate_citations("Both apply [2, 3].", candidates)
    assert result.text == "Both apply [1][2]."
    assert [c.n for c in result.citations] == [1, 2]


def test_an_uncited_factual_answer_becomes_the_fallback() -> None:
    """The dangerous case: this is exactly what a hallucination looks like."""
    candidates = [make_candidate()]

    result = validate_citations(
        "The Full Stack Java course costs 45000 rupees and runs for six months.",
        candidates,
    )

    assert result.text == FALLBACK_ANSWER
    assert result.answer_status == "no_info"
    assert result.status_reason == "uncited_answer"
    assert result.citations == []
    assert result.changed is True


def test_the_fallback_itself_is_not_flagged_as_uncited() -> None:
    """It states no facts, so having no citations is correct, not suspicious."""
    result = validate_citations(FALLBACK_ANSWER, [make_candidate()])

    assert result.text == FALLBACK_ANSWER
    assert result.answer_status == "no_info"
    assert result.status_reason is None


def test_a_short_acknowledgement_is_not_forced_into_the_fallback() -> None:
    """Not every uncited sentence is a fabricated fact."""
    result = validate_citations("Sure, happy to help.", [make_candidate()])
    assert result.text == "Sure, happy to help."
    assert result.answer_status == "answered"


def test_a_custom_fallback_is_used_when_configured() -> None:
    result = validate_citations(
        "The fee is 45000 rupees with no citation at all here.",
        [make_candidate()],
        fallback="Please call us on 020 1234 5678.",
    )
    assert result.text == "Please call us on 020 1234 5678."
    assert result.answer_status == "no_info"


def test_removing_a_marker_does_not_leave_stray_punctuation() -> None:
    candidates = [make_candidate(text_="Fee is 45000 rupees.")]
    result = validate_citations("The fee is 45000 rupees [1] [9].", candidates)
    assert "  " not in result.text
    assert result.text == "The fee is 45000 rupees [1]."
