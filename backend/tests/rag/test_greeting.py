"""The greeting prefix: "Hello! The fee for Data Science is 68,000 rupees [1]."

Measured on the demo tenant before this was fixed: 19 of 26 first answers opened
with a greeting, with no conversation history at all. The prompt never forbade
it and the default tone asks for warmth, so the model greeted on every turn - and
a visitor who asks four questions was greeted four times.

answer_v2 says not to. These tests cover the safety net for when it does anyway,
and the rule that a user who greets first is greeted back.
"""

from __future__ import annotations

import pytest

from app.modules.generation.citations import (
    strip_greeting,
    user_greeted,
    validate_citations,
)
from app.modules.generation.prompt import PROMPT_VERSION, load_prompt
from tests.rag.conftest import make_candidate

# --- the prompt itself ------------------------------------------------------------


def test_the_shipped_prompt_forbids_greeting() -> None:
    text = load_prompt()
    assert PROMPT_VERSION == "answer_v2"
    assert "Do not greet" in text
    assert "Never start with Hello" in text


def test_the_old_prompt_is_kept_for_reading_old_answers() -> None:
    """Messages are stamped with the version that produced them."""
    assert "Do not greet" not in load_prompt("answer_v1")


# --- stripping --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Hello! The fee is 68,000 rupees.", "The fee is 68,000 rupees."),
        ("Hi, the course runs for 8 months.", "the course runs for 8 months."),
        ("Hey! Weekend batches run on Saturday.", "Weekend batches run on Saturday."),
        ("Namaste! Admissions open in June.", "Admissions open in June."),
        ("Namaskar, the fee is 52,000.", "the fee is 52,000."),
        ("Hello there! Here are the timings.", "Here are the timings."),
        ("Hello sir, the fee is 45,000.", "the fee is 45,000."),
        ("Hiii!! The batch starts Monday.", "The batch starts Monday."),
        # Leading whitespace is what a streamed answer actually arrives with.
        ("  Hello!  The fee is 45,000.", "The fee is 45,000."),
    ],
)
def test_a_leading_greeting_is_removed(answer: str, expected: str) -> None:
    text, stripped = strip_greeting(answer)
    assert text == expected
    assert stripped is True


@pytest.mark.parametrize(
    "answer",
    [
        # The word appears mid-sentence: it is the answer, not a greeting.
        "We say hello to every new batch on day one.",
        "The trainer will greet you and say hello before the session.",
        # "Hello" with no punctuation after it is part of a sentence.
        "Hello World is the first program you write in the Java course.",
        # A real answer that merely begins with a similar-looking word.
        "Highlights of the course include three live projects.",
        "History of the institute: founded in 2016.",
        # The fallback must pass through untouched.
        "I don't have that information. You can contact the institute directly for details.",
    ],
)
def test_text_that_only_looks_like_a_greeting_is_left_alone(answer: str) -> None:
    text, stripped = strip_greeting(answer)
    assert text == answer
    assert stripped is False


def test_an_answer_that_is_nothing_but_a_greeting_is_left_alone() -> None:
    """Stripping it would leave an empty answer, which is worse than a greeting."""
    text, stripped = strip_greeting("Hello!")
    assert text == "Hello!"
    assert stripped is False


def test_only_one_greeting_is_removed() -> None:
    """Two greetings is a different kind of broken; eating content to fix it
    would be worse than leaving the second one."""
    text, stripped = strip_greeting("Hello! Hi! The fee is 45,000.")
    assert stripped is True
    assert text == "Hi! The fee is 45,000."


# --- when the user greeted first -----------------------------------------------------


@pytest.mark.parametrize(
    "message",
    ["hi", "Hello!", "hey there", "Namaste", "Good morning", "hi, what are the fees?"],
)
def test_a_user_who_greets_is_recognised(message: str) -> None:
    assert user_greeted(message) is True


@pytest.mark.parametrize(
    "message",
    ["What is the fee?", "Highlights of the course?", "", "history of the institute"],
)
def test_a_user_who_did_not_greet_is_recognised(message: str) -> None:
    assert user_greeted(message) is False


# --- through citation validation ------------------------------------------------------


def test_validation_strips_the_greeting_and_counts_it() -> None:
    candidates = [make_candidate(text_="The fee is 45000 rupees.")]
    result = validate_citations(
        "Hello! The fee is 45,000 rupees [1].",
        candidates,
        user_message="What is the fee?",
    )
    assert result.text == "The fee is 45,000 rupees [1]."
    assert result.greeting_stripped is True
    assert result.changed is True
    assert result.answer_status == "answered"
    assert len(result.citations) == 1


def test_validation_keeps_the_greeting_when_the_user_greeted() -> None:
    candidates = [make_candidate(text_="The fee is 45000 rupees.")]
    result = validate_citations(
        "Hello! The fee is 45,000 rupees [1].",
        candidates,
        user_message="hi, what are the fees?",
    )
    assert result.text == "Hello! The fee is 45,000 rupees [1]."
    assert result.greeting_stripped is False


def test_validation_without_a_user_message_still_strips() -> None:
    """The callers that do not pass one are the eval runner and old tests; a
    greeting is wrong there too."""
    result = validate_citations(
        "Hello! The fee is 45,000 rupees [1].",
        [make_candidate()],
    )
    assert result.text == "The fee is 45,000 rupees [1]."
    assert result.greeting_stripped is True


def test_stripping_does_not_rescue_an_uncited_answer() -> None:
    """The no-citation guard still fires on what is left."""
    result = validate_citations(
        "Hello! The fee is definitely 99,000 rupees and includes a laptop.",
        [make_candidate()],
        user_message="What is the fee?",
    )
    assert result.answer_status == "no_info"
    assert result.status_reason == "uncited_answer"
