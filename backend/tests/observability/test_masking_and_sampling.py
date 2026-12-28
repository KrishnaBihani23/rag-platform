"""Test group 2 (part): what may leave for a third party, and when.

These two rules are the ones with consequences outside this codebase. Masking
decides what a vendor stores about a visitor; sampling decides whether a reported
failure can be investigated at all.
"""

from __future__ import annotations

import pytest

from app.core.config import get_settings
from app.core.observability.masking import MAX_FIELD_CHARS, found_patterns, mask, mask_text
from app.core.observability.sampling import TraceOutcome, roll, should_trace

# --- masking ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected_label"),
    [
        # Indian mobile numbers, in the forms people actually write them.
        ("call me on 9876543210", "[PHONE]"),
        ("call me on +91 9876543210", "[PHONE]"),
        ("call me on +919876543210", "[PHONE]"),
        ("call me on 98765 43210", "[PHONE]"),
        ("call me on 0091-9876543210", "[PHONE]"),
        # Email.
        ("write to admissions@demotech.example", "[EMAIL]"),
        ("write to first.last+tag@sub.demotech.co.in", "[EMAIL]"),
        # Aadhaar, grouped and ungrouped.
        ("my aadhaar is 2345 6789 0123", "[AADHAAR]"),
        ("my aadhaar is 234567890123", "[AADHAAR]"),
        ("my aadhaar is 2345-6789-0123", "[AADHAAR]"),
        # PAN.
        ("pan ABCDE1234F please", "[PAN]"),
    ],
)
def test_personal_data_is_replaced_with_a_label(raw: str, expected_label: str) -> None:
    masked = mask_text(raw)
    assert expected_label in masked
    # The identifying digits themselves are gone, not merely annotated.
    assert not any(token in masked for token in ("9876543210", "234567890123", "ABCDE1234F"))
    assert "@demotech" not in masked


def test_a_message_can_contain_several_kinds_at_once() -> None:
    raw = "I am Priya, 9876543210, priya@example.com, aadhaar 2345 6789 0123, PAN ABCDE1234F"
    masked = mask_text(raw)

    assert "[PHONE]" in masked
    assert "[EMAIL]" in masked
    assert "[AADHAAR]" in masked
    assert "[PAN]" in masked
    assert found_patterns(masked) == set(), "the masked text must itself be clean"


@pytest.mark.parametrize(
    "raw",
    [
        # The facts the traces exist to explain must survive. A fee, a duration,
        # a year and a page number are all digit runs, and masking them would
        # make a trace useless for the thing it is for.
        "The Full Stack Java course costs 45000 rupees",
        "The fee for 2026 is 52000",
        "page 12 of the prospectus",
        "the course runs for 8 months",
        "instalments of 15000 each",
        "there are 1200 students",
    ],
)
def test_the_numbers_an_answer_is_made_of_are_left_alone(raw: str) -> None:
    assert mask_text(raw) == raw


def test_a_twelve_digit_id_is_masked_even_though_it_is_probably_not_an_aadhaar() -> None:
    """Over-redaction is the intended bias: a masked row id costs a little
    debugging convenience, an un-masked Aadhaar number is an incident."""
    assert "[AADHAAR]" in mask_text("row 234567890123 failed")


def test_masking_recurses_through_the_payload_but_not_into_keys() -> None:
    payload = {
        "question": "ring me on 9876543210",
        "sources": [{"text": "mail us at a@b.example"}, {"text": "fee is 45000"}],
        "count": 3,
        "9876543210": "a key is our own field name, not content",
    }
    masked = mask(payload)

    assert masked["question"] == "ring me on [PHONE]"
    assert masked["sources"][0]["text"] == "mail us at [EMAIL]"
    assert masked["sources"][1]["text"] == "fee is 45000"
    assert masked["count"] == 3
    assert "9876543210" in masked, "keys are not content and are not rewritten"


def test_an_oversized_field_is_truncated() -> None:
    """An unbounded payload is its own leak: it is how a whole uploaded
    prospectus ends up in a third-party system."""
    masked = mask_text("x" * (MAX_FIELD_CHARS + 500))
    assert len(masked) < MAX_FIELD_CHARS + 50
    assert masked.endswith("[truncated]")


# --- sampling ---------------------------------------------------------------


@pytest.fixture
def _langfuse_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    get_settings.cache_clear()


@pytest.mark.usefixtures("_langfuse_on")
@pytest.mark.parametrize("rate", ["0.0", "1.0"])
def test_the_rate_decides_an_ordinary_chat(monkeypatch: pytest.MonkeyPatch, rate: str) -> None:
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", rate)
    get_settings.cache_clear()

    sampled = roll()
    assert sampled is (rate == "1.0")
    assert should_trace(sampled_in=sampled, outcome=TraceOutcome()) is (rate == "1.0")


@pytest.mark.usefixtures("_langfuse_on")
def test_an_error_is_traced_even_at_a_sample_rate_of_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole point. "Trace nothing" must not mean "discard the evidence when
    it breaks" - a sampled-out failure is the one case where there is something
    worth looking at and nothing to look at."""
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "0.0")
    get_settings.cache_clear()

    assert roll() is False
    assert should_trace(sampled_in=False, outcome=TraceOutcome(had_error=True)) is True


@pytest.mark.usefixtures("_langfuse_on")
def test_a_thumbs_down_is_traced_even_at_a_sample_rate_of_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "0.0")
    get_settings.cache_clear()

    assert should_trace(sampled_in=False, outcome=TraceOutcome(feedback="down")) is True
    # A positive rating is not special: those are the ones sampling is for.
    assert should_trace(sampled_in=False, outcome=TraceOutcome(feedback="up")) is False


def test_nothing_is_traced_when_langfuse_is_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Including errors. A half-configured environment degrades to silence, not
    to an exception on the first chat."""
    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    get_settings.cache_clear()

    assert should_trace(sampled_in=True, outcome=TraceOutcome(had_error=True)) is False


@pytest.mark.usefixtures("_langfuse_on")
def test_a_partial_rate_samples_roughly_that_fraction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "0.25")
    get_settings.cache_clear()

    import random

    random.seed(7)
    sampled = sum(roll() for _ in range(2000))
    # Wide bounds: this asserts the rate is applied at all, not that the PRNG is
    # well distributed.
    assert 400 < sampled < 600
