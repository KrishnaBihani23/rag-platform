"""Test group 2 (slow): the real ONNX cross-encoder.

Marked `slow` because loading the model costs seconds. It is not marked `live`:
when the model is in the image it needs no network.

SKIPPED WHEN THE MODEL IS ABSENT. Since day 14 made RERANKER=noop the measured
default, the 88 MB model is only in the image when it was built with
--build-arg INCLUDE_RERANKER=true. Downloading it from huggingface.co to satisfy
a test would make the suite depend on a third party and quietly add 88 MB to
every CI job, so the honest behaviour is to skip and say why.
"""

from __future__ import annotations

import os
import time

import pytest

from app.core.config import RERANKER_MARKER, get_settings
from app.modules.retrieval.rerank import CrossEncoderReranker
from tests.rag.conftest import make_candidate

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not os.path.exists(RERANKER_MARKER),
        reason=(
            "the ONNX reranker model is not in this image; rebuild with "
            "--build-arg INCLUDE_RERANKER=true to run these"
        ),
    ),
]

RELEVANT = (
    "The Full Stack Java programme runs for six months and the total course fee "
    "is 45000 rupees, payable in three instalments."
)
IRRELEVANT = (
    "The campus canteen serves South Indian breakfast between 8am and 10am, and "
    "the parking area is behind the main building."
)


@pytest.fixture(autouse=True)
def _real_reranker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RERANKER", "cross-encoder")
    get_settings.cache_clear()


def _skip_without_model() -> CrossEncoderReranker:
    reranker = CrossEncoderReranker()
    try:
        reranker._get_encoder()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"the ONNX reranker is not available in this image ({exc})")
    return reranker


def test_the_cross_encoder_puts_the_relevant_passage_first() -> None:
    """The whole reason a cross-encoder exists: it reads the query WITH the
    passage, so it can separate two chunks a bi-encoder finds equally plausible."""
    reranker = _skip_without_model()

    candidates = [
        make_candidate(text_=IRRELEVANT, heading_path="Campus > Facilities"),
        make_candidate(text_=RELEVANT, heading_path="Courses > Full Stack Java"),
    ]

    ordered = reranker.rerank("What is the fee for the Full Stack Java course?", candidates)

    assert ordered[0].text == RELEVANT
    assert ordered[0].rerank_score is not None and ordered[1].rerank_score is not None
    assert ordered[0].rerank_score > ordered[1].rerank_score
    # The scores are logits, not probabilities: the relevant one is positive and
    # the irrelevant one well below zero, which is what the threshold relies on.
    assert ordered[0].rerank_score > 0
    assert ordered[1].rerank_score < 0


def test_an_out_of_domain_question_scores_below_the_threshold() -> None:
    """The threshold's calibration, asserted rather than claimed."""
    reranker = _skip_without_model()
    settings = get_settings()

    candidates = [make_candidate(text_=RELEVANT), make_candidate(text_=IRRELEVANT)]
    ordered = reranker.rerank("Who won the IPL last year?", candidates)

    best = ordered[0].rerank_score
    assert best is not None
    assert best < settings.rerank_min_score, (
        f"best score {best} should be below RERANK_MIN_SCORE "
        f"{settings.rerank_min_score} for an out-of-domain question"
    )


def test_an_in_domain_question_scores_above_the_threshold() -> None:
    reranker = _skip_without_model()
    settings = get_settings()

    candidates = [make_candidate(text_=IRRELEVANT), make_candidate(text_=RELEVANT)]
    ordered = reranker.rerank("How much does Full Stack Java cost?", candidates)

    best = ordered[0].rerank_score
    assert best is not None
    assert best >= settings.rerank_min_score


def test_rerank_latency_for_thirty_pairs_on_cpu() -> None:
    """Reports the latency the pipeline actually pays, for the record.

    Thirty pairs is the real batch: RETRIEVAL_DENSE_K + RETRIEVAL_KEYWORD_K fused
    down to roughly that many unique candidates.
    """
    reranker = _skip_without_model()

    passages = [make_candidate(text_=f"{RELEVANT} Variation {index}.") for index in range(15)] + [
        make_candidate(text_=f"{IRRELEVANT} Variation {index}.") for index in range(15)
    ]
    assert len(passages) == 30

    # Warm, so the measurement is of inference rather than model loading.
    reranker.rerank("warm up", passages[:2])

    started = time.perf_counter()
    ordered = reranker.rerank("What is the fee for Full Stack Java?", passages)
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert len(ordered) == 30
    assert ordered[0].rerank_score is not None
    print(
        f"\nRERANK 30 pairs on CPU: {elapsed_ms:.0f} ms "
        f"({elapsed_ms / 30:.1f} ms/pair), model load {CrossEncoderReranker.load_ms()} ms"
    )
    # Generous: this is a record of the cost, not a performance gate. A regression
    # into seconds-per-query would still be caught.
    assert elapsed_ms < 10_000


def test_the_model_is_loaded_once_per_process() -> None:
    first = _skip_without_model()
    second = CrossEncoderReranker()
    second._get_encoder()
    assert CrossEncoderReranker._encoder is not None
    assert first._get_encoder() is second._get_encoder()
