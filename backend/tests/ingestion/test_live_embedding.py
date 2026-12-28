"""Test group 8: one test that calls the real embedding provider.

Marked `live` and EXCLUDED by default (see pyproject's addopts), because it costs
money, needs network, and would fail in CI where no key exists. Run it
deliberately:

    pytest -m live

Its job is narrow but real: prove that the configured provider, model and base URL
actually work together and return vectors of the width this schema stores. Every
other embedding test uses FakeEmbedder, which cannot catch a wrong base URL, a
model that has been retired, or a provider that silently returns 512 dimensions.
"""

from __future__ import annotations

import math

import pytest

from app.core.config import EMBEDDING_DIMENSIONS, get_settings
from app.modules.ingestion.embedding import LiteLLMEmbedder

pytestmark = pytest.mark.live


@pytest.fixture(autouse=True)
def _require_a_key() -> None:
    # The settings cache is cleared per test by the ingestion conftest, and that
    # fixture also forces EMBEDDER=fake - which this test deliberately bypasses by
    # constructing LiteLLMEmbedder directly.
    if not get_settings().embedding_api_key:
        pytest.skip("EMBEDDING_API_KEY is not set")


def test_the_real_provider_returns_vectors_of_the_expected_width() -> None:
    settings = get_settings()
    embedder = LiteLLMEmbedder()

    assert embedder.model_name == settings.embedding_model
    assert embedder.dimension == EMBEDDING_DIMENSIONS

    vectors = embedder.embed_documents(
        ["What are the fees for the Full Stack Java course?", "Admissions open in June."]
    )

    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == EMBEDDING_DIMENSIONS
        assert any(value != 0.0 for value in vector), "an all-zero vector is not an embedding"

    # Two different texts must not embed identically - that would mean the
    # provider ignored the input.
    assert vectors[0] != vectors[1]


def _cosine(a: list[float], b: list[float]) -> float:
    numerator = sum(x * y for x, y in zip(a, b, strict=True))
    magnitude = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return (numerator / magnitude) if magnitude else 0.0


def test_a_query_embeds_through_the_same_model() -> None:
    """Query and document vectors must come from one model, or similarity is
    meaningless. This is the only test that can prove it end to end."""
    embedder = LiteLLMEmbedder()

    query = embedder.embed_query("course fees")
    document = embedder.embed_documents(["course fees"])[0]

    assert len(query) == EMBEDDING_DIMENSIONS

    # COSINE SIMILARITY, not equality. The property retrieval depends on is that
    # both paths land in the same place in the vector space, and cosine is the
    # measure retrieval itself uses - so it is the one worth asserting.
    #
    # Bitwise equality was the original assertion and it was wrong: the provider
    # does not guarantee identical floats for identical input, and this test
    # failed once with 1099 of 1536 elements differing, then passed on a re-run.
    # A test that fails on provider float noise teaches people to re-run tests
    # instead of reading them.
    similarity = _cosine(query, document)
    assert similarity >= 0.999, f"query and document vectors diverged: cosine={similarity:.6f}"
