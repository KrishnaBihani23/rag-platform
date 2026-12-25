"""Part 0: connection reuse, bounded concurrency and ORDER.

Order is the one that would hurt most silently. Callers zip vectors back onto
their chunks positionally, so a reordered result attaches the wrong vector to the
wrong chunk: no error, no crash, every answer subtly wrong. It is worth a test
that cannot pass by accident.
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from app.core.config import get_settings
from app.modules.ingestion.embedding import (
    EMBED_BATCH_SIZE,
    FakeEmbedder,
    LiteLLMEmbedder,
    pool_limits,
    reset_shared_http_client,
    shared_http_client,
)

DIMENSION = 1536


def _embedder() -> LiteLLMEmbedder:
    return LiteLLMEmbedder(api_key="test-key-not-real", api_base="http://unused.invalid")


# --- order ---------------------------------------------------------------


def test_batches_are_reassembled_in_input_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Batches finish out of order on purpose here: the LAST batch returns first.

    With naive `vectors.extend(...)` as each future completes, this test fails.
    """
    monkeypatch.setenv("EMBEDDING_CONCURRENCY", "4")
    get_settings.cache_clear()

    total = EMBED_BATCH_SIZE * 4
    texts = [f"text-{i}" for i in range(total)]
    order_of_completion: list[int] = []

    def fake_call(self: Any, batch: list[str]) -> list[list[float]]:
        index = int(batch[0].split("-")[1]) // EMBED_BATCH_SIZE
        # Earlier batches sleep longer, so completion order is reversed.
        time.sleep(0.05 * (4 - index))
        order_of_completion.append(index)
        # Each vector encodes its own text's position in its first element.
        return [[float(int(text.split("-")[1]))] + [0.0] * (DIMENSION - 1) for text in batch]

    monkeypatch.setattr(LiteLLMEmbedder, "_call_with_retries", fake_call)

    vectors = _embedder().embed_documents(texts)

    assert order_of_completion[0] == 3, "the test needs batches to finish out of order"
    assert len(vectors) == total
    # Despite the reversed completion order, position i holds text i's vector.
    assert [int(vector[0]) for vector in vectors] == list(range(total))


def test_a_single_batch_is_not_sent_through_the_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_CONCURRENCY", "4")
    get_settings.cache_clear()

    threads: set[str] = set()

    def fake_call(self: Any, batch: list[str]) -> list[list[float]]:
        threads.add(threading.current_thread().name)
        return [[0.1] * DIMENSION for _ in batch]

    monkeypatch.setattr(LiteLLMEmbedder, "_call_with_retries", fake_call)
    _embedder().embed_documents(["one", "two"])

    assert not any(
        name.startswith("embed") for name in threads
    ), "one batch should run inline, not be handed to a worker thread"


# --- concurrency bound -----------------------------------------------------


@pytest.mark.parametrize("limit", [1, 2, 4])
def test_concurrency_never_exceeds_the_configured_limit(
    monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    monkeypatch.setenv("EMBEDDING_CONCURRENCY", str(limit))
    get_settings.cache_clear()

    texts = [f"text-{i}" for i in range(EMBED_BATCH_SIZE * 8)]
    in_flight = 0
    peak = 0
    lock = threading.Lock()

    def fake_call(self: Any, batch: list[str]) -> list[list[float]]:
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        try:
            time.sleep(0.02)
        finally:
            with lock:
                in_flight -= 1
        return [[0.1] * DIMENSION for _ in batch]

    monkeypatch.setattr(LiteLLMEmbedder, "_call_with_retries", fake_call)
    vectors = _embedder().embed_documents(texts)

    assert len(vectors) == len(texts)
    assert peak <= limit, f"{peak} batches were in flight with the limit set to {limit}"


def test_a_permanent_failure_in_one_batch_still_fails_the_whole_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrency must not swallow an error into a half-filled result."""
    from app.modules.ingestion.embedding import EmbeddingError

    monkeypatch.setenv("EMBEDDING_CONCURRENCY", "4")
    get_settings.cache_clear()

    def fake_call(self: Any, batch: list[str]) -> list[list[float]]:
        if batch[0] == "text-128":
            raise EmbeddingError("embedding_request_rejected", "third batch is bad")
        return [[0.1] * DIMENSION for _ in batch]

    monkeypatch.setattr(LiteLLMEmbedder, "_call_with_retries", fake_call)

    with pytest.raises(EmbeddingError):
        _embedder().embed_documents([f"text-{i}" for i in range(EMBED_BATCH_SIZE * 4)])


# --- connection reuse ------------------------------------------------------


def test_the_http_client_is_shared_and_pooled() -> None:
    """A per-call client means a TLS handshake per call. This pins the pool to our
    code rather than to litellm's internal client cache, which is keyed on call
    parameters and is not part of its public contract."""
    reset_shared_http_client()
    try:
        first = shared_http_client()
        second = shared_http_client()
        assert first is second, "every call must get the same client"

        limit = get_settings().embedding_concurrency
        limits = pool_limits()
        assert limits.max_keepalive_connections is not None
        assert limits.max_keepalive_connections >= limit, (
            "keep-alive slots must cover every concurrent batch, or batches will "
            "reopen connections"
        )
        assert limits.max_connections is not None and limits.max_connections >= limit
    finally:
        reset_shared_http_client()


def test_the_shared_client_really_reuses_one_tcp_connection() -> None:
    """The behavioural version of the test above, against a local server.

    This is the one that would have caught a per-call client: it counts ACCEPTED
    connections, so a fresh handshake per request is visible no matter which layer
    created it.
    """
    accepted = 0
    lock = threading.Lock()

    class CountingServer(ThreadingHTTPServer):
        daemon_threads = True

        def get_request(self):  # type: ignore[no-untyped-def]
            nonlocal accepted
            result = super().get_request()
            with lock:
                accepted += 1
            return result

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive; HTTP/1.0 would close each time

        def do_GET(self) -> None:
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    server = CountingServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    reset_shared_http_client()
    try:
        client = shared_http_client()
        url = f"http://127.0.0.1:{server.server_address[1]}/embeddings"
        for _ in range(5):
            assert client.get(url).status_code == 200
        assert accepted == 1, f"expected one connection for five requests, saw {accepted}"
    finally:
        reset_shared_http_client()
        server.shutdown()
        server.server_close()


def test_resetting_the_client_gives_a_fresh_one() -> None:
    """A forked worker child must not inherit its parent's sockets."""
    reset_shared_http_client()
    try:
        before = shared_http_client()
        reset_shared_http_client()
        after = shared_http_client()
        assert before is not after
    finally:
        reset_shared_http_client()


# --- the fake embedder is unaffected ---------------------------------------


def test_the_fake_embedder_still_preserves_order() -> None:
    embedder = FakeEmbedder()
    texts = [f"text-{i}" for i in range(130)]
    vectors = embedder.embed_documents(texts)
    assert len(vectors) == 130
    assert vectors[7] == embedder.embed_query("text-7")
