"""Per-worker-process warm-up.

Celery's prefork pool forks a child per concurrency slot, and each child starts
with its own empty caches. Without this, the FIRST document a fresh child handles
pays for everything the process lazily initialises - measured at roughly 600 ms
for tiktoken's BPE table and, before the cost-map fix, over 20 seconds for
litellm. That cost lands on a real user's upload, which is the worst possible
place for it.

worker_process_init is the right hook: it runs inside each forked CHILD. Doing
this work in the parent instead would be worse than useless - an httpx connection
pool inherited across fork is not safe to use, which is why the shared client is
reset here rather than reused.
"""

from __future__ import annotations

from typing import Any

import structlog
from celery.signals import worker_process_init, worker_process_shutdown

logger = structlog.get_logger(__name__)


@worker_process_init.connect  # type: ignore[misc]
def warm_worker_process(**_: Any) -> None:
    from app.core.config import get_settings
    from app.modules.ingestion.chunking import ENCODING_NAME, count_tokens
    from app.modules.ingestion.embedding import reset_shared_http_client

    # Any sockets inherited from the parent belong to the parent; never use them.
    reset_shared_http_client()

    # Loads the BPE table from TIKTOKEN_CACHE_DIR (baked into the image, so no
    # network). One tiny encode is enough to force it.
    count_tokens("warm up")
    logger.info("worker_tiktoken_preloaded", encoding=ENCODING_NAME)

    # The ONNX cross-encoder takes ~8s to load from the baked-in cache. Paying
    # that on a visitor's first question is the worst possible place for it.
    from app.modules.retrieval.rerank import preload_reranker

    load_ms = preload_reranker()
    if load_ms:
        logger.info("worker_reranker_preloaded", load_ms=load_ms)

    settings = get_settings()
    if settings.embedder.strip().lower() == "fake":
        # Nothing to warm: the fake embedder does no I/O. Also keeps tests and CI
        # from making a network call at worker start.
        return

    from app.modules.ingestion.embedding import get_embedder

    embedder = get_embedder()
    warm = getattr(embedder, "warm_up", None)
    if callable(warm):
        warm()
        logger.info("worker_embedder_warmed", model=embedder.model_name)


@worker_process_shutdown.connect  # type: ignore[misc]
def flush_worker_traces(**_: Any) -> None:
    """Drains the trace buffer before a child exits.

    An ingestion job is traced as one trace emitted at the very end, so a child
    that exits immediately afterwards can take the last job's trace with it - and
    the last job before a restart is often the one that caused the restart.
    """
    from app.core.observability.exporter import flush_traces

    flush_traces()
    logger.info("worker_traces_flushed")
