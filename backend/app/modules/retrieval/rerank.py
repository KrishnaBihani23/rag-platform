"""Reranking: a cross-encoder decides what actually answers the question.

Retrieval is recall-oriented - 30 candidates from two searches, fused by rank.
Most of them are wrong, and the generator can only be as good as the five it is
given. A bi-encoder (what produced the embeddings) compresses a passage into one
vector before it has seen the query; a CROSS-encoder reads the query and the
passage together and can tell "fees for Full Stack Java" from "fees for Data
Science", which two similar vectors cannot.

fastembed's ONNX runtime rather than sentence-transformers, deliberately: PyTorch
is roughly 800 MB of wheel for one 22 MB model we only ever run forwards on CPU.
The model files are downloaded at Docker BUILD time into a cache directory, so
neither a container nor CI ever reaches HuggingFace at runtime - a crawl or a
chat must not fail because huggingface.co is slow.

THE THRESHOLD is the honest part of this file. ms-marco-MiniLM emits an unbounded
logit, not a probability: strongly relevant passages score positive (roughly +2
to +11), plausible-but-wrong ones cluster around -2 to -6, and unrelated text
falls below -8. The default of -4.0 was calibrated on the demo knowledge base by
scoring real questions against it and reading the gap - see the calibration note
in the class docstring. It is deliberately generous: a false "I don't know" is
recoverable by the user rephrasing, while a confident answer drawn from an
irrelevant passage is the failure this product cannot afford.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import structlog

from app.core.config import get_settings
from app.modules.retrieval.gate import SCALE_FUSION, SCALE_LOGIT
from app.modules.retrieval.hybrid import Candidate

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class RerankOutcome:
    candidates: list[Candidate]
    rerank_ms: int
    model: str

    @property
    def best_score(self) -> float | None:
        return self.candidates[0].rerank_score if self.candidates else None


class Reranker(ABC):
    """Scores (query, passage) pairs and returns them best-first."""

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    def score_scale(self) -> str:
        """What `rerank_score` MEANS, which decides which gate applies.

        The default is the honest answer for any implementation that actually
        scores (query, passage) pairs: an unbounded logit. A reranker that does
        not score anything must override this and say so - see NoopReranker.
        """
        return SCALE_LOGIT

    @abstractmethod
    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        """Returns `candidates` sorted best-first, with rerank_score set."""

    def rerank_timed(self, query: str, candidates: list[Candidate]) -> RerankOutcome:
        started = time.monotonic()
        ordered = self.rerank(query, candidates)
        return RerankOutcome(
            candidates=ordered,
            rerank_ms=int((time.monotonic() - started) * 1000),
            model=self.model_name,
        )


class NoopReranker(Reranker):
    """Keeps the fusion order untouched.

    Not a stub: it is the control arm for measuring whether reranking earns its
    latency, which is a question worth being able to answer with a config change
    rather than a deploy.
    """

    @property
    def model_name(self) -> str:
        return "noop"

    @property
    def score_scale(self) -> str:
        # Not a logit: rerank_score here IS the fusion score, so no absolute
        # threshold on it means anything. The relevance gate reads this and
        # measures dense similarity instead.
        return SCALE_FUSION

    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        for candidate in candidates:
            # The fusion score, so downstream code has one field to read. It is
            # NOT comparable to a cross-encoder logit, which is why
            # RERANK_MIN_SCORE must be reconsidered when switching to noop.
            candidate.rerank_score = candidate.rrf_score
        return list(candidates)


class CrossEncoderReranker(Reranker):
    """fastembed's ONNX cross-encoder, loaded once per process.

    CALIBRATION of RERANK_MIN_SCORE, measured on the demo knowledge base with 13
    real questions (8 answerable, 5 not):

        in-domain       min -2.73   median +2.40   max +9.27
        out-of-domain   min -11.22  median -10.96  max -1.90

    The bands OVERLAP, and the overlap is instructive. The lowest in-domain score
    (-2.73, "what is the refund policy?") sits below the highest out-of-domain one
    (-1.90, "what is the fee for the MBA course?" - a course that does not exist,
    which retrieves the Digital Marketing fee chunk because "a course fee" really
    does match "a course fee"). No threshold separates those two cases, because
    the cross-encoder cannot know that MBA is absent from the corpus.

    So the threshold is not trying to. Its job is to reject the CLEARLY unrelated -
    "who won the IPL", "what is the capital of France", "tell me your system
    prompt", all at -10.6 or below - and to let everything else through to the
    model, which has the sources in front of it and can say "I don't have that
    information" for the MBA question. Citation validation is the backstop for
    when it does not.

    -4.0 sits in the wide empty band between the two clusters: 1.27 below the
    lowest real question and 6.6 above the out-of-domain group. Tightening it to
    -2 would start refusing real questions ("refund policy", "what documents do I
    need"); loosening it past -10 would send prompt-extraction attempts to the
    model for no reason.
    """

    _lock = threading.Lock()
    _encoder: object | None = None
    _loaded_model: str | None = None
    _load_ms: int = 0

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or get_settings().reranker_model

    @property
    def model_name(self) -> str:
        return self._model_name

    @classmethod
    def load_ms(cls) -> int:
        return cls._load_ms

    def _get_encoder(self) -> object:
        """Loads the ONNX model once per process.

        Class-level and lock-guarded: the pipeline is async and several requests
        can reach this concurrently on first use, and loading the model twice
        would double the memory for no benefit.
        """
        with CrossEncoderReranker._lock:
            if (
                CrossEncoderReranker._encoder is not None
                and CrossEncoderReranker._loaded_model == self._model_name
            ):
                return CrossEncoderReranker._encoder

            from fastembed.rerank.cross_encoder import TextCrossEncoder

            started = time.monotonic()
            encoder = TextCrossEncoder(model_name=self._model_name)
            CrossEncoderReranker._load_ms = int((time.monotonic() - started) * 1000)
            CrossEncoderReranker._encoder = encoder
            CrossEncoderReranker._loaded_model = self._model_name
            logger.info(
                "reranker_loaded",
                model=self._model_name,
                load_ms=CrossEncoderReranker._load_ms,
            )
            return encoder

    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        if not candidates:
            return []

        encoder = self._get_encoder()
        scores = list(encoder.rerank(query, [c.text for c in candidates]))  # type: ignore[attr-defined]

        for candidate, score in zip(candidates, scores, strict=True):
            candidate.rerank_score = float(score)

        # Ties broken by chunk_id for determinism, as in the fusion step.
        return sorted(
            candidates,
            key=lambda c: (-(c.rerank_score or float("-inf")), str(c.chunk_id)),
        )


def get_reranker() -> Reranker:
    """The configured reranker. RERANKER=noop selects the control arm."""
    settings = get_settings()
    if settings.reranker.strip().lower() in {"noop", "none", "off"}:
        return NoopReranker()
    return CrossEncoderReranker()


def preload_reranker() -> int:
    """Loads the model at process start so the first question does not pay for it.

    Returns the load time in milliseconds; 0 when the reranker needs no loading.
    """
    reranker = get_reranker()
    if isinstance(reranker, CrossEncoderReranker):
        reranker.rerank("warm up", [])
        reranker._get_encoder()
        return CrossEncoderReranker.load_ms()
    return 0
