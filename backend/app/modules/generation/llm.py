"""The chat model, behind an interface, with a fake for tests.

Streaming is not a nicety here. An answer takes a second or more to produce, and
a chat that shows nothing for a second feels broken; showing the first words
immediately makes the same latency feel fast. So the interface is a token stream,
and everything downstream (citation validation, persistence) is built around
"stream first, finalise after".

FakeLLM is not a mock. It streams real text, counts real tokens and can be told
to emit citations, omit them, emit markers pointing at sources that do not exist,
or fail - because those are the four behaviours the pipeline has to handle, and
testing them against a real model would be slow, costly and non-deterministic.
"""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import structlog

from app.core.config import get_settings

logger = structlog.get_logger(__name__)

# See app/modules/ingestion/embedding.py: litellm downloads its model-cost map
# from GitHub unless told to use the copy it ships.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


class LLMError(Exception):
    """A chat completion that failed. `code` is stable and machine-readable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class LLMUsage:
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class StreamResult:
    """Filled in as the stream is consumed, complete once it ends."""

    text: str = ""
    usage: LLMUsage = field(default_factory=LLMUsage)
    finished: bool = False


class LLM(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    def stream(
        self,
        messages: list[ChatMessage],
        *,
        result: StreamResult,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        """Yields text deltas, filling `result` as it goes.

        `result` is passed in rather than returned because the caller needs the
        usage and the final text AFTER iterating - an async generator cannot
        return a value the consumer can read.
        """

    @abstractmethod
    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        result: StreamResult | None = None,
    ) -> str:
        """A single non-streamed completion. Used for query condensing, where the
        output is 20 tokens and streaming would only add overhead.

        `result` is filled with token usage when given. Evaluation runs make
        thousands of these calls and have to report what they cost; a judge whose
        spend is invisible is a judge nobody will run twice.
        """


def _estimate_tokens(text: str) -> int:
    """Token count when the provider does not report usage.

    Deliberately an estimate with a name that says so: cost is computed from
    these, and a cost column that silently mixes measured and guessed numbers is
    worse than one that is clearly approximate.
    """
    from app.modules.ingestion.chunking import count_tokens

    return count_tokens(text)


class LiteLLMClient(LLM):
    """The real client. Any OpenAI-compatible provider via litellm."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.llm_model
        self._api_key = api_key if api_key is not None else settings.effective_llm_api_key
        self._api_base = api_base if api_base is not None else settings.effective_llm_api_base
        if not self._api_key:
            raise LLMError(
                "llm_api_key_missing",
                "No chat model API key is configured, so questions cannot be answered.",
            )

    @property
    def model_name(self) -> str:
        return self._model

    def _kwargs(
        self, messages: list[ChatMessage], max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        settings = get_settings()
        kwargs = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "api_key": self._api_key,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": settings.llm_timeout_s,
        }
        if self._api_base:
            kwargs["api_base"] = self._api_base
        return kwargs

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        result: StreamResult,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        import litellm

        settings = get_settings()
        kwargs = self._kwargs(
            messages,
            max_tokens if max_tokens is not None else settings.llm_max_tokens,
            temperature if temperature is not None else settings.llm_temperature,
        )
        kwargs["stream"] = True
        # Asking for usage in the final chunk gives MEASURED token counts rather
        # than our estimate; providers that ignore it simply send nothing extra.
        kwargs["stream_options"] = {"include_usage": True}

        pieces: list[str] = []
        try:
            response = await litellm.acompletion(**kwargs)
            async for chunk in response:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    result.usage.tokens_in = int(getattr(usage, "prompt_tokens", 0) or 0)
                    result.usage.tokens_out = int(getattr(usage, "completion_tokens", 0) or 0)
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    pieces.append(delta)
                    yield delta
        except asyncio.CancelledError:
            # The client went away. Record what we had and let it propagate: the
            # caller distinguishes this from a failure.
            result.text = "".join(pieces)
            raise
        except Exception as exc:  # noqa: BLE001 - translated for the caller
            raise _classify_llm_error(exc) from exc

        result.text = "".join(pieces)
        result.usage.model = self._model
        if not result.usage.tokens_out:
            result.usage.tokens_out = _estimate_tokens(result.text)
        if not result.usage.tokens_in:
            result.usage.tokens_in = sum(_estimate_tokens(m.content) for m in messages)
        result.finished = True

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        result: StreamResult | None = None,
    ) -> str:
        import litellm

        try:
            response = await litellm.acompletion(**self._kwargs(messages, max_tokens, temperature))
        except Exception as exc:  # noqa: BLE001
            raise _classify_llm_error(exc) from exc
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise LLMError("llm_empty_response", "The chat model returned nothing.")
        text = str(choices[0].message.content or "").strip()

        if result is not None:
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            # Measured when the provider reports it, estimated otherwise - and
            # the estimate is clearly named as one.
            result.usage.tokens_in = (
                int(prompt_tokens)
                if prompt_tokens
                else _estimate_tokens("".join(m.content for m in messages))
            )
            result.usage.tokens_out = (
                int(completion_tokens) if completion_tokens else _estimate_tokens(text)
            )
            result.text = text
        return text


def _classify_llm_error(exc: Exception) -> LLMError:
    """Maps a provider exception onto a stable code.

    Matched on status where available and on the class NAME otherwise: litellm
    wraps many provider SDKs and the concrete exception types differ per provider,
    so the name is the most portable signal there is.
    """
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    name = type(exc).__name__

    if isinstance(status, int):
        if status == 429:
            return LLMError("llm_rate_limited", "The chat model is rate limiting us.")
        if status >= 500:
            return LLMError("llm_unavailable", "The chat model is temporarily unavailable.")
        if status in (401, 403):
            return LLMError("llm_auth_failed", "The chat model rejected our credentials.")
    if "Timeout" in name:
        return LLMError("llm_timeout", "The chat model did not respond in time.")
    if "RateLimit" in name:
        return LLMError("llm_rate_limited", "The chat model is rate limiting us.")
    if any(hint in name for hint in ("Authentication", "PermissionDenied")):
        return LLMError("llm_auth_failed", "The chat model rejected our credentials.")
    if any(hint in name for hint in ("ServiceUnavailable", "InternalServer", "APIConnection")):
        return LLMError("llm_unavailable", "The chat model is temporarily unavailable.")
    return LLMError("llm_failed", f"{name}: {exc}")


class FakeLLM(LLM):
    """Deterministic streamed text, for tests.

    `mode` selects the behaviour under test:
      cited     - an answer with valid [n] markers
      uncited   - factual-looking text with no markers at all
      invalid   - markers pointing at sources that do not exist
      fallback  - exactly the configured no-information reply
      error     - raises LLMError mid-stream
      timeout   - raises an LLMError with code llm_timeout
    """

    def __init__(
        self,
        mode: str = "cited",
        text: str | None = None,
        model: str = "fake/chat",
        delay_s: float = 0.0,
        completion: str | None = None,
    ) -> None:
        self._mode = mode
        self._text = text
        self._model = model
        self._delay_s = delay_s
        # What complete() returns, when a test needs it to be something
        # particular - the judge's JSON reply, for instance. None keeps the
        # condensing behaviour the rest of the suite relies on.
        self.completion = completion
        self.calls: list[list[ChatMessage]] = []

    @property
    def model_name(self) -> str:
        return self._model

    def _body(self) -> str:
        if self._text is not None:
            return self._text
        return {
            "cited": "The Full Stack Java course costs 45000 rupees [1]. "
            "It runs for six months [2].",
            "uncited": "The Full Stack Java course costs 45000 rupees and runs " "for six months.",
            "invalid": "The course costs 45000 rupees [7]. It runs for six months [9].",
            "fallback": "I don't have that information. You can contact the "
            "institute directly for details.",
            "error": "",
            "timeout": "",
        }[self._mode]

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        result: StreamResult,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        self.calls.append(list(messages))

        if self._mode == "timeout":
            raise LLMError("llm_timeout", "The chat model did not respond in time.")
        if self._mode == "error":
            raise LLMError("llm_unavailable", "The chat model is temporarily unavailable.")

        pieces: list[str] = []
        # Word by word, so a test can observe a partial stream and a cancellation
        # part-way through, as a real one would.
        for word in self._body().split(" "):
            delta = word + " "
            pieces.append(delta)
            if self._delay_s:
                await asyncio.sleep(self._delay_s)
            yield delta

        result.text = "".join(pieces).strip()
        result.usage = LLMUsage(
            tokens_in=sum(len(m.content.split()) for m in messages),
            tokens_out=len(result.text.split()),
            model=self._model,
        )
        result.finished = True

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        max_tokens: int,
        temperature: float,
        result: StreamResult | None = None,
    ) -> str:
        self.calls.append(list(messages))
        if self._mode in ("error", "timeout"):
            raise LLMError("llm_unavailable", "The chat model is temporarily unavailable.")
        # A scripted reply, when a test needs this call to return something
        # specific (the judge's JSON, for instance).
        if self.completion is not None:
            text = self.completion
        else:
            # Condensing: echo the last user message, prefixed so a test can tell
            # a condensed query from an original one.
            last = next((m.content for m in reversed(messages) if m.role == "user"), "")
            text = f"condensed: {last}"
        if result is not None:
            result.usage.tokens_in = 10
            result.usage.tokens_out = 5
            result.text = text
        return text


def get_llm() -> LLM:
    settings = get_settings()
    if settings.llm_provider.strip().lower() == "fake":
        return FakeLLM()
    return LiteLLMClient()
