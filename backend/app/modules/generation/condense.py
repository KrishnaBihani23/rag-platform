"""Rewrites a follow-up into a standalone question.

"Can I pay it in instalments?" retrieves nothing useful: there is no "it" in any
chunk. The previous turn knows that "it" is the Full Stack Java fee, so one small
model call rewrites the question before retrieval sees it.

Three deliberate constraints:

* Only when there IS history. A first message is already standalone, and calling
  the model to tell us so costs latency on the most common path.
* Temperature 0 and 100 tokens. This is a mechanical rewrite, not a creative one;
  the output is one sentence and anything longer is the model misunderstanding.
* Keep the user's language. Condensing a Hinglish question into English would
  make the answer come back in English, which is not what they asked in.

If the call fails, the original message is used. A failed rewrite degrades
retrieval; a failed request would end the conversation.
"""

from __future__ import annotations

import structlog

from app.modules.generation.llm import LLM, ChatMessage, LLMError

logger = structlog.get_logger(__name__)

CONDENSE_MAX_TOKENS = 100
CONDENSE_TEMPERATURE = 0.0

_SYSTEM = (
    "Rewrite the user's latest message into a single standalone question that "
    "can be understood without the conversation.\n"
    "Rules:\n"
    "- Keep the same language as the latest message (English, Hindi or Hinglish).\n"
    "- Replace pronouns like it/that/this with what they refer to.\n"
    "- Do not answer the question. Do not add information.\n"
    "- If the latest message is already standalone, repeat it unchanged.\n"
    "- Reply with the question only, nothing else."
)


async def condense_question(
    llm: LLM, history: list[ChatMessage], message: str, *, turns: int = 3
) -> str | None:
    """The standalone rewrite, or None when there was no history to use."""
    if not history:
        return None

    # Last `turns` exchanges, so a long conversation does not grow the prompt
    # without bound; the referent of "it" is almost always in the last turn.
    recent = history[-(turns * 2) :]
    transcript = "\n".join(
        f"{'Student' if m.role == 'user' else 'Assistant'}: {m.content}" for m in recent
    )

    try:
        rewritten = await llm.complete(
            [
                ChatMessage(role="system", content=_SYSTEM),
                ChatMessage(
                    role="user",
                    content=f"Conversation so far:\n{transcript}\n\nLatest message: {message}",
                ),
            ],
            max_tokens=CONDENSE_MAX_TOKENS,
            temperature=CONDENSE_TEMPERATURE,
        )
    except LLMError as exc:
        # Degraded retrieval beats a failed request.
        logger.warning("condense_failed", code=exc.code)
        return None

    cleaned = rewritten.strip().strip('"').strip()
    if not cleaned:
        return None
    # A "rewrite" several times longer than the question is the model answering
    # it instead; the original is safer than a paragraph of invention.
    if len(cleaned) > max(240, len(message) * 6):
        logger.warning("condense_too_long", length=len(cleaned))
        return None
    return cleaned
