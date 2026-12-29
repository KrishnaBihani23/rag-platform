"""Loads and renders the versioned answer prompt.

The prompt text lives in a markdown FILE rather than a string literal because it
is the single most behaviour-defining artefact in the product and it needs to be
reviewable in a diff by someone who does not read Python. Its version is stamped
on every assistant message, so when the answers change it is possible to tell
whether the prompt changed with them.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from app.modules.generation.llm import ChatMessage

# answer_v2 adds the no-greeting rule. v1 is kept: messages are stamped with the
# version that produced them, and a prompt that has been deleted cannot be read
# next to the answers it wrote.
PROMPT_VERSION = "answer_v2"
_PROMPT_PATH = Path(__file__).parent / "prompts" / f"{PROMPT_VERSION}.md"


@lru_cache(maxsize=4)
def load_prompt(version: str = PROMPT_VERSION) -> str:
    path = _PROMPT_PATH if version == PROMPT_VERSION else _PROMPT_PATH.with_name(f"{version}.md")
    return path.read_text(encoding="utf-8")


def render_answer_prompt(
    *,
    bot_name: str,
    institute_name: str,
    tone: str,
    sources: str,
    history: list[ChatMessage],
    question: str,
) -> list[ChatMessage]:
    """The full message list sent to the model.

    History is included as real turns rather than pasted into the system prompt:
    the model handles role-tagged turns better, and it keeps the system prompt
    stable so providers can cache it.
    """
    system = load_prompt().format(
        bot_name=bot_name,
        institute_name=institute_name,
        tone=tone,
        sources=sources,
    )
    messages = [ChatMessage(role="system", content=system)]
    messages.extend(history)
    messages.append(ChatMessage(role="user", content=question))
    return messages
