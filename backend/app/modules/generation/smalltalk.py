"""Greetings and thanks, answered without retrieval or an LLM call.

"hi" is roughly one in ten messages to a support chatbot and it has no answer in
any knowledge base. Running retrieval on it produces five irrelevant chunks, and
either the model says "I don't have that information" to someone saying hello, or
it invents something. Both are worse than a configured greeting, and the
greeting costs nothing and arrives instantly.

Rule-based, not a classifier: the set of greetings is small, closed and
bilingual, and a classifier here would be a model call to avoid a model call.
English, Hindi and Hinglish are all in scope because that is how the users of
Indian training institutes actually type - "namaste", "dhanyavad", "theek hai".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

# Matched against the whole message, so "hi" is smalltalk but "hi, what are the
# fees?" is not - the question is the part that matters.
_GREETINGS: Final[frozenset[str]] = frozenset(
    {
        "hi",
        "hii",
        "hiii",
        "hello",
        "helo",
        "hey",
        "heya",
        "yo",
        "good morning",
        "good afternoon",
        "good evening",
        "gm",
        "ge",
        "namaste",
        "namaskar",
        "namastey",
        "hi there",
        "hello there",
        "salaam",
        "assalamualaikum",
        "sat sri akal",
        "vanakkam",
        "hi sir",
        "hello sir",
        "hi madam",
        "hello madam",
    }
)

_THANKS: Final[frozenset[str]] = frozenset(
    {
        "thanks",
        "thank you",
        "thank u",
        "thanks a lot",
        "thanks so much",
        "ty",
        "tysm",
        "thx",
        "thankyou",
        "dhanyavad",
        "dhanyawad",
        "shukriya",
        "bahut dhanyavad",
        "ok thanks",
        "okay thanks",
        "ok thank you",
        "great thanks",
    }
)

_ACKS: Final[frozenset[str]] = frozenset(
    {
        "ok",
        "okay",
        "k",
        "kk",
        "fine",
        "cool",
        "great",
        "nice",
        "sure",
        "theek hai",
        "thik hai",
        "achha",
        "acha",
        "hmm",
        "hm",
        "got it",
        "understood",
        "alright",
    }
)

_FAREWELLS: Final[frozenset[str]] = frozenset(
    {
        "bye",
        "goodbye",
        "good bye",
        "bye bye",
        "see you",
        "see ya",
        "cya",
        "alvida",
        "phir milenge",
        "good night",
        "gn",
    }
)

# Stripped before matching so "hello!!!" and "hello" are the same message.
_PUNCTUATION = re.compile(r"[!?.,;:\-–—\s\"'()\[\]]+")
_EMOJI_ISH = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]")


@dataclass(frozen=True)
class SmalltalkMatch:
    kind: str  # greeting | thanks | ack | farewell
    reply: str


def _normalise(message: str) -> str:
    cleaned = _EMOJI_ISH.sub(" ", message)
    cleaned = _PUNCTUATION.sub(" ", cleaned)
    return " ".join(cleaned.lower().split())


def detect_smalltalk(message: str, bot_config: dict[str, object]) -> SmalltalkMatch | None:
    """A reply from the bot's own configuration, or None if this needs answering.

    Only whole-message matches count. Anything with a real question attached
    goes through retrieval, because the greeting is not what the user wants.
    """
    normalised = _normalise(message)
    if not normalised or len(normalised.split()) > 4:
        return None

    welcome = str(
        bot_config.get("welcome_message")
        or "Hello! Ask me anything about our courses, fees or admissions."
    )
    thanks_text = str(
        bot_config.get("thanks_message")
        or "You're welcome! Let me know if you have any other questions."
    )

    if normalised in _GREETINGS:
        return SmalltalkMatch("greeting", welcome)
    if normalised in _THANKS:
        return SmalltalkMatch("thanks", thanks_text)
    if normalised in _FAREWELLS:
        return SmalltalkMatch(
            "farewell",
            str(bot_config.get("farewell_message") or "Goodbye! All the best."),
        )
    if normalised in _ACKS:
        return SmalltalkMatch("ack", thanks_text)
    return None
