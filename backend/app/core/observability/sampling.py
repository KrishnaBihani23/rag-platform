"""Whether one chat gets traced. The only place that decision is made.

Sampling exists because traces are billed per unit and a busy tenant produces
far more successful answers than anyone will ever read. But the traces worth
having are exactly the ones a random sample is least likely to contain: the
errors, and the answers a user marked as wrong. Sampling those at 5% means that
when somebody reports a bad answer, there is a 95% chance there is nothing to
look at - which is the opposite of the point.

So the rule is: a random fraction of ordinary chats, plus every failure.

This is a single function rather than an `if` at each call site because the two
halves get edited independently otherwise. The SDK's own `sample_rate` is
deliberately NOT used: it decides at trace start, and whether a chat failed is
only known at the end.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from app.core.config import Settings, get_settings


@dataclass(frozen=True)
class TraceOutcome:
    """What is known about a chat once it has finished."""

    had_error: bool = False
    # "down" once a user rates the answer. Day 12 stores the column; the feedback
    # endpoint that sets it is later, and this function is already ready for it.
    feedback: str | None = None

    @property
    def is_negative(self) -> bool:
        return self.had_error or self.feedback == "down"


def roll(settings: Settings | None = None) -> bool:
    """The random half of the decision, taken once at the start of a chat.

    Separate from should_trace so a caller can decide early whether to do the
    (small) work of recording, while still letting the final say come later.
    """
    cfg = settings or get_settings()
    if cfg.langfuse_sample_rate >= 1.0:
        return True
    if cfg.langfuse_sample_rate <= 0.0:
        return False
    return random.random() < cfg.langfuse_sample_rate


def should_trace(
    *,
    sampled_in: bool,
    outcome: TraceOutcome,
    settings: Settings | None = None,
) -> bool:
    """The final decision, taken when the chat ends.

    `sampled_in` is what roll() said at the start. A negative outcome overrides
    it, including at a sample rate of zero: "trace nothing" has never been
    intended to mean "discard the evidence when it breaks".
    """
    cfg = settings or get_settings()
    if not cfg.langfuse_active:
        return False
    if outcome.is_negative:
        return True
    return sampled_in
