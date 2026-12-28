"""The four judged metrics: faithfulness, answer relevancy, context precision,
context recall.

WHY THESE ARE IMPLEMENTED HERE RATHER THAN BY RAGAS
---------------------------------------------------
RAGAS 0.4.4 was resolved into the lockfile and then removed. Three reasons, in
order of weight:

1. Cost of carriage. It brings 54 transitive packages: the whole langchain stack
   (langchain, -core, -community, -openai, -text-splitters), datasets, pandas,
   pyarrow, instructor, scikit-network, networkx. That is roughly a gigabyte of
   image for four metrics that are, underneath, four prompts. The API image is
   already 2.9 GB.

2. The integration we would need is the one that is least exercised. Our provider
   is an OpenAI-compatible proxy reached through litellm with a `openai/<vendor>/
   <model>` routing prefix, and our embedder is a custom client. Using RAGAS means
   wrapping both in LangchainLLMWrapper/LangchainEmbeddingsWrapper and hoping the
   prefix survives langchain_openai's own model-name handling - and when it does
   not, the failure is three libraries deep.

3. The metrics are not the hard part. Each is a short, legible prompt. Owning
   them means the exact wording is in this repository, in review, and versioned
   with the numbers it produced - which matters because a judged metric is only
   comparable across runs if the judge's instructions did not change underneath
   it. A library upgrade silently rewording a prompt would invalidate every
   stored baseline without anything appearing to break.

The definitions below follow RAGAS's own, so the numbers remain recognisable:

* faithfulness      - of the claims the answer makes, how many are supported by
                      the retrieved context. Catches invention.
* answer_relevancy   - does the answer address the question that was asked.
                      Computed with EMBEDDINGS, not a score: the judge writes the
                      questions this answer would answer, and those are compared
                      with the real one. An LLM asked to rate relevance 0-1
                      mostly returns 0.9.
* context_precision  - of the chunks retrieved, how many were useful, weighted by
                      rank. Measures whether the ranking put the useful ones on
                      top.
* context_recall     - of the claims in the REFERENCE answer, how many could be
                      derived from the retrieved context. Measures whether
                      retrieval found enough.

The judge is a different, stronger model than the one being judged (see
EVAL_JUDGE_MODEL). A model marking its own homework shares its own blind spots:
it will accept exactly the unsupported inferences it would itself have made.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

import structlog

from app.core.config import get_settings
from app.modules.generation.llm import LLM, ChatMessage, LLMError, StreamResult
from app.modules.ingestion.embedding import Embedder

logger = structlog.get_logger(__name__)

JUDGE_PROMPT_VERSION = "judge_v1"
# Judging is mechanical classification, not writing: anything above 0 adds noise
# between runs that would be indistinguishable from a real change.
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 700
# How many questions the judge invents from the answer for answer_relevancy.
RELEVANCY_QUESTIONS = 3


@dataclass
class JudgeSample:
    """One answered question, with everything the judge needs to score it."""

    question: str
    answer: str
    contexts: list[str] = field(default_factory=list)
    reference_answer: str | None = None


@dataclass
class JudgeScores:
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    # Metrics that could not be computed, and why - so a missing score is never
    # silently read as a zero.
    skipped: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "context_precision": self.context_precision,
            "context_recall": self.context_recall,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "judge_skipped": self.skipped or None,
        }


# --- prompts ----------------------------------------------------------------
# Each asks for strict JSON and nothing else. Written out in full rather than
# built from fragments: these are the instructions the numbers came from, and
# they have to be readable in a diff.

_FAITHFULNESS_PROMPT = """You are checking whether an answer invented anything.

Break the ANSWER into its individual factual claims. Ignore greetings, offers to
help, and anything that is not a statement of fact. For each claim, decide
whether the CONTEXT supports it.

A claim is supported only if the context states it or directly implies it. If the
context is silent on the claim, it is NOT supported, however plausible it sounds.
Do not use your own knowledge of the world.

Reply with JSON only, in exactly this shape:
{"claims": [{"claim": "<the claim>", "supported": true｜false}]}

CONTEXT:
{context}

ANSWER:
{answer}"""

_RELEVANCY_PROMPT = """Read the ANSWER below and write the {n} questions it is
most directly a reply to.

Write them as a student or parent would ask them. Do not use any knowledge beyond
the answer itself. If the answer is a refusal, or says it does not have the
information, reply with an empty list.

Reply with JSON only, in exactly this shape:
{"questions": ["<question>", "..."]}

ANSWER:
{answer}"""

_CONTEXT_PRECISION_PROMPT = """You are judging whether each retrieved passage was
useful for answering a question.

For each numbered PASSAGE, decide whether it contains information that helps
answer the QUESTION. A passage is useful only if it bears on the question itself -
not if it merely comes from the same document or mentions the same course.

Reply with JSON only, in exactly this shape:
{"verdicts": [{"passage": <number>, "useful": true｜false}]}

QUESTION:
{question}

PASSAGES:
{passages}"""

_CONTEXT_RECALL_PROMPT = """You are checking whether retrieved context contained
enough to produce a known-correct answer.

Break the REFERENCE ANSWER into its individual factual claims. For each claim,
decide whether it can be derived from the CONTEXT.

Reply with JSON only, in exactly this shape:
{"claims": [{"claim": "<the claim>", "attributed": true｜false}]}

CONTEXT:
{context}

REFERENCE ANSWER:
{reference}"""


def _fill(template: str, **values: Any) -> str:
    """Substitutes {name} placeholders without touching the JSON braces.

    str.format cannot be used: every one of these prompts contains a literal
    JSON object, and format would try to read {"claims": ...} as a field.
    """
    filled = template
    for key, value in values.items():
        filled = filled.replace("{" + key + "}", str(value))
    return filled


def _parse_json(text: str) -> dict[str, Any]:
    """Pulls the JSON object out of a reply.

    Models wrap JSON in prose or in a ```json fence however firmly they are told
    not to, and a judge that fails on formatting rather than on substance would
    make the metric look like a model regression.
    """
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object in the judge's reply")
    return dict(json.loads(cleaned[start : end + 1]))


def _cosine(a: list[float], b: list[float]) -> float:
    numerator = sum(x * y for x, y in zip(a, b, strict=False))
    magnitude = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return (numerator / magnitude) if magnitude else 0.0


class LLMJudge:
    """Scores answers with a stronger model than the one that wrote them."""

    def __init__(self, llm: LLM, embedder: Embedder) -> None:
        self._llm = llm
        self._embedder = embedder

    @property
    def model_name(self) -> str:
        return self._llm.model_name

    async def _ask(self, prompt: str, scores: JudgeScores) -> dict[str, Any]:
        """One judge call, charged to THIS item.

        Usage accumulates onto the per-item JudgeScores, not onto the judge. An
        earlier version kept running totals on the instance and reported them
        per item - and since one judge is shared by every item in a run, item N
        was charged for items 1..N. A 59-item run reported Rs 136.94 against a
        true spend nearer Rs 5. Instance counters are also plainly wrong for a
        judge used from three concurrent tasks.
        """
        result = StreamResult()
        text = await self._llm.complete(
            [ChatMessage(role="user", content=prompt)],
            max_tokens=JUDGE_MAX_TOKENS,
            temperature=JUDGE_TEMPERATURE,
            result=result,
        )
        scores.tokens_in += result.usage.tokens_in
        scores.tokens_out += result.usage.tokens_out
        return _parse_json(text)

    async def score(self, sample: JudgeSample) -> JudgeScores:
        """All four metrics for one sample. Never raises.

        A judge failure is recorded as a skipped metric rather than as a zero: a
        zero would drag a run's average down and read as a quality regression,
        which is the one thing an evaluation framework must not do by accident.
        """
        scores = JudgeScores()
        context = "\n\n".join(
            f"[{index}] {text}" for index, text in enumerate(sample.contexts, start=1)
        )

        if not sample.contexts:
            scores.skipped["faithfulness"] = "no context was retrieved"
            scores.skipped["context_precision"] = "no context was retrieved"
            scores.skipped["context_recall"] = "no context was retrieved"
        else:
            scores.faithfulness = await self._faithfulness(sample, context, scores)
            scores.context_precision = await self._context_precision(sample, scores)
            if sample.reference_answer:
                scores.context_recall = await self._context_recall(sample, context, scores)
            else:
                scores.skipped["context_recall"] = "the item has no reference answer"

        scores.answer_relevancy = await self._answer_relevancy(sample, scores)
        return scores

    async def _faithfulness(
        self, sample: JudgeSample, context: str, scores: JudgeScores
    ) -> float | None:
        try:
            reply = await self._ask(
                _fill(_FAITHFULNESS_PROMPT, context=context, answer=sample.answer), scores
            )
            claims = [c for c in reply.get("claims", []) if isinstance(c, dict)]
            if not claims:
                # Nothing was asserted, so nothing could be invented. A refusal
                # scores 1, not 0: it is maximally faithful.
                return 1.0
            supported = sum(1 for c in claims if c.get("supported") is True)
            return supported / len(claims)
        except (LLMError, ValueError, json.JSONDecodeError) as exc:
            scores.skipped["faithfulness"] = type(exc).__name__
            logger.warning("judge_faithfulness_failed", error=type(exc).__name__)
            return None

    async def _answer_relevancy(self, sample: JudgeSample, scores: JudgeScores) -> float | None:
        """Embedding similarity between the real question and reverse-engineered ones."""
        try:
            reply = await self._ask(
                _fill(_RELEVANCY_PROMPT, n=RELEVANCY_QUESTIONS, answer=sample.answer), scores
            )
            questions = [q for q in reply.get("questions", []) if isinstance(q, str) and q.strip()]
            if not questions:
                # The judge read the answer as a refusal. A refusal does not
                # address the question, so relevancy is 0 - which is correct, and
                # is why refusal rate is reported separately: for an unanswerable
                # item a 0 here is the desired outcome, not a failure.
                return 0.0

            import asyncio

            vectors = await asyncio.to_thread(self._embedder.embed_documents, questions)
            original = await asyncio.to_thread(self._embedder.embed_query, sample.question)
            similarities = [_cosine(original, vector) for vector in vectors]
            return sum(similarities) / len(similarities)
        except (LLMError, ValueError, json.JSONDecodeError) as exc:
            scores.skipped["answer_relevancy"] = type(exc).__name__
            logger.warning("judge_relevancy_failed", error=type(exc).__name__)
            return None

    async def _context_precision(self, sample: JudgeSample, scores: JudgeScores) -> float | None:
        """Average precision over the retrieved passages, in rank order."""
        try:
            passages = "\n\n".join(
                f"PASSAGE {index}:\n{text}" for index, text in enumerate(sample.contexts, start=1)
            )
            reply = await self._ask(
                _fill(_CONTEXT_PRECISION_PROMPT, question=sample.question, passages=passages),
                scores,
            )
            verdicts = {
                int(v["passage"]): bool(v.get("useful"))
                for v in reply.get("verdicts", [])
                if isinstance(v, dict) and str(v.get("passage", "")).isdigit()
            }
            useful = [verdicts.get(index, False) for index in range(1, len(sample.contexts) + 1)]
            if not any(useful):
                return 0.0
            # Average precision: precision@k at each useful position, averaged
            # over the useful ones. Rewards putting them first rather than merely
            # including them.
            hits = 0
            precisions = []
            for position, is_useful in enumerate(useful, start=1):
                if is_useful:
                    hits += 1
                    precisions.append(hits / position)
            return sum(precisions) / len(precisions)
        except (LLMError, ValueError, json.JSONDecodeError) as exc:
            scores.skipped["context_precision"] = type(exc).__name__
            logger.warning("judge_precision_failed", error=type(exc).__name__)
            return None

    async def _context_recall(
        self, sample: JudgeSample, context: str, scores: JudgeScores
    ) -> float | None:
        try:
            reply = await self._ask(
                _fill(
                    _CONTEXT_RECALL_PROMPT,
                    context=context,
                    reference=sample.reference_answer or "",
                ),
                scores,
            )
            claims = [c for c in reply.get("claims", []) if isinstance(c, dict)]
            if not claims:
                scores.skipped["context_recall"] = "the judge found no claims to check"
                return None
            attributed = sum(1 for c in claims if c.get("attributed") is True)
            return attributed / len(claims)
        except (LLMError, ValueError, json.JSONDecodeError) as exc:
            scores.skipped["context_recall"] = type(exc).__name__
            logger.warning("judge_recall_failed", error=type(exc).__name__)
            return None


def get_judge(embedder: Embedder) -> LLMJudge:
    """The configured judge.

    Built with an explicit model override rather than get_llm(), because the
    judge must NOT follow LLM_MODEL - the whole point is that it is a different,
    stronger model than the one under test, and an experiment that changes
    LLM_MODEL must not move the judge with it.
    """
    settings = get_settings()
    if settings.llm_provider.strip().lower() == "fake":
        from app.modules.generation.llm import FakeLLM

        return LLMJudge(FakeLLM(), embedder)

    from app.modules.generation.llm import LiteLLMClient

    return LLMJudge(LiteLLMClient(model=settings.eval_judge_model), embedder)
