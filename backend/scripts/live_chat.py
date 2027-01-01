"""Asks the demo bot real questions through the real API, over SSE.

Used to verify the whole stack end to end against live models: the answer, the
citations, the timings, the cost, and - the reason it exists for days 12-14 -
that a trace actually reaches Langfuse.

Not a test. Tests never call a real provider; this is the manual check, run by
hand with real keys.

    python scripts/live_chat.py "What is the fee for Full Stack Java?" ...
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any

import httpx

API = os.environ.get("DEMO_API_URL", "http://api:8000")
EMAIL = os.environ.get("DEMO_EMAIL", "owner@demotechacademy.example")
PASSWORD = os.environ.get("DEMO_PASSWORD", "demo-password-9f3k")
ORIGIN = os.environ.get("DASHBOARD_ORIGIN", "http://localhost:5173")


async def ask(
    client: httpx.AsyncClient,
    bot_id: str,
    question: str,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """One question. Returns what the stream reported."""
    started = time.monotonic()
    first_token_s: float | None = None
    stages: list[str] = []
    tokens: list[str] = []
    final: dict[str, Any] = {}
    error: dict[str, Any] = {}
    meta: dict[str, Any] = {}

    payload: dict[str, Any] = {"message": question}
    if conversation_id:
        payload["conversation_id"] = conversation_id

    async with client.stream(
        "POST",
        f"{API}/api/v1/bots/{bot_id}/playground/chat",
        json=payload,
        headers={"Origin": ORIGIN},
        timeout=180.0,
    ) as response:
        if response.status_code != 200:
            body = await response.aread()
            return {"http_status": response.status_code, "body": body.decode()[:400]}

        event = "message"
        async for line in response.aiter_lines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
                if event == "meta":
                    meta = data
                elif event == "status":
                    stages.append(data["stage"])
                elif event == "token":
                    if first_token_s is None:
                        first_token_s = time.monotonic() - started
                    tokens.append(data["text"])
                elif event == "final":
                    final = data
                elif event == "error":
                    error = data

    return {
        "question": question,
        "conversation_id": meta.get("conversation_id"),
        "message_id": meta.get("message_id"),
        "stages": stages,
        "answer": final.get("answer") or error.get("message", ""),
        "answer_status": final.get("answer_status") or "error",
        "status_reason": final.get("status_reason"),
        "citations": final.get("citations", []),
        "client_first_token_ms": round(first_token_s * 1000) if first_token_s else None,
        "client_total_ms": round((time.monotonic() - started) * 1000),
        "error": error,
    }


async def main() -> int:
    questions = sys.argv[1:]
    if not questions:
        print("usage: live_chat.py <question> [question ...]")
        return 2

    async with httpx.AsyncClient(follow_redirects=False) as client:
        login = await client.post(
            f"{API}/api/v1/auth/login",
            json={"email": EMAIL, "password": PASSWORD},
            headers={"Origin": ORIGIN},
        )
        login.raise_for_status()

        bots = await client.get(f"{API}/api/v1/bots", headers={"Origin": ORIGIN})
        bots.raise_for_status()
        bot_id = bots.json()[0]["id"]
        print(f"bot {bot_id}\n")

        conversation_id: str | None = None
        results = []
        for index, question in enumerate(questions, start=1):
            # Questions after a "+" prefix continue the same conversation, so a
            # follow-up can be asked as a follow-up.
            follow_up = question.startswith("+")
            text = question.removeprefix("+")
            outcome = await ask(client, bot_id, text, conversation_id if follow_up else None)
            if not follow_up:
                conversation_id = outcome.get("conversation_id")
            results.append(outcome)

            print(f"--- {index}. {text}")
            print(
                f"    status   : {outcome.get('answer_status')} "
                f"{outcome.get('status_reason') or ''}"
            )
            print(f"    answer   : {str(outcome.get('answer'))[:300]}")
            print(f"    cites    : {len(outcome.get('citations') or [])}")
            print(f"    stages   : {','.join(outcome.get('stages') or [])}")
            print(
                f"    first/tot: {outcome.get('client_first_token_ms')} / "
                f"{outcome.get('client_total_ms')} ms"
            )

            # Read the stored row back for the server-side numbers.
            message_id = outcome.get("message_id")
            if conversation_id and message_id:
                detail = await client.get(
                    f"{API}/api/v1/conversations/{conversation_id}",
                    headers={"Origin": ORIGIN},
                )
                if detail.status_code == 200:
                    row = next(
                        (m for m in detail.json()["messages"] if m["id"] == message_id), None
                    )
                    if row:
                        print(
                            f"    server   : first_token={row['first_token_ms']}ms "
                            f"ttft={row['ttft_ms']}ms total={row['total_ms']}ms "
                            f"in={row['tokens_in']} out={row['tokens_out']} "
                            f"cost=Rs{row['cost_inr']} cache={row['embed_cache_hit']}"
                        )
                        snap = row.get("config_snapshot") or {}
                        print(
                            f"    gate     : {snap.get('gate_metric')}="
                            f"{snap.get('gate_value')} "
                            f"zone={snap.get('gate_zone')} "
                            f"floor={snap.get('gate_floor')} "
                            f"threshold={snap.get('gate_threshold')} "
                            f"rescue={snap.get('keyword_rescue')} "
                            f"query={snap.get('retrieval_query') or '-'} "
                            f"prompt={row.get('prompt_version')}"
                        )
                        outcome["server"] = row
            print()

        total = sum(float(r.get("server", {}).get("cost_inr") or 0) for r in results)
        print(f"total cost: Rs {total:.4f}")

        out = os.environ.get("LIVE_CHAT_JSON")
        if out:
            with open(out, "w", encoding="utf-8") as handle:
                json.dump(results, handle, indent=2, default=str)
            print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
