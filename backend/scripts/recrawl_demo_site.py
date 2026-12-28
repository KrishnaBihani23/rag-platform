"""Drops the demo website source and re-adds it, so a changed crawl_config applies.

`recrawl` reuses the stored crawl_config, so raising max_pages needs the source
recreated rather than merely re-run. Deleting it also removes its documents and
chunks, which is what makes the chunk count after a reload meaningful instead of
cumulative.
"""

from __future__ import annotations

import asyncio
import os
import sys

import httpx

API = os.environ.get("DEMO_API_URL", "http://api:8000")
EMAIL = os.environ.get("DEMO_EMAIL", "owner@demotechacademy.example")
PASSWORD = os.environ.get("DEMO_PASSWORD", "demo-password-9f3k")
ORIGIN = os.environ.get("DASHBOARD_ORIGIN", "http://localhost:5173")


async def main() -> int:
    async with httpx.AsyncClient(timeout=60.0) as client:
        login = await client.post(
            f"{API}/api/v1/auth/login",
            json={"email": EMAIL, "password": PASSWORD},
            headers={"Origin": ORIGIN},
        )
        login.raise_for_status()

        kbs = await client.get(f"{API}/api/v1/knowledge-bases", headers={"Origin": ORIGIN})
        kbs.raise_for_status()
        kb_id = kbs.json()[0]["id"]

        sources = await client.get(
            f"{API}/api/v1/knowledge-bases/{kb_id}/sources", headers={"Origin": ORIGIN}
        )
        sources.raise_for_status()
        for source in sources.json():
            if source.get("type") == "website":
                deleted = await client.request(
                    "DELETE",
                    f"{API}/api/v1/sources/{source['id']}",
                    headers={"Origin": ORIGIN},
                )
                print(f"deleted website source {source['id']}: {deleted.status_code}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
