"""Loads the demo knowledge base through the REAL APIs.

Deliberately not a SQL seed script. Going through signup, the upload endpoint and
the crawler means loading the demo data exercises the whole ingestion stack, so a
regression in any of it shows up here rather than at a demo. It also means the
demo tenant is indistinguishable from a real one - same RLS, same jobs, same
chunks.

The static site is served from a local HTTP server on 0.0.0.0 so the crawler
worker, which runs in another container, can reach it. That needs
CRAWLER_ALLOW_PRIVATE_HOSTS on the worker, which is why this is a development
tool and says so.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

import httpx
from sqlalchemy import func

# Run as `python scripts/load_demo_data.py` from /app, sys.path[0] is /app/scripts and
# the `app` package is not importable - which the widget step needs for one
# database write.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Inside the container this is the bind mount; outside, the repo directory.
DEMO_DIR = Path(
    os.environ.get("DEMO_DATA_DIR")
    or (
        "/demo-data"
        if Path("/demo-data").is_dir()
        else Path(__file__).resolve().parents[2] / "demo-data"
    )
)

DEFAULT_API = "http://api:8000"
DEMO_EMAIL = "owner@demotechacademy.example"
DEMO_PASSWORD = "demo-password-9f3k"
DEMO_INSTITUTE = "Demo Tech Academy"

UPLOADS = [
    ("prospectus.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ("fee-structure.pdf", "application/pdf"),
    ("faq.md", "text/markdown"),
    # The outdated circular nobody withdrew. Loaded on purpose: two documents
    # that both answer "what is the fee?", only one of them current, is the most
    # interesting retrieval problem in this corpus.
    ("fee-circular-2025.md", "text/markdown"),
]


# The compose service that serves demo-data/site, reachable from the api and
# worker-crawl containers by name on port 80.
DEMO_SITE_URL = os.environ.get("DEMO_SITE_URL", "http://demo-site/")


async def wait_for_documents(
    client: httpx.AsyncClient, api: str, kb_id: str, expected: int, timeout: float = 300.0
) -> list[dict]:
    """Polls until `expected` documents are indexed, or fails loudly."""
    deadline = time.monotonic() + timeout
    last: list[dict] = []
    while time.monotonic() < deadline:
        response = await client.get(f"{api}/api/v1/knowledge-bases/{kb_id}/documents?limit=100")
        response.raise_for_status()
        last = response.json()["items"]
        indexed = [d for d in last if d["status"] == "indexed"]
        failed = [d for d in last if d["status"] == "failed"]
        if failed:
            for document in failed:
                print(
                    f"  FAILED {document['filename'] or document['url']}: "
                    f"{document['error_code']} {document['error_message']}"
                )
        if len(indexed) >= expected:
            return last
        await asyncio.sleep(3)
    raise SystemExit(
        f"timed out waiting for {expected} indexed documents; "
        f"got {[(d['filename'] or d['url'], d['status']) for d in last]}"
    )


# The two origins the demo-customer-site compose service listens on. Only the
# first is allowed for the demo bot: the second exists to show what happens on a
# site that copied the snippet but is not on the allowlist.
DEMO_ALLOWED_ORIGINS = ["http://localhost:8081"]


async def mark_demo_email_verified() -> None:
    """Marks the demo owner's email verified, directly in the database.

    DEVELOPMENT ONLY and deliberately not an API: a demo account has no inbox, and
    going Live requires a verified email. Done through the app's own session
    factory as the runtime role, on the one global table (app_users) that role may
    write - the point is only that this script cannot publish a bot for a real,
    unverified account, because it only ever touches the demo address.
    """
    from sqlalchemy import update

    from app.core.db import async_session_factory
    from app.modules.auth.models import AppUser

    async with async_session_factory() as session, session.begin():
        await session.execute(
            update(AppUser)
            .where(AppUser.email == DEMO_EMAIL, AppUser.email_verified_at.is_(None))
            .values(email_verified_at=func.now())
        )


async def publish_on_demo_site(
    client: httpx.AsyncClient, api: str, headers: dict[str, str], bot_id: str
) -> None:
    """Configures the widget for the demo bot and renders the demo customer site."""
    await mark_demo_email_verified()

    current = (await client.get(f"{api}/api/v1/bots/{bot_id}/widget")).json()
    body = {
        "config": {
            **current["config"],
            "display_name": "Demo Tech Academy",
            # A coaching institute, not a college: weekend batches ARE the
            # product here, which is why the welcome below mentions batch timings
            # and why that wording reads so badly on a college site.
            "institute_type": "coaching",
            "institute_name": "Demo Tech Academy",
            "institute_aliases": ["DTA"],
            "welcome_message": (
                "Hello! I can answer questions about our courses, fees, batch timings "
                "and admissions. What would you like to know?"
            ),
            "suggested_questions": [
                "What is the fee for Full Stack Java?",
                "Do you have weekend batches?",
                "What documents do I need for admission?",
            ],
        },
        "allowed_domains": DEMO_ALLOWED_ORIGINS,
        "status": "live",
    }
    saved = await client.put(f"{api}/api/v1/bots/{bot_id}/widget", json=body, headers=headers)
    if saved.status_code != 200:
        print(f"  could not publish the widget: {saved.status_code} {saved.text[:200]}")
        return
    site_key = saved.json()["site_key"]
    print(f"  widget live for {', '.join(DEMO_ALLOWED_ORIGINS)}")

    import subprocess

    rendered = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, str(Path(__file__).with_name("render_demo_site.py")), site_key],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"  {rendered.stdout.strip() or rendered.stderr.strip()}")
    print("  open http://localhost:8081 (allowed) and http://localhost:8082 (not allowed)")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default=DEFAULT_API)
    parser.add_argument("--skip-crawl", action="store_true")
    args = parser.parse_args()

    api = args.api.rstrip("/")
    origin = "http://localhost:5173"
    headers = {"Origin": origin}

    missing = [name for name, _ in UPLOADS if not (DEMO_DIR / name).exists()]
    if missing:
        raise SystemExit(f"missing demo files: {missing}. Run scripts/build_demo_files.py first.")

    async with httpx.AsyncClient(timeout=120.0) as client:
        # --- tenant -------------------------------------------------
        signup = await client.post(
            f"{api}/api/v1/auth/signup",
            json={
                "full_name": "Demo Owner",
                "email": DEMO_EMAIL,
                "password": DEMO_PASSWORD,
                "institute_name": DEMO_INSTITUTE,
            },
            headers=headers,
        )
        if signup.status_code == 409:
            print("demo tenant already exists; signing in")
            login = await client.post(
                f"{api}/api/v1/auth/login",
                json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD},
                headers=headers,
            )
            login.raise_for_status()
        else:
            signup.raise_for_status()
            print("created the demo tenant")

        me = (await client.get(f"{api}/api/v1/auth/me")).json()
        tenant_id = me["active_tenant"]["id"]
        kb_id = (await client.get(f"{api}/api/v1/knowledge-bases")).json()[0]["id"]
        bots = (await client.get(f"{api}/api/v1/bots")).json()
        print(f"tenant={tenant_id} kb={kb_id} bot={bots[0]['id'] if bots else None}")

        # --- files ----------------------------------------------------
        uploaded = 0
        # Known by FILENAME, not only by content hash. The DOCX and PDF are
        # regenerated on every run and python-docx / reportlab embed timestamps, so
        # the bytes - and therefore the hash the upload endpoint dedupes on -
        # differ each time. Without this check a reload ingested a second copy of
        # every binary demo file beside the first, and duplicate chunks quietly
        # crowded the top-k.
        existing = {
            d["filename"]
            for d in (await client.get(f"{api}/api/v1/knowledge-bases/{kb_id}/documents?limit=200"))
            .json()
            .get("items", [])
            if d.get("filename")
        }
        for name, content_type in UPLOADS:
            if name in existing:
                print(f"  {name}: already uploaded")
                uploaded += 1
                continue
            data = (DEMO_DIR / name).read_bytes()
            response = await client.post(
                f"{api}/api/v1/knowledge-bases/{kb_id}/files",
                files={"file": (name, data, content_type)},
                headers=headers,
            )
            if response.status_code == 409:
                print(f"  {name}: already uploaded")
                uploaded += 1
                continue
            response.raise_for_status()
            print(f"  {name}: queued ({len(data)} bytes)")
            uploaded += 1

        # --- website -----------------------------------------------------
        if not args.skip_crawl:
            response = await client.post(
                f"{api}/api/v1/knowledge-bases/{kb_id}/sources/website",
                # The demo site has 28 pages: 9 courses under /courses/, the same 9
                # duplicated under /programmes/, and 10 others. 40 leaves room
                # for all of them plus the pages the plan cap might add later.
                json={"url": DEMO_SITE_URL, "max_pages": 40},
                headers=headers,
            )
            if response.status_code == 409:
                print("  website already added")
            elif response.status_code == 400 and response.json().get("error", {}).get("code") in (
                "private_address",
                "internal_host",
            ):
                # The SSRF guard doing exactly its job. Say what to change rather
                # than failing with a status code - and do not change it here:
                # relaxing the guard is the stack owner's decision, not a script's.
                print(
                    "  SKIPPED the website crawl. The demo site is on a private\n"
                    "  address and demo-site is not in CRAWLER_PRIVATE_HOST_ALLOWLIST,\n"
                    "  so the SSRF\n"
                    "  guard refused it - which is correct. To include the website,\n"
                    "  set CRAWLER_PRIVATE_HOST_ALLOWLIST=demo-site in .env and restart api\n"
                    "  and worker-crawl. It is development-only: the app refuses to\n"
                    "  start with it enabled when ENV is production or staging."
                )
            else:
                response.raise_for_status()
                print(f"  crawl queued for {DEMO_SITE_URL}")

        print("waiting for ingestion...")
        documents = await wait_for_documents(client, api, kb_id, expected=uploaded)
        indexed = [d for d in documents if d["status"] == "indexed"]
        chunks = sum(d["chunk_count"] for d in indexed)
        print(f"indexed {len(indexed)} documents, {chunks} chunks")
        for document in indexed:
            label = document["filename"] or document["url"]
            print(f"  {document['status']:<9} {document['chunk_count']:>4} chunks  {label}")

        if bots:
            await publish_on_demo_site(client, api, headers, bots[0]["id"])

        print()
        print(f"DEMO_TENANT_ID={tenant_id}")
        print(f"DEMO_KB_ID={kb_id}")
        if bots:
            print(f"DEMO_BOT_ID={bots[0]['id']}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
