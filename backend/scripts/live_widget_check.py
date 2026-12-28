"""Drives the real widget on the demo customer site with REAL models (spends a
little money): 5 questions, one thumbs-down with a comment, one lead.

Run in the crawler image (it has Chromium) with the api running on real models:

    docker compose run --rm --no-deps --entrypoint "" worker-crawl \
        python scripts/live_widget_check.py

Prints, per step, what happened and the first_token_ms the server recorded.
"""

from __future__ import annotations

import re
import sys
import time

from playwright.sync_api import expect, sync_playwright

SITE = "http://localhost:8081/"
QUESTIONS = [
    ("English 1", "What is the fee for the Data Science course?"),
    ("English 2", "What is the eligibility for Full Stack Java and how long is the course?"),
    ("Hinglish", "Data Science course ki fees kitni hai aur placement milta hai kya?"),
    ("Out of domain", "Who won the cricket world cup in 2011?"),
    ("Follow-up", "And how long does that course take?"),
]
LEAD_NAME = "Live Check Visitor"


def main() -> int:
    results: list[tuple[str, str, float, int, str]] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            args=["--no-sandbox", "--host-resolver-rules=MAP localhost host.docker.internal"]
        )
        page = browser.new_context(viewport={"width": 1280, "height": 900}).new_page()
        console: list[str] = []
        page.on("console", lambda m: console.append(f"{m.type}: {m.text}"))
        page.goto(SITE)
        page.wait_for_selector("#rag-widget-frame", timeout=20_000)
        widget = page.frame_locator("#rag-widget-frame")
        widget.get_by_role("button", name=re.compile("chat", re.I)).first.click()
        panel = widget.get_by_role("dialog")
        box = panel.get_by_label(re.compile("Ask about", re.I))
        expect(box).to_be_enabled(timeout=20_000)
        print("step 0: widget opened, session established")

        for n, (label, q) in enumerate(QUESTIONS, start=1):
            started = time.time()
            box.fill(q)
            panel.get_by_role("button", name="Send message").click()
            expect(panel.get_by_role("button", name="This was helpful")).to_have_count(
                n, timeout=90_000
            )
            elapsed = time.time() - started
            answer = panel.locator(".rw-answer").last.inner_text().replace("\n", " ")
            cites = panel.locator(".rw-citation").count()
            results.append((label, q, elapsed, cites, answer))
            print(f"step {n}: [{label}] {elapsed:.1f}s total, citations on page={cites}")
            print(f"    answer: {answer[:160]}")

        # thumbs-down with a comment on the out-of-domain answer (4th turn)
        panel.get_by_role("button", name="This was not helpful").nth(3).click()
        panel.get_by_placeholder(re.compile("What went wrong")).fill("Live check: off-topic test")
        panel.get_by_role("button", name="Send feedback").click()
        expect(panel.get_by_text("Thank you for the feedback.")).to_be_visible(timeout=15_000)
        print("step 6: thumbs-down with comment sent")

        panel.get_by_role("button", name="Talk to a counsellor").first.click()
        panel.get_by_label("Your name").fill(LEAD_NAME)
        panel.get_by_label("Mobile number").fill("9123456780")
        panel.get_by_role("checkbox").check()
        panel.get_by_role("button", name="Send my details").click()
        expect(panel.get_by_text(re.compile("will contact you shortly"))).to_be_visible(
            timeout=15_000
        )
        print("step 7: lead submitted")

        errs = [c for c in console if c.startswith(("error", "warning"))]
        print(f"host page console errors/warnings: {errs}")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
