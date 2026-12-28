"""Writes demo-customer-site/index.html with the demo bot's real site key.

The page is a TEMPLATE because a site key is per-tenant and is not known until
the demo has been loaded. The rendered file is gitignored: it contains a key
that only means anything in one developer's database.

    python scripts/render_demo_site.py <site_key>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DEMO_CUSTOMER_SITE_DIR", "/demo-customer-site"))


def main() -> int:
    if len(sys.argv) != 2 or not sys.argv[1].startswith("pk_"):
        print("usage: render_demo_site.py <site_key starting pk_>")
        return 2
    # The URL a BROWSER uses to reach the widget, which is the host-published port
    # and not the compose-internal name the api container knows itself by.
    origin = os.environ.get("WIDGET_PUBLIC_ORIGIN", "http://localhost:8000")
    template = (ROOT / "index.template.html").read_text(encoding="utf-8")
    html = template.replace("__SITE_KEY__", sys.argv[1]).replace("__WIDGET_ORIGIN__", origin)
    (ROOT / "index.html").write_text(html, encoding="utf-8")
    print(f"wrote {ROOT / 'index.html'} (widget at {origin})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
