"""Capture screenshots of every app page (used for the README).

Start the app first:  streamlit run app/streamlit_app.py --server.port 8599
Then:                 python scripts/screenshots.py [--port 8599] [--out docs/images/app]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = {
    "home": "",
    "playground": "playground",
    "compare": "compare",
    "tuner": "tuner",
    "guide": "guide",
    "kalman_lab": "kalman-lab",
    "frequency": "frequency",
    "docs": "docs",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8599)
    ap.add_argument("--out", default="docs/images/app")
    ap.add_argument("--pages", nargs="*", default=list(PAGES))
    ap.add_argument("--chrome", default=None, help="path to a Chrome/Chromium executable")
    ap.add_argument("--height", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    errors = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=a.chrome) if a.chrome else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": a.height}, device_scale_factor=1)
        for name in a.pages:
            page.goto(f"http://localhost:{a.port}/{PAGES[name]}", wait_until="networkidle")
            page.wait_for_timeout(2500)
            page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=60000)
            page.wait_for_timeout(1500)
            exc = page.locator("[data-testid='stException']").count()
            if exc:
                errors += 1
                print(f"[{name}] EXCEPTION:", page.locator("[data-testid='stException']").first.inner_text()[:2000])
            page.screenshot(path=str(out / f"{name}.png"), full_page=False)
            print("saved", out / f"{name}.png")
        browser.close()
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
