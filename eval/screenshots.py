"""App screenshots from a running Streamlit app (installed Chrome via
Playwright). Start the app first:  venv/bin/streamlit run app.py
The shots show whatever backend the app is using, and generating them calls
that backend: do not run against Groq without meaning to spend quota."""
import argparse
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

import common

QUESTION = "What dataset was used in this study?"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8501")
    p.add_argument("--pdf", type=Path,
                   default=common.DATA_DIR / "papers" / "journal.pone.0304057.pdf")
    p.add_argument("--out", type=Path, default=common.FIGURES_DIR)
    p.add_argument("--only-landing", action="store_true", help="no upload, no model calls")
    p.add_argument("--timeout", type=int, default=600, help="seconds per generation step")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        # 2x scale gives print resolution for a 1440 px wide page.
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=2)
        page.set_default_timeout(args.timeout * 1000)

        def idle():
            page.wait_for_timeout(1500)
            page.wait_for_function(
                "() => !document.querySelector('[data-testid=stSpinner]')"
                " && !document.querySelector('[data-testid=stStatusWidget]')")
            page.wait_for_timeout(1000)

        def shot(name, target=None):
            path = args.out / f"app_{name}.png"
            if target is not None:
                target.scroll_into_view_if_needed()
                page.wait_for_timeout(500)
            page.screenshot(path=str(path))
            print(f"wrote {path}")

        page.goto(args.url)
        page.get_by_text("Welcome to ResearchLens").wait_for()
        idle()
        shot("landing")
        if not args.only_landing:
            page.locator("input[type=file]").set_input_files(str(args.pdf))
            page.get_by_text("Paper view").wait_for()
            idle()
            badge = page.get_by_text(re.compile(r"\d+/\d+ sentences verified")).first
            shot("summary_badges", badge if badge.count() else None)
            detail = page.get_by_text("Verification detail").first
            if detail.count():
                detail.click()
                page.wait_for_timeout(800)
                shot("verification_detail", page.get_by_text("closest source").first)
                detail.click()
            else:
                print("WARNING: no verification detail (offline mode or error)")
            for name, label in [("methodology", "Methodology"),
                                ("title_features", "Title & Key Features")]:
                page.locator("[data-testid=stSelectbox]").first.click()
                page.get_by_role("option", name=label).click()
                idle()
                shot(f"view_{name}", page.get_by_text("Paper view").first)
            box = page.locator("[data-testid=stChatInput] textarea")
            box.fill(QUESTION)
            box.press("Enter")
            idle()
            shot("chat", page.locator("[data-testid=stChatMessage]").last)
        browser.close()


if __name__ == "__main__":
    main()
