#!/usr/bin/env python3
import sys
sys.path.insert(0, "/opt/pointwise-env/site-packages")
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:20662"
PILOT_SHA = "50df9cbe4b79ae321d94d4b36ff9fcfd424d9ebee8a1f9840a2ffc22a2bf2141"

with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    page = b.new_page(viewport={"width": 1440, "height": 1000})
    page.on("console", lambda m: print("CONSOLE", m.type, m.text[:300]))
    page.on("pageerror", lambda e: print("PAGEERROR", repr(e)[:500]))
    page.goto(BASE + "/", wait_until="networkidle")
    page.wait_for_selector("#mode-nav .nav-button")
    page.locator("#mode-nav .nav-button", has_text="Fixture handover").first.click()
    page.wait_for_selector("#hall-package-select")
    page.wait_for_function("document.querySelectorAll('#hall-package-select option').length > 1")
    page.select_option("#hall-package-select", PILOT_SHA)
    page.select_option("#hall-signed-use", "lab_transfer")
    page.wait_for_timeout(1500)
    print("primary id in page state:", page.evaluate("() => state.primary && state.primary.id"))
    print("hallSha:", page.evaluate("() => state.hallSha"))
    page.click("#calculate")
    page.wait_for_timeout(8000)
    print("notice:", repr(page.inner_text("#notice")))
    print("hall-sheet count:", page.locator(".hall-sheet").count())
    print("visual-stage text head:", page.inner_text("#visual-stage")[:300])
    page.screenshot(path="/workspace/task/run/hall-debug.png", full_page=True)
    b.close()
