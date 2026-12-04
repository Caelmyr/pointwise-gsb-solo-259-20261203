#!/usr/bin/env python3
"""Headless browser check of the hall handover UI and saved-result reopen."""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:20662"
PILOT_SHA = "50df9cbe4b79ae321d94d4b36ff9fcfd424d9ebee8a1f9840a2ffc22a2bf2141"
C57_SHA = "a6195bda9a550ac0000000000000000000000000000000000000000000000000"  # placeholder, replaced below
PILOT_SAVED = "section-7af20dcb999a78836c751e37eef566f2"
SHOTS = Path("/workspace/task/run")

errors = []
console_msgs = []


def run():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.on("console", lambda m: console_msgs.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: errors.append(str(e)))

        page.goto(BASE + "/", wait_until="networkidle")
        page.wait_for_selector("#mode-nav .nav-button", timeout=15000)
        # Open the hall tool from the nav
        hall_nav = page.locator("#mode-nav .nav-button", has_text="Fixture handover")
        print("hall nav count:", hall_nav.count())
        hall_nav.first.click()
        page.wait_for_selector("#hall-package-select", timeout=10000)
        page.wait_for_timeout(1800)
        opts = page.eval_on_selector_all("#hall-package-select option", "els => els.map(e=>e.value)")
        print("hall package options:", len(opts), "has pilot:", PILOT_SHA in opts)
        # choose pilot and lab signed use
        page.select_option("#hall-package-select", PILOT_SHA)
        page.select_option("#hall-signed-use", "lab_transfer")
        page.click("#calculate")
        page.wait_for_selector(".hall-sheet", timeout=30000)
        page.wait_for_selector(".hall-banner", timeout=10000)
        banner = page.inner_text(".hall-banner")
        print("PILOT BANNER:\n", banner[:400])
        certs = page.locator(".hall-cert").count()
        gates_ok = page.locator(".hall-gate.ok").count()
        gates_bad = page.locator(".hall-gate.bad").count()
        print(f"cert cards={certs} gate ok={gates_ok} bad={gates_bad}")
        checks = page.inner_text("#checks")
        print("CHECKS contains K 0.404:", "0.404" in checks)
        page.screenshot(path=str(SHOTS / "hall-pilot.png"), full_page=True)

        # Switch to C57 receipt -> reject banner
        c57 = next(o for o in opts if o.startswith("a6195bda9a55"))
        page.select_option("#hall-package-select", c57)
        page.click("#calculate")
        page.wait_for_selector(".hall-banner.hall-reject", timeout=30000)
        print("C57 banner:", page.inner_text(".hall-banner-verdict"))
        page.screenshot(path=str(SHOTS / "hall-c57.png"), full_page=True)

        # Reopen the SAVED pilot finding via deep link (loadSaved hall path)
        page.goto(f"{BASE}/saved/{PILOT_SAVED}", wait_until="networkidle")
        page.wait_for_selector(".hall-sheet", timeout=30000)
        saved_banner = page.inner_text(".hall-banner-verdict")
        saved_title = page.inner_text("#page-title")
        print("SAVED REOPEN title:", saved_title, "| banner:", saved_banner)
        saved_footer = page.inner_text("#result-footer")
        print("footer has Recalculate:", "Recalculate" in saved_footer, "| Saved mark:", "Saved" in saved_footer)
        page.screenshot(path=str(SHOTS / "hall-saved-reopen.png"), full_page=True)

        # Click Recalculate in the reopened saved report
        page.click("#result-footer button:has-text('Recalculate')")
        page.wait_for_timeout(4000)
        notice = page.inner_text("#notice")
        print("recalc notice:", notice)
        browser.close()

    print("\nPAGE ERRORS:", errors or "none")
    bad_console = [m for m in console_msgs if m.startswith("error")]
    print("CONSOLE ERRORS:", bad_console or "none")
    ok = ("当次可接" in banner and certs == 2 and gates_bad == 0 and "当次可接" in saved_banner and not errors)
    print("BROWSER CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run())
