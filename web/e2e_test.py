"""The browser version end to end, in a real (headless) Chromium: needs the internet for Pyodide (a few minutes).

    pip install playwright && python -m playwright install chromium
    python web/e2e_test.py

Serves this repository on a local port, opens web/ (the same loader the Hugging Face Space uses, pointed at these
files instead of GitHub), waits for Python and its libraries to load in the page, then takes the guided tour's
first step, runs the advice once on the virtual reactor and downloads the log.  Fails on any error in the page."""
import os
import socket
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        raise SystemExit(1)


def main():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    errors = []
    try:
        time.sleep(1.0)
        with sync_playwright() as p:
            kw = {"executable_path": os.environ["CHROME"]} if os.environ.get("CHROME") else {}
            browser = p.chromium.launch(**kw)
            page = browser.new_page(viewport={"width": 1280, "height": 900}, accept_downloads=True)
            page.on("pageerror", lambda e: errors.append(str(e)))
            t0 = time.time()
            page.goto(f"http://127.0.0.1:{port}/web/")
            page.wait_for_selector("#wb-boot", timeout=60_000)
            page.wait_for_selector("#wb-boot", state="detached", timeout=480_000)
            check(f"Python, numpy, scipy and scikit-learn load in the page ({time.time() - t0:.0f} s)", not errors)
            check("the guided tour shows, with the browser wording",
                  page.is_visible("#demo") and "your browser" in page.inner_text("#demo-note"))

            t0 = time.time()
            page.click("#demo-go")
            page.wait_for_function("document.querySelectorAll('#runs-table tbody tr').length >= 5", timeout=120_000)
            page.wait_for_selector("#advice-body:not([hidden])", timeout=480_000)
            page.wait_for_selector("#overlay[hidden]", state="attached", timeout=480_000)
            check(f"step 1: the screening runs load and the AI gives advice ({time.time() - t0:.0f} s)", not errors)
            check("the advice names a next run", len(page.inner_text("#advice-body")) > 200)

            t0 = time.time()
            page.click("#btn-sim")
            page.wait_for_function("document.querySelectorAll('#runs-table tbody tr').length >= 6", timeout=480_000)
            page.wait_for_selector("#overlay[hidden]", state="attached", timeout=480_000)
            check(f"the virtual reactor runs the advice: 6 runs ({time.time() - t0:.0f} s)", not errors)

            with page.expect_download(timeout=60_000) as dl:
                page.click("#dl-log")
            path = dl.value.path()
            text = open(path, encoding="utf-8").read()
            check("the run log downloads as a CSV file", dl.value.suggested_filename == "reactor_log.csv" and text.count("\n") >= 7)
            browser.close()
    finally:
        srv.terminate()
    check("no errors in the page", not errors)
    print("\nThe browser version works end to end.")


if __name__ == "__main__":
    main()
