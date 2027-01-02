"""Checks of the browser version's Python side (web/), run here without a browser (about a minute).

    python test_browser_version.py

In the browser (Pyodide) there are no threads or processes: web/worker.js sets reactor_ui.BROWSER, hands background
jobs to reactor_ui.LATER (run right after the page has its answer) and collects progress through reactor_ui.PUSH.
This test does the same with plain Python and walks the requests the page makes: the guided tour, a reaction-finder
ranking, a mechanism ranking, the downloads and the file list the browser loads."""
import json
import os
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reactor_ui as UI  # noqa: E402

LATER, PUSHED = [], []
UI.BROWSER = True
UI.FINDER_MAX_SECONDS = 120.0
UI.LATER = lambda fn, *args: LATER.append((fn, args))
UI.PUSH = lambda path, obj: PUSHED.append((path, json.loads(UI.json_body(obj))))


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        raise SystemExit(1)


def call(method, path, body=None):
    r = UI.respond(method, path.split("?")[0], path.partition("?")[2], None,
                   json.dumps(body).encode() if body is not None else b"")
    assert r is not None, path
    status, ctype, out, download = r
    return status, (json.loads(out) if ctype.startswith("application/json") else out), download


def run_later():
    """What the browser does once the page has its answer: run the queued background job, here and now."""
    while LATER:
        fn, args = LATER.pop(0)
        fn(*args)


def main():
    st, s, _ = call("GET", "/api/state")
    check("the page is told it runs in the browser", st == 200 and s["meta"]["hosted"] == {"browser": True})

    st, s, _ = call("POST", "/api/example", {"seed": 0})
    check("step 1 of the tour: the 5 screening runs load", st == 200 and s["n"] == 5)
    st, out, _ = call("POST", "/api/analyse", {"ref": "next"})
    check("step 1 of the tour: the AI gives advice", st == 200 and "next" in out["analysis"])
    check("the progress of the advice is handed to the page, and cleared at the end",
          any(p == "/api/progress" for p, _ in PUSHED) and PUSHED[-1] == ("/api/progress", {"progress": None}))
    st, s, _ = call("POST", "/api/simulate", {})
    check("step 2 of the tour: the virtual reactor runs the advice", st == 200 and s["n"] == 6)

    st, ex, _ = call("GET", "/api/finder/examples")
    check("the reaction finder's examples are there, with the browser's time limit",
          st == 200 and len(ex["examples"]) > 5 and ex["max_seconds"] == 120.0 and len(ex["candidates"]) == 4)
    cands = [dict(name=c["name"], text=c["text"]) for c in ex["candidates"][:2]]
    PUSHED.clear()
    st, out, _ = call("POST", "/api/finder/start", {"mode": "rank", "source": "example", "example": "complex_noisy.csv",
                                                     "candidates": cands})
    check("a reaction-finder ranking starts (no thread, no process) and waits for the page's answer",
          st == 200 and out["job"]["status"] == "running" and len(LATER) == 1)
    run_later()
    st, out, _ = call("GET", "/api/finder/status")
    check("the ranking finishes with the true network first",
          st == 200 and out["job"]["status"] == "done" and out["job"]["result"]["best"] == cands[0]["name"])
    check("its progress and its end were handed to the page",
          PUSHED and PUSHED[-1][0] == "/api/finder/status" and PUSHED[-1][1]["job"]["status"] == "done")
    st, out, _ = call("POST", "/api/finder/next_run", {})
    check("the run that would tell the two networks apart", st == 200 and "run" in out["next_run"])

    st, lib, _ = call("GET", "/api/mech/library")
    ex_m = next(e for e in lib["examples"] if e["file"] == "consecutive_noisy.csv")
    fast = [c for c in ex_m["candidates"] if c["name"] in ("power_law", "direct")] or ex_m["candidates"][:2]
    PUSHED.clear()
    st, out, _ = call("POST", "/api/mech/start", {"source": "example", "example": "consecutive_noisy.csv",
                                                   "mechanisms": [dict(c["mechanism"], name=c["name"]) for c in fast]})
    check("a mechanism ranking starts and waits for the page's answer", st == 200 and out["job"]["status"] == "running")
    run_later()
    st, out, _ = call("GET", "/api/mech/status")
    check("the mechanism ranking finishes, its progress handed to the page",
          st == 200 and out["job"]["status"] == "done" and PUSHED[-1][1]["job"]["status"] == "done")

    st, text, name = call("GET", "/api/export/log.csv")
    check("the run log downloads", st == 200 and name == "reactor_log.csv" and text.count("\n") >= 7)
    st, text, name = call("GET", "/examples/discovery/complex_noisy.csv")
    check("an example file downloads", st == 200 and name == "complex_noisy.csv" and len(text) > 100)
    check("an unknown path is not answered", UI.respond("GET", "/api/nothing") is None)

    r = subprocess.run([sys.executable, os.path.join(HERE, "web", "make_manifest.py"), "--check"], capture_output=True, text=True)
    check("web/manifest.json lists every file the browser must load", r.returncode == 0)
    print("\nAll browser-version checks passed.")


if __name__ == "__main__":
    main()
