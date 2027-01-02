"""Write web/manifest.json: the files the browser version loads into the visitor's browser.

    python web/make_manifest.py            # rewrite the list
    python web/make_manifest.py --check    # fail if the list is out of date (run by the GitHub checks)

The browser version (web/) runs reactor_ui.py and the smart/ and bo/ packages inside the browser with Pyodide.
The browser fetches exactly the files listed here, so a new module or example file needs this list updated."""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "web", "manifest.json")
SKIP = {"smart/benchmark.py"}                     # the benchmark runs on a machine, not in the page


def files():
    pats = ["reactor_ui.py", "reactor_twin.py", "smart/*.py", "smart/*.json", "bo/*.py", "bo/*.json",
            "examples/discovery/*.csv", "examples/discovery/*.txt", "examples/discovery/showcase/*.csv",
            "examples/discovery/showcase/*.txt", "examples/mechanisms/*.csv", "examples/mechanisms/*.txt"]
    out = set()
    for pat in pats:
        for fp in glob.glob(os.path.join(ROOT, pat)):
            rel = os.path.relpath(fp, ROOT).replace(os.sep, "/")
            if rel not in SKIP:
                out.add(rel)
    return sorted(out)


def main():
    want = dict(about="Files the browser version loads; made by web/make_manifest.py", files=files())
    text = json.dumps(want, indent=1) + "\n"
    if "--check" in sys.argv:
        have = open(OUT, encoding="utf-8").read() if os.path.exists(OUT) else ""
        if have != text:
            sys.exit("web/manifest.json is out of date: run  python web/make_manifest.py")
        print(f"web/manifest.json is up to date ({len(want['files'])} files)")
        return
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    size = sum(os.path.getsize(os.path.join(ROOT, f)) for f in want["files"])
    print(f"wrote web/manifest.json: {len(want['files'])} files, {size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
