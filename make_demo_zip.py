"""
Packs what a meeting needs into one small zip that runs on its own:

    python make_demo_zip.py            # writes ACOD310-demo.zip (git-ignored)

In it: showcase.py (the menu), the web page and the model (reactor_ui.py, ui/, smart/, bo/, examples/), the
checks against real data (validation/: the scripts, the downloaded data sets, the workbook with the rows that
were used, the stored results), the figures of those checks, and a short README.  Unzip, then
"python showcase.py" (or double-click run_showcase.bat on Windows).

The zip holds the two methane-coupling files of CADS (Hokkaido University), which are free to use but not for
redistribution: show it, do not post it.  That is also why it is not in the repository.
"""
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
NAME = "ACOD310-demo"
TOP = ["showcase.py", "reactor_ui.py", "requirements.txt"]
TREES = ["smart", "bo", "ui", "examples", "validation"]
FIGURES = ["validation_vs_rule_of_thumb.png", "validation_ocm_replay.png", "validation_methanol_heat.png", "validation_ageing.png",
           "validation_three_datasets.png"]
SKIP_DIRS = {"__pycache__"}
SKIP_END = (".pyc", ".tmp", ".npz")

README = """ACOD310 - a digital twin and a smart advisor for a catalytic fixed-bed reactor
Sumant Varanasi and Parva Chaudhary

HOW TO RUN
  Windows:  double-click run_showcase.bat
  Any:      python showcase.py

  Needs Python 3.10 or newer with numpy, scipy, scikit-learn and matplotlib:
      python -m pip install -r requirements.txt
  To check that everything is in place:
      python showcase.py --check

THE MENU
  1   The web page: the advisor on the virtual reactor (opens in the browser; what to click is printed)
  2   The real data we tested on (three public data sets) and the workbook with the rows that were used
  3   Does our model fit real measurements?  Four simple reactions fitted to half of a real catalyst's
      216 runs and tested on the other half (about half a minute; a figure opens)
  4   Live: the advisor against a rule of thumb on real data, run by run (about 2 minutes).  5 measured
      runs in, advice for the 6th, the measured yield back, advice for the 7th ...
  4r  The same campaign as recorded earlier (instant)
  5   The full comparison (30 + 10 campaigns, the heat check, the ageing check) as one page in the browser
  a   All of it in order

WHAT IS IN HERE
  showcase.py                         the menu
  reactor_ui.py, ui/, smart/          the web page and the model behind it
  validation/                         the checks against real data
      data/                           the four downloaded data sets, and tested_datasets.xlsx: the rows we used
      public_datasets.xlsx            the catalogue of 36 public data sets we looked at
      results/                        the stored results (summary.md and summary.json per check)
      demo_feedback_loop.py           the live campaign of menu item 4
  figures/                            the figures of the checks

PLEASE NOTE
  The two methane-coupling files (validation/data/ocm_*) come from CADS, Hokkaido University: free to use,
  not for redistribution.  Show this folder, do not post it.  The methanol files are CC BY 4.0.
  Nothing is sent anywhere: the page is served from this computer.
"""

BAT = """@echo off
cd /d "%~dp0"
python showcase.py
if errorlevel 1 pause
"""


def files():
    for f in TOP:
        yield f
    for f in FIGURES:
        yield os.path.join("figures", f)
    for tree in TREES:
        for base, dirs, names in os.walk(os.path.join(ROOT, tree)):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            rel = os.path.relpath(base, ROOT)
            parts = rel.replace("\\", "/").split("/")
            if parts[:2] == ["validation", "results"] and len(parts) == 3:
                names = [n for n in names if n.startswith("summary.") or n in ("transcript.txt", "campaign.png", "fit_quality.json")]
            for n in sorted(names):
                if not n.endswith(SKIP_END):
                    yield os.path.join(rel, n)


def main():
    out = os.path.join(ROOT, NAME + ".zip")
    missing = [f for f in ("validation/data/ocm_nguyen/ocm_hte.csv", "validation/data/tested_datasets.xlsx",
                           "validation/results/demo_feedback_loop/transcript.txt") if not os.path.exists(os.path.join(ROOT, f))]
    if missing:
        raise SystemExit("Not here yet: " + ", ".join(missing) + "\n(python validation/fetch_data.py, python validation/make_tested_data_sheet.py, "
                         "python validation/demo_feedback_loop.py --runs 12 --plot validation/results/demo_feedback_loop/campaign.png "
                         "> validation/results/demo_feedback_loop/transcript.txt)")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files():
            z.write(os.path.join(ROOT, f), NAME + "/" + f.replace("\\", "/"))
            n += 1
        z.writestr(NAME + "/README.txt", README)
        z.writestr(NAME + "/run_showcase.bat", BAT.replace("\n", "\r\n"))
    print(f"{out}: {n + 2} files, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
