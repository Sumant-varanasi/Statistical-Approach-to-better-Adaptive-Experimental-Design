"""
THE SHOWCASE - everything for a meeting, from one menu.

    python showcase.py                 the menu
    python showcase.py --all           every step in order (Enter between the steps)
    python showcase.py --step fit      one step: ui, data, fit, live, recorded, results
    python showcase.py --check         checks that the packages and the files are there, and stops

  1  ui        The web page: starts reactor_ui.py and opens it (the advisor on the virtual reactor).
  2  data      The three public data sets the model was tested on, and the workbook with the rows used.
  3  fit       Does our model fit real measurements?  Four simple reactions fitted to half of a real
               catalyst's 216 runs and tested on the other half (about half a minute); a figure opens.
  4  live      The feedback loop on real data, run by run: 5 measured runs in, advice for the 6th, the
               measured yield back, advice for the 7th ... next to a rule-of-thumb routine (about 2 min).
     recorded  The same campaign as recorded earlier (instant: for when there is no time or no Python).
  5  results   The stored results of the full comparison (30 + 10 campaigns, the heat check, the ageing
               check) as one page in the browser.

Needs Python 3.10+ with numpy, scipy, scikit-learn and matplotlib (pip install -r requirements.txt).
Nothing is sent anywhere: the page is served from this machine and the data is read from validation/data/.
"""
import os
import sys
import csv
import json
import time
import html
import atexit
import socket
import argparse
import subprocess
import webbrowser
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
VAL = os.path.join(ROOT, "validation")
OUT = os.path.join(ROOT, "showcase_output")
RES = os.path.join(VAL, "results")
RULE = "-" * 100
UI = dict(proc=None, url=None)


def say(text=""):
    print(text, flush=True)


def title(text):
    say("\n" + "=" * 100)
    say(text)
    say("=" * 100)


def open_file(path):
    """Open a file with the program the computer uses for it; the path is always printed as well."""
    say(f"   -> {path}")
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)                                    # noqa: only on Windows
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        say(f"      (could not open it by itself: {e}; open it by hand)")


def read_json(*parts):
    p = os.path.join(RES, *parts)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def read_text(*parts):
    p = os.path.join(RES, *parts)
    if not os.path.exists(p):
        return ""
    with open(p, encoding="utf-8") as fh:
        return fh.read()


# ============================================================================================ check
PACKAGES = (("numpy", "numpy"), ("scipy", "scipy"), ("sklearn", "scikit-learn"), ("matplotlib", "matplotlib"))
FILES = ("reactor_ui.py", "ui/index.html", "smart/advisor.py", "bo/loop.py", "validation/ocm_replay.py", "validation/demo_feedback_loop.py",
         "validation/data/ocm_nguyen/ocm_hte.csv", "validation/data/methanol_slotboom/Data_Methanol_Kinetics.csv",
         "validation/data/methanol_kaps/DataInfo.csv", "validation/results/ocm_replay/summary.json",
         "validation/results/methanol_replay/summary.json", "figures/validation_vs_rule_of_thumb.png")


def check(quiet=False):
    """True when everything the showcase needs is here. Says what is missing and how to get it."""
    ok = True
    if sys.version_info < (3, 10):
        say(f"Python {sys.version.split()[0]} is too old: 3.10 or newer is needed.")
        ok = False
    missing = []
    for mod, pip in PACKAGES:
        try:
            __import__(mod)
        except Exception:
            missing.append(pip)
    if missing:
        say("Missing Python packages: " + ", ".join(missing) + "\n   install them with:   python -m pip install -r requirements.txt")
        ok = False
    gone = [f for f in FILES if not os.path.exists(os.path.join(ROOT, f))]
    if gone:
        say("Missing files:\n   " + "\n   ".join(gone))
        if any(f.startswith("validation/data/") for f in gone):
            say("   the data files are downloaded with:   python validation/fetch_data.py")
        ok = False
    if ok and not quiet:
        say("Everything the showcase needs is here (Python %s, numpy, scipy, scikit-learn, matplotlib, the data, the results)." % sys.version.split()[0])
    return ok


# ============================================================================================ 1. the web page
CUES = """   What to click, in this order:
     1. "Load 5 screening runs (virtual)"   the operator's five first runs appear in the table
     2. "Get advice"                         the next run, with the reasons and what the model expects
     3. "Run it on the virtual reactor"      the result goes back into the table: this is the feedback loop.
                                             "Get advice" again, or "Simulate 5 days" to let it run on
     4. scroll down:
          What the model learned             the rate constants and activation energies it has fitted
          Catalyst health                    "Do a check run" a few times: activity, forecast, when to change the bed
          What the model takes into account  the list of everything the model uses
          Your reaction (top of the page)    building blocks, the heat of reaction and the equilibrium ceiling
   The page stays open until you leave this menu."""


def free_port(first=8765):
    for port in range(first, first + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return first


def stop_ui():
    if UI["proc"] is not None and UI["proc"].poll() is None:
        UI["proc"].terminate()


def step_ui(browser=True):
    title("1. The web page: the advisor on the virtual reactor")
    if UI["proc"] is None or UI["proc"].poll() is not None:
        port = free_port()
        UI["url"] = f"http://127.0.0.1:{port}/"
        UI["proc"] = subprocess.Popen([sys.executable, os.path.join(ROOT, "reactor_ui.py"), "--port", str(port), "--no-browser"],
                                      cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(stop_ui)
        say("   starting the page ...")
        for _ in range(120):                                       # the first start imports the model: a few seconds
            try:
                urllib.request.urlopen(UI["url"], timeout=1).read(64)
                break
            except Exception:
                if UI["proc"].poll() is not None:
                    say("   The page did not start. Try it by hand:   python reactor_ui.py")
                    return False
                time.sleep(0.5)
    say(f"   The page is at {UI['url']}")
    if browser:
        webbrowser.open(UI["url"])
    say(CUES)
    return True


# ============================================================================================ 2. the data
def step_data(open_books=True):
    title("2. The real data: three public data sets, measured by other groups")
    p = os.path.join(VAL, "data", "ocm_nguyen", "ocm_hte.csv")
    by = {}
    with open(p, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            by.setdefault(r["Name"].strip(), []).append(r)
    full = {k: v for k, v in by.items() if len(v) == 216 and k != "Blank"}
    best = max(full, key=lambda k: max(float(r["C2y"]) for r in full[k]))
    rows = full[best]
    lv = lambda k: sorted({float(r[k]) for r in rows})
    m, e, a = read_json("methanol_replay", "summary.json"), read_json("methanol_equilibrium", "summary.json"), read_json("ageing_kaps", "summary.json")
    say(f"""
   A. Oxidative coupling of methane (methane + oxygen -> ethane/ethylene, CO, CO2)
      Nguyen et al., ACS Catalysis 2020.  {sum(len(v) for v in by.values())} measured runs in a fixed-bed rig, {len(full)} catalysts with a
      full table of 216 conditions each: {len(lv('Temp'))} temperatures ({lv('Temp')[0]:.0f}-{lv('Temp')[-1]:.0f} C), {len(lv('Total_flow'))} total flows, {len(lv('CH4/O2'))} methane/oxygen
      ratios, 3 dilutions.  Best C2 yield of {best}: {max(float(r['C2y']) for r in rows):.1f} %.
      Used for: the advisor against a rule of thumb, replayed on the 10 best catalysts.

   B. Methanol synthesis from CO2/CO/H2 on Cu/ZnO/Al2O3
      Slotboom et al., Chemical Engineering Journal 2020.  {e['n'] if e else 94} plug-flow runs, 20-50 bar, 180-260 C.
      Used for: does knowing the heat of reaction help ({e['n'] if e else 94} runs), and a second replay ({m['pool'] if m else 83} runs, best yield {m['pool_best'] if m else 28.3:.1f} %).

   C. Ageing of a methanol catalyst over months
      Kaps et al., Max Planck Society (Edmond) 2026.  Two charges: {a['5']['points'] if a else 15} activity points over {a['5']['days'] if a else 119:.0f} days and
      {a['6']['points'] if a else 43} points over {a['6']['days'] if a else 162:.0f} days.  Used for: does the twin's ageing law describe a real catalyst.

   In all three, nothing is simulated: a "result" is a number looked up in the published table.
   A and the second methane-coupling file are free to use but may not be passed on; B and C are CC BY 4.0.""")
    if open_books:
        for f in (os.path.join(VAL, "data", "tested_datasets.xlsx"), os.path.join(VAL, "public_datasets.xlsx")):
            if os.path.exists(f):
                open_file(f)
    return True


# ============================================================================================ 3. the fit
def step_fit(show=True):
    title("3. Does our model fit real measurements?")
    say("   Four simple reactions (coupling to C2, methane to CO, C2 burnt to CO, CO to CO2), the same kind the twin uses.\n"
        "   Their rate constants and activation energies are fitted to 108 of a real catalyst's 216 runs, and the model then\n"
        "   predicts the other 108 runs, which it has not seen.  Fitting ...")
    sys.path.insert(0, VAL)
    import numpy as np
    import ocm_replay as O
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = O.load()
    name = max(data, key=lambda k: data[k]["y"].max())
    t0 = time.time()
    q = O.fit_quality(data[name], points=True, halves_only=True)
    d = q["fitted on 108, tested on the other 108"]
    say(f"\n   Catalyst {name}, done in {time.time() - t0:.0f} s.  On the 108 runs it had NOT seen:")
    say(f"      share of the variation it explains (R2):   C2 yield {d['r2_C2']:.2f}    CO yield {d['r2_CO']:.2f}    CO2 yield {d['r2_CO2']:.2f}")
    say(f"      typical miss of the C2 yield:              {d['rmse_C2']:.1f} points (the yields run from 0 to {d['measured'][:, 0].max():.0f} %)")
    say(f"      fitted activation energies (kJ/mol):       " + ", ".join(f"{n} {int(v)}" for n, v in zip(("coupling", "CH4 to CO", "C2 burnt", "CO to CO2"), d["Ea_kJ"])))
    say("   A rough picture, not a precise one: it gets the trends (what temperature, oxygen and flow do) and misses detail.\n"
        "   That is the point of the advisor: this physics steers, and a correction learns from the runs what the physics misses.")
    blue, ink, ink2, line, surface = "#2a78d6", "#141820", "#4a5160", "#d7dbe3", "#fcfcfb"
    plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.edgecolor": line, "axes.labelcolor": ink2, "text.color": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": line, "grid.linewidth": 0.6, "figure.facecolor": surface,
                         "axes.facecolor": surface, "savefig.facecolor": surface})
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 5.4))
    for j, (ax, what, r2) in enumerate(zip(axs, ("C2 (ethane + ethylene)", "CO", "CO2"), (d["r2_C2"], d["r2_CO"], d["r2_CO2"]))):
        me, pr = d["measured"][:, j], d["predicted"][:, j]
        top = 1.06 * max(me.max(), pr.max())
        ax.plot([0, top], [0, top], color=ink2, lw=1, ls=(0, (4, 3)))
        ax.scatter(me, pr, s=34, color=blue, edgecolor=surface, linewidth=0.8, zorder=3)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.set_xlabel(f"measured {what.split()[0]} yield, %")
        ax.set_ylabel("predicted by the model, %" if j == 0 else "")
        ax.set_title(f"{what}\nexplains {100 * max(r2, 0):.0f} % of the variation (R2 = {r2:.2f})", loc="left", fontsize=11, color=ink)
    fig.suptitle(f"Real data, {name}: four simple reactions fitted to 108 measured runs, tested on the 108 other runs\n"
                 "Each dot is one of those 108 runs. On the dashed line the prediction is exact.",
                 x=0.01, ha="left", fontsize=12, color=ink)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.13, top=0.80, wspace=0.2)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "fit_real_data.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    if show:
        open_file(path)
    else:
        say(f"   -> {path}")
    return True


# ============================================================================================ 4. the live loop
def step_live(pause=True, runs=12, advisor="v5", show=True):
    title("4. Live on real data: the advisor against a rule of thumb, run by run")
    say("   Both are given the same 5 measured runs.  The advisor then advises run 6; its measured yield is looked up in the\n"
        "   published table and fed back; the model is fitted again; it advises run 7; and so on.  The rule of thumb does the\n"
        "   same with a fixed script (low conversion: hotter, more oxygen, longer contact; low selectivity: less oxygen ...).")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "live_campaign.png")
    cmd = [sys.executable, os.path.join(VAL, "demo_feedback_loop.py"), "--runs", str(runs), "--advisor", advisor, "--plot", path]
    if pause:
        cmd.append("--pause")
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"))
    code = subprocess.call(cmd, cwd=ROOT, env=env)
    if code != 0:
        say("   The live run stopped. The recorded one shows the same campaign:   python showcase.py --step recorded")
        return False
    if show and os.path.exists(path):
        open_file(path)
    return True


def step_recorded(show=True):
    title("4b. The same campaign, as recorded earlier")
    text = read_text("demo_feedback_loop", "transcript.txt")
    if not text:
        say("   No recorded campaign here.")
        return False
    say(text)
    fig = os.path.join(RES, "demo_feedback_loop", "campaign.png")
    if show and os.path.exists(fig):
        open_file(fig)
    return True


# ============================================================================================ 5. the stored results
CSS = """
:root{--ink:#141820;--ink2:#4a5160;--line:#d7dbe3;--bg:#fcfcfb;--card:#ffffff;--blue:#2a78d6;--orange:#eb6834}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Arial,Helvetica,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 28px 80px}
h1{font-size:30px;margin:0 0 6px}h2{font-size:22px;margin:44px 0 8px;padding-top:18px;border-top:1px solid var(--line)}
p{margin:8px 0;max-width:86ch}.lead{color:var(--ink2);font-size:17px}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile b{display:block;font-size:30px;line-height:1.15}.tile span{color:var(--ink2);font-size:14px}
.tile small{display:block;color:var(--ink2);margin-top:4px;font-size:13px}
table{border-collapse:collapse;width:100%;margin:12px 0;background:var(--card);font-size:14.5px}
th,td{border:1px solid var(--line);padding:7px 10px;text-align:left;vertical-align:top}
th{background:#f1f3f6;font-weight:600}tr.hero td{font-weight:600}tr.rule td{background:#fdf1ea}
img{max-width:100%;border:1px solid var(--line);border-radius:10px;margin:10px 0;background:#fff}
.note{color:var(--ink2);font-size:14.5px}ul{margin:6px 0 6px 20px;padding:0}li{margin:4px 0}
@media(max-width:900px){.tiles{grid-template-columns:repeat(2,1fr)}}
"""


def md_table(md, hero=(), rule=()):
    """The pipe tables of a summary.md as HTML tables (rows whose first cell starts with a `hero` or `rule` text are marked)."""
    out, rows = [], []

    def flush():
        if rows:
            head, body = rows[0], rows[2:]
            cell = lambda c: html.escape(c).replace(" ± ", "&nbsp;±&nbsp;").replace(" %", "&nbsp;%")
            t = ["<table><thead><tr>" + "".join(f"<th>{cell(c)}</th>" for c in head) + "</tr></thead><tbody>"]
            for r in body:
                cls = "hero" if any(r[0].startswith(h) for h in hero) else "rule" if any(r[0].startswith(h) for h in rule) else ""
                t.append(f'<tr class="{cls}">' + "".join(f"<td>{cell(c)}</td>" for c in r) + "</tr>")
            out.append("".join(t) + "</tbody></table>")
            rows.clear()

    for ln in md.splitlines():
        if ln.startswith("|"):
            rows.append([c.strip().replace("+-", "±") for c in ln.strip().strip("|").split("|")])
        else:
            flush()
    flush()
    return out


def step_results(show=True):
    title("5. The stored results: the full comparison on real data")
    o, m = read_json("ocm_replay", "summary.json"), read_json("methanol_replay", "summary.json")
    if not (o and m):
        say("   The result files are not here (validation/results/*/summary.json).")
        return False
    om, mm = o["methods"], m["methods"]
    hero = "advisor_v7" if "advisor_v7" in om else "advisor"
    L1, L2 = om["advisor_log"]["learning"], mm["advisor_log"]["learning"]
    say(f"""
   Best yield found, as a share of the best yield in the data:

                                            methane coupling            methanol synthesis
                                            {o['budget']} runs, {om['rules']['campaigns']} campaigns       {m['budget']} runs, {mm['rules']['campaigns']} starts
      our advisor (the page's, v7)          {om[hero]['at_end']:5.1f} %                     (not run)
      our advisor (v5)                      {om['advisor']['at_end']:5.1f} %                     {mm['advisor']['at_end']:5.1f} %
      v5, feedback switched off             {om['advisor_frozen']['at_end']:5.1f} %                     {mm['advisor_frozen']['at_end']:5.1f} %
      rule of thumb                         {om['rules']['at_end']:5.1f} %                     {mm['rules']['at_end']:5.1f} %
      one knob at a time                    {om['ofat']['at_end']:5.1f} %                     (not run)
      random choice                         {om['random']['at_end']:5.1f} %                     {mm['random']['at_end']:5.1f} %

   Does it learn?  Its typical miss on conditions it has not seen:  {L1['rmse_unseen'][0]:.1f} -> {L1['rmse_unseen'][-1]:.1f} points (methane coupling),
                                                                    {L2['rmse_unseen'][0]:.1f} -> {L2['rmse_unseen'][-1]:.1f} points (methanol).""")
    t_ocm = md_table(read_text("ocm_replay", "summary.md"), hero=("the advisor, v7",), rule=("rules of thumb",))
    t_me = md_table(read_text("methanol_replay", "summary.md"), hero=("the advisor (told",), rule=("rules of thumb",))
    t_eq = md_table(read_text("methanol_equilibrium", "summary.md"), hero=("told the published",))
    t_age = md_table(read_text("ageing_kaps", "summary.md"))
    img = lambda f, alt: f'<img src="figures/{f}" alt="{html.escape(alt)}">' if os.path.exists(os.path.join(ROOT, "figures", f)) else ""
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ACOD310 - checks against real data</title><style>{CSS}</style></head><body><main>
<h1>Checks against real data</h1>
<p class="lead">ACOD310: a digital twin and a smart advisor for a catalytic fixed-bed reactor. Everything else in the project is tested on
the twin's own virtual reactor. Here the advisor is replayed on measurements other groups published: it may only pick conditions that were
really measured, and the "result" of a run is looked up in the published table. Nothing is simulated.</p>
<div class="tiles">
<div class="tile"><span>Methane coupling, after {o['budget']} runs</span><b>{om[hero]['at_end']:.0f} % <span>vs {om['rules']['at_end']:.0f} %</span></b><small>our advisor vs a rule of thumb, share of the best yield in the data ({om['rules']['campaigns']} campaigns)</small></div>
<div class="tile"><span>Methanol synthesis, after {m['budget']} runs</span><b>{mm['advisor']['at_end']:.0f} % <span>vs {mm['rules']['at_end']:.0f} %</span></b><small>our advisor vs a rule of thumb ({mm['rules']['campaigns']} starts)</small></div>
<div class="tile"><span>Feedback switched off</span><b>{om['advisor']['at_end']:.0f} % <span>&rarr; {om['advisor_frozen']['at_end']:.0f} %</span></b><small>the same advisor (v5) when it is not told the results after run 5</small></div>
<div class="tile"><span>Its miss on unseen conditions</span><b>{L1['rmse_unseen'][0]:.1f} <span>&rarr; {L1['rmse_unseen'][-1]:.1f} points</span></b><small>the model's error on conditions it was never given, run 5 to run {o['budget']}</small></div>
</div>

<h2>1. Against a rule of thumb, and does it learn?</h2>
<p>The rule of thumb is a fixed script: look at the conversion and selectivity of the best run so far, apply the textbook rule, repeat a change
that worked. It is a generous version: it already knows which knobs matter. Every method starts from the same 5 runs.</p>
{img("validation_vs_rule_of_thumb.png", "The advisor against a rule of thumb on both data sets, and its model's error run by run")}
<p><b>Methane coupling</b> (Nguyen et al., ACS Catal. 2020): {len(o['catalysts'])} catalysts &times; {o['seeds']} starting points, {o['budget']} runs each, out of 216 measured conditions per catalyst.
The page's advisor (v7) is ahead of the rule of thumb in 20 of 30 campaigns and behind in 8 (paired test, p = 0.014). The older v5's lead
(+4 points) is too small to be sure of.</p>
{t_ocm[0] if t_ocm else ""}
<p><b>Methanol synthesis</b> (Slotboom et al., Chem. Eng. J. 2020): {m['seeds']} starting sets of 5 low-pressure runs, {m['budget']} runs each, out of {m['pool']} measured runs.
The advisor is ahead of the rule of thumb in 10 of 10. Keep in mind that this table is lopsided: 65 of its 83 runs are at 50 bar, where
all the good yields are, so even random choice does well here.</p>
{t_me[0] if t_me else ""}
<p class="note">Does it learn from the feedback, or only carry it along? After every run the whole model is fitted again on all runs so far: the rate constants and
activation energies of each reaction, the correction for what those reactions get wrong, and the width of its error bars. Two pieces of evidence:
with the feedback switched off after run 5 the same advisor does clearly worse (the rows above), and its error on conditions it has never been
shown falls from {L1['rmse_unseen'][0]:.1f} to {L1['rmse_unseen'][-1]:.1f} points (methane coupling) and from {L2['rmse_unseen'][0]:.1f} to {L2['rmse_unseen'][-1]:.1f} points (methanol).</p>

<h2>2. All methods on methane coupling</h2>
{img("validation_ocm_replay.png", "Best C2 yield found against the number of runs, per method")}

<h2>3. Does knowing the heat of reaction help?</h2>
<p>Methanol synthesis is limited by equilibrium, and the equilibrium moves with temperature according to the heat of reaction. The model was fitted
on the runs below 225 &deg;C and asked to predict the hotter ones. Told the published heats it predicts them; told nothing, the wrong sign, or
that the reactions only run one way, it fails (R2 below zero).</p>
{img("validation_methanol_heat.png", "Predicted against measured outlet of hot runs, by what the model is told about the heats")}
{t_eq[0] if t_eq else ""}

<h2>4. Catalyst ageing</h2>
<p>A real methanol catalyst loses activity fast at first and then slowly. The twin's first ageing law (the same share lost every day) expected 30 %
activity on day 37; it really came on day 86-87. This check failed first, and the model was changed because of it: it now also fits the order
of the ageing, and from the first 30 days it forecasts day 87 to 95.</p>
{img("validation_ageing.png", "A real catalyst's activity and the ageing laws fitted to its first 30 days")}
{"".join(t_age)}

<h2>5. The three data sets side by side</h2>
{img("validation_three_datasets.png", "The three real data sets side by side")}

<h2>What to keep in mind</h2>
<ul>
<li><b>The replay is a lookup, not a reactor.</b> A method can only be given conditions that were really measured; its proposal is moved to the nearest one not used yet. All methods are treated the same way.</li>
<li><b>Thirty campaigns on ten similar catalysts of one study</b> is a first check, not a benchmark.</li>
<li><b>The rules of thumb were written by us.</b> They are generous versions, but a chemist with experience of the chemistry could do better than a fixed script.</li>
<li><b>The model's picture of the whole table stays rough</b> (R2 about 0.3 to 0.7 on unseen conditions): good enough to steer by, not to quote predicted numbers from.</li>
<li><b>Oxygen was not measured</b> in the methane-coupling data; it is worked out from the products.</li>
<li><b>Feedback is the outlet composition (the GC reading), not the yield alone.</b></li>
</ul>
<p class="note">Data: Nguyen et al., ACS Catal. 2020, 10, 921-932 (CADS, Hokkaido University; free to use, not for redistribution) &middot; Slotboom et al.,
Chem. Eng. J. 389 (2020) 124181 (Mendeley Data, CC BY 4.0) &middot; Kaps et al., Edmond (Max Planck Society), doi 10.17617/3.ANXNFF (CC BY 4.0).
Full write-up: README section 3.18.</p>
</main></body></html>"""
    path = os.path.join(ROOT, "showcase_results.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(page)
    say("\n   The page with the tables and the figures:")
    if show:
        open_file(path)
    else:
        say(f"   -> {path}")
    return True


# ============================================================================================ the menu
STEPS = dict(ui=step_ui, data=step_data, fit=step_fit, live=step_live, recorded=step_recorded, results=step_results)
MENU = """
   1  The web page (the advisor on the virtual reactor)
   2  The real data we tested on
   3  Does our model fit real measurements?            (about half a minute)
   4  Live: advisor vs rule of thumb, run by run       (about 2 minutes; Enter between the runs)
   4r The same campaign as recorded earlier            (instant)
   5  The full comparison: tables and figures          (one page in the browser)
   a  All of it in order          q  Quit"""
KEYS = {"1": "ui", "2": "data", "3": "fit", "4": "live", "4r": "recorded", "5": "results"}


def run_all():
    for k, name in enumerate(("ui", "data", "fit", "live", "results")):
        if k:
            input("\n   [Enter for the next part] ")
        STEPS[name]()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="every step in order")
    ap.add_argument("--step", choices=sorted(STEPS), help="one step, then stop")
    ap.add_argument("--check", action="store_true", help="only check that everything needed is here")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser, figures or workbooks (they are written and their paths printed)")
    ap.add_argument("--no-pause", action="store_true", help="the live step without waiting for Enter between the runs")
    ap.add_argument("--runs", type=int, default=12, help="runs in the live campaign, the 5 first ones included")
    ap.add_argument("--advisor", default="v5", choices=("v5", "v6", "v7"), help="advisor of the live campaign (v5 is the quickest)")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.chdir(ROOT)
    show = not a.no_open
    args = dict(ui=dict(browser=show), data=dict(open_books=show), fit=dict(show=show), recorded=dict(show=show), results=dict(show=show),
                live=dict(pause=not a.no_pause, runs=a.runs, advisor=a.advisor, show=show))
    if a.check:
        raise SystemExit(0 if check() else 1)
    if not check(quiet=True):
        raise SystemExit(1)
    if a.step:
        ok = STEPS[a.step](**args[a.step])
        if a.step == "ui" and ok:
            input("\n   [Enter to stop the page] ")
        raise SystemExit(0 if ok else 1)
    if a.all:
        run_all()
    title("ACOD310: a digital twin and a smart advisor for a catalytic fixed-bed reactor")
    while True:
        say(MENU)
        try:
            k = input("\n   Your choice: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if k in ("q", "quit", "exit"):
            break
        if k == "a":
            run_all()
        elif k in KEYS:
            try:
                STEPS[KEYS[k]](**args[KEYS[k]])
            except KeyboardInterrupt:
                say("\n   (stopped)")
            except Exception as e:                                 # a meeting must go on: say it and return to the menu
                say(f"\n   This step stopped with: {e}")
    say("\n   Bye.")


if __name__ == "__main__":
    main()
