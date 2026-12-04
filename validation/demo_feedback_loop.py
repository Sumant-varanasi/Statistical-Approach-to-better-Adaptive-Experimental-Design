"""
The feedback loop on real data, step by step: 5 measured runs in, advice for the 6th out, the measured
yield of that run fed back, advice for the 7th, and so on, next to a rule-of-thumb routine.

    python validation/fetch_data.py                                   # once
    python validation/demo_feedback_loop.py                           # prints the whole campaign (about 2 min)
    python validation/demo_feedback_loop.py --pause                   # waits for Enter before every run (for a live demo)
    python validation/demo_feedback_loop.py --catalyst "Ti-Na2WO4/SiO2" --start 1 --runs 12 --advisor v7
    python validation/demo_feedback_loop.py --plot campaign.png       # also draws the campaign it has just run

The data: oxidative coupling of methane, Nguyen et al., ACS Catal. 2020 (see ocm_replay.py): one catalyst,
216 conditions that were really measured.  Nothing is simulated: "the measured yield" is looked up in that
table, at the measured condition nearest to what was advised and not used yet.

What happens at every step is exactly what the web page does when you add a run and press Get advice:
    SmartAdvisor.update(all runs so far)    fits the whole model again: the rate constants and activation
                                            energies of the four reactions (from the outlet compositions), the
                                            correction that learns what those reactions get wrong (from the
                                            yields), and how wide its own error bars should be
    SmartAdvisor.suggest(last run)          plans from the new model and gives the next run
The script prints what the model believed before each result and how its picture of the 200-odd conditions it
has NOT seen improves as results come back.  (The web page itself cannot take this data set: its operating
box ends at 577 C and this chemistry runs at 700-900 C.)
"""
import os
import sys
import argparse
import warnings
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ocm_replay as O

REACTIONS = ("coupling to C2", "methane to CO", "C2 burnt to CO", "CO to CO2")


def where(g, j):
    ph = g["phys"][j]
    return f"{ph[4] - 273.15:.0f} C, CH4 {ph[1]:.1f}, O2 {ph[2]:.1f}, Ar {ph[3]:.1f} mL/min"


def draw(path, trace, name, version, n_first, best_all):
    """The campaign just run: best C2 yield found so far (advisor and rule of thumb) and the model's miss on the
    conditions it has not seen, both against the number of runs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, ink2, line, surface = "#2a78d6", "#eb6834", "#141820", "#4a5160", "#d7dbe3", "#fcfcfb"
    plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.edgecolor": line, "axes.labelcolor": ink2, "text.color": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": line, "grid.linewidth": 0.6, "figure.facecolor": surface,
                         "axes.facecolor": surface, "savefig.facecolor": surface, "legend.frameon": False})
    n = len(trace["advisor"])
    x = np.arange(1, n + 1)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.6, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax.axvspan(0.5, n_first + 0.5, color=ink, alpha=0.05, lw=0)
    ax.plot([0.5, n + 0.2], [100, 100], color=ink2, lw=0.8, ls=(0, (4, 3)))
    ax.text(0.7, 100.8, f"the best of the 216 measured conditions ({best_all:.1f} % C2 yield)", color=ink2, fontsize=9, va="bottom")
    ends = dict(advisor=trace["advisor"][-1], rules=trace["rules"][-1])
    gap = 5.0 if abs(ends["advisor"] - ends["rules"]) < 5.0 else 0.0     # line ends that nearly meet: push the two labels apart
    for key, label, c, lw in (("rules", "rule of thumb", orange, 2.0), ("advisor", f"our advisor ({version})", blue, 2.6)):
        ax.plot(x, trace[key], color=c, lw=lw, marker="o", ms=5, mec=surface, mew=1, zorder=5 if key == "advisor" else 3)
        up = ends[key] >= max(ends.values())
        ax.text(n + 0.35, ends[key] + (gap / 2 if up else -gap / 2), f"{label}\n{ends[key]:.0f} %", color=ink, va="center", fontsize=10)
    ax.text((n_first + 1) / 2, ax.get_ylim()[0] + 1.5, f"{n_first} first runs\n(the same for both)",
            ha="center", va="bottom", color=ink2, fontsize=9)
    ax.set_xlim(0.5, n + 4.2)
    ax.set_ylim(ax.get_ylim()[0], 106)
    ax.set_xticks([1] + list(range(5, n + 1, 5)))
    ax.set_xlabel("runs done")
    ax.set_ylabel("best C2 yield found so far, % of the best there is")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"One campaign on real data: {name}\nevery point is a measured yield, looked up in the published table", loc="left", fontsize=11, color=ink)
    xm = np.arange(n_first, n_first + len(trace["miss"]))                # runs the model had been given when it made the prediction
    bx.plot(xm, trace["miss"], color=blue, lw=2.4, marker="o", ms=5, mec=surface, mew=1)
    bx.text(xm[0] + 0.3, trace["miss"][0], f"{trace['miss'][0]:.1f} points", color=ink, va="center", fontsize=10)
    bx.text(xm[-1] + 0.3, trace["miss"][-1], f"{trace['miss'][-1]:.1f}", color=ink, va="center", fontsize=10)
    bx.set_xlim(n_first - 0.5, xm[-1] + 2.2)
    bx.set_ylim(0, None)
    bx.set_xticks(xm)
    bx.set_xlabel("runs the model has been given")
    bx.set_ylabel("typical miss of its predicted yield on the\nconditions it has NOT seen, points")
    bx.grid(axis="x", visible=False)
    bx.set_title("Does it learn from the feedback?\nthe model is fitted again after every run", loc="left", fontsize=11, color=ink)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalyst", default=None, help="name as in the data set (default: the one with the highest best yield)")
    ap.add_argument("--start", type=int, default=0, help="which set of 5 first runs")
    ap.add_argument("--runs", type=int, default=15, help="runs in the campaign, the 5 first ones included")
    ap.add_argument("--advisor", default="v5", choices=("v5", "v6", "v7"), help="v5 is the quickest; v7's committee is the web page's default")
    ap.add_argument("--pause", action="store_true", help="wait for Enter before every run")
    ap.add_argument("--plot", default=None, help="file for a figure of this campaign (best yield so far and the model's miss, run by run)")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data = O.load()
    name = a.catalyst or max(data, key=lambda k: data[k]["y"].max())
    if name not in data:
        raise SystemExit(f"no catalyst '{name}' with a full grid; some that are there: " + ", ".join(sorted(data)[:8]) + ", ...")
    g = data[name]
    start = O.start_runs(g, a.start)
    best_all = float(g["y"].max())
    print(f"\nCatalyst {name}: 216 measured conditions, best C2 yield in the table {best_all:.1f} % (at {where(g, int(np.argmax(g['y'])))}).")
    print("The advisor and the rule of thumb are given the same 5 first runs:\n")
    for k, j in enumerate(start, 1):
        print(f"   run {k}: {where(g, j):48s} -> C2 yield {g['y'][j]:5.2f} %")
    print(f"\n   best so far: {g['y'][start].max():.2f} %  ({100 * g['y'][start].max() / best_all:.0f} % of the best there is)\n")

    rule_steps = []
    O.run_rules(g, start, a.runs, a.start * 100, on_step=lambda s, _: rule_steps.append(s))
    state = dict(prev=None, best_a=float(g["y"][start].max()), best_r=float(g["y"][start].max()))
    first = [100 * float(g["y"][start[:k]].max()) / best_all for k in range(1, len(start) + 1)]
    trace = dict(advisor=list(first), rules=list(first), miss=[])        # best so far in % of the best there is; the model's miss

    def show(step, adv):
        k = step["run"]
        if a.pause:
            input(f"   [Enter for run {k}] ")
        prev = state["prev"]
        print(f"--- run {k} " + "-" * 92)
        if prev is None:
            print(f"   The model, fitted to the 5 first runs, misses the C2 yield of the 211 conditions it has not seen by "
                  f"{step['rmse_unseen']:.1f} points on average.")
        else:
            moved = max(range(4), key=lambda i: abs(step["Ea_kJ"][i] - prev["Ea_kJ"][i]))
            print(f"   Fed back: run {k - 1} gave {prev['measured']:.2f} % (the model had expected {prev['predicted']:.2f}). Fitted again on {k - 1} runs:")
            print(f"      its miss on the {216 - (k - 1)} conditions it has not seen: {prev['rmse_unseen']:.2f} -> {step['rmse_unseen']:.2f} points; "
                  f"fitted activation energy of '{REACTIONS[moved]}': {prev['Ea_kJ'][moved]:.0f} -> {step['Ea_kJ'][moved]:.0f} kJ/mol")
            print(f"      the condition it now believes best: {where(g, step['best_guess'])}"
                  + ("  (unchanged)" if step["best_guess"] == prev["best_guess"] else "  (changed)"))
        lo, hi = max(step["predicted"] - 1.64 * step["predicted_sd"], 0.0), step["predicted"] + 1.64 * step["predicted_sd"]   # a yield cannot be below 0
        state["best_a"] = max(state["best_a"], step["measured"])
        print(f"   ADVISOR      advises {where(g, step['condition'])}")
        print(f"                expects {step['predicted']:.1f} % (likely {lo:.1f} to {hi:.1f});  measured: {step['measured']:.2f} %"
              f"   -> best so far {state['best_a']:.2f} % ({100 * state['best_a'] / best_all:.0f} %)")
        r = rule_steps[k - len(start) - 1]
        state["best_r"] = max(state["best_r"], r["measured"])
        print(f"   RULE OF THUMB  {r['why']}: {where(g, r['condition'])}")
        print(f"                measured: {r['measured']:.2f} %   -> best so far {state['best_r']:.2f} % ({100 * state['best_r'] / best_all:.0f} %)")
        state["prev"] = step
        trace["advisor"].append(100 * state["best_a"] / best_all)
        trace["rules"].append(100 * state["best_r"] / best_all)
        trace["miss"].append(step["rmse_unseen"])

    corr = {"v5": "gp", "v6": "committee", "v7": "hybrid"}[a.advisor]
    O.run_advisor(g, start, a.runs, a.start * 100, correction=corr, on_step=show)
    print("\n" + "=" * 104)
    print(f"After {a.runs} runs ({a.runs - len(start)} chosen): the advisor ({a.advisor}) found {state['best_a']:.2f} % = {100 * state['best_a'] / best_all:.0f} % of the best "
          f"there is; the rule of thumb {state['best_r']:.2f} % = {100 * state['best_r'] / best_all:.0f} %.")
    print("One campaign is an illustration. The comparison over 10 catalysts x 3 starts is in validation/results/ocm_replay/summary.md.")
    if a.plot:
        draw(a.plot, trace, name, a.advisor, len(start), best_all)
        print(f"Figure: {a.plot}")


if __name__ == "__main__":
    main()
