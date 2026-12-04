"""
The feedback loop on real data, step by step: 5 measured runs in, advice for the 6th out, the measured
yield of that run fed back, advice for the 7th, and so on, next to a rule-of-thumb routine.

    python validation/fetch_data.py                                   # once
    python validation/demo_feedback_loop.py                           # prints the whole campaign (about 2 min)
    python validation/demo_feedback_loop.py --pause                   # waits for Enter before every run (for a live demo)
    python validation/demo_feedback_loop.py --catalyst "Ti-Na2WO4/SiO2" --start 1 --runs 12 --advisor v7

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalyst", default=None, help="name as in the data set (default: the one with the highest best yield)")
    ap.add_argument("--start", type=int, default=0, help="which set of 5 first runs")
    ap.add_argument("--runs", type=int, default=15, help="runs in the campaign, the 5 first ones included")
    ap.add_argument("--advisor", default="v5", choices=("v5", "v6", "v7"), help="v5 is the quickest; v7's committee is the web page's default")
    ap.add_argument("--pause", action="store_true", help="wait for Enter before every run")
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

    corr = {"v5": "gp", "v6": "committee", "v7": "hybrid"}[a.advisor]
    O.run_advisor(g, start, a.runs, a.start * 100, correction=corr, on_step=show)
    print("\n" + "=" * 104)
    print(f"After {a.runs} runs ({a.runs - len(start)} chosen): the advisor ({a.advisor}) found {state['best_a']:.2f} % = {100 * state['best_a'] / best_all:.0f} % of the best "
          f"there is; the rule of thumb {state['best_r']:.2f} % = {100 * state['best_r'] / best_all:.0f} %.")
    print("One campaign is an illustration. The comparison over 10 catalysts x 3 starts is in validation/results/ocm_replay/summary.md.")


if __name__ == "__main__":
    main()
