"""
Does telling the advisor the heat of reaction help?

    python heat_study.py                 # 5 seeds x 4 variants, 25 runs each (about 25 minutes)
    python heat_study.py --seeds 3       # quicker
    python heat_study.py --only wrong    # one variant only (run the four side by side, then once without --only)

The main reaction of the complex network, A + B <=> C, gives off heat (-120 kJ/mol), so its
equilibrium moves back toward the feeds as the bed gets hotter.  The advisor is given the SAME
reactions four times and only what it is told about that heat differs:

    right     the true heat and entropy (-120 kJ/mol, -170 J/mol/K): "gives off heat"
    neutral   "hardly any heat": 0 kJ/mol, with the equilibrium constant still right at 300 C
    wrong     the wrong direction: +120 kJ/mol ("takes in heat"), constant again right at 300 C
    one_way   not told that the reaction runs both ways at all (no equilibrium)

Everything else is the same: the virtual reactor (which has the true heat), the 5 screening runs,
the seeds, the step limits, the v5 advisor (physics + Gaussian-process correction).  Scored by the
TRUE profit of the settings the advisor recommends (the virtual reactor knows it; the advisor never
sees it) against the best profit there is.

Results go to results/heat_study/ (summary.json, summary.md, one .npz per campaign).
ALL NUMBERS ARE PLACEHOLDERS, like the rest of the twin.
"""
import os
import sys
import copy
import json
import time
import argparse
import warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smart.systems import SYSTEMS, R, T_REF, unscale
from smart.advisor import run_smart, true_optimum

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "heat_study")
VARIANTS = ("right", "neutral", "wrong", "one_way")
WORDS = dict(right="told the true heat (gives off heat, -120 kJ/mol)",
             neutral="told 'hardly any heat' (0 kJ/mol)",
             wrong="told the wrong direction (takes in heat, +120 kJ/mol)",
             one_way="not told that the reaction runs both ways")


def model_for(variant):
    """The complex network as the advisor is given it, with the heat of the main reaction as told."""
    S = SYSTEMS["complex"]
    if variant == "right":
        return None                                         # run_smart then uses the right network
    M = copy.deepcopy(S)
    M.name = f"complex_heat_{variant}"
    dH, dS = S.thermo[0]
    lnK_ref = -dH / (R * T_REF) + dS / R                    # the equilibrium constant at 300 C stays right
    if variant == "neutral":
        M.thermo[0] = (0.0, R * lnK_ref)
    elif variant == "wrong":
        M.thermo[0] = (-dH, R * lnK_ref - dH / T_REF)
    elif variant == "one_way":
        M.thermo[0] = None
        M.rev[0, :] = 0
    else:
        raise ValueError(variant)
    M.dH = M.dH.copy()
    M.dH[0] = M.thermo[0][0] if M.thermo[0] else 0.0
    return M


def one(variant, seed, budget):
    path = os.path.join(OUT, f"{variant}_s{seed}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in ("rec", "y_true", "X")}
    t0 = time.time()
    h = run_smart("complex", budget=budget, seed=seed, model=model_for(variant))
    out = dict(rec=np.asarray(h["rec"], float), y_true=np.asarray(h["y_true"], float), X=np.asarray(h["X"], float))
    np.savez(path, seconds=time.time() - t0, variant=variant, seed=seed, **out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", type=int, default=25)
    ap.add_argument("--only", default="", help="run just these variants (comma-separated) and stop: for running the four side by side")
    a = ap.parse_args()
    if a.only:
        os.makedirs(OUT, exist_ok=True)
        for v in a.only.split(","):
            for s in range(a.seeds):
                t0 = time.time()
                h = one(v, s, a.budget)
                print(f"{v:8s} seed {s}: recommended at the end {h['rec'][-1]:6.2f}   ({time.time() - t0:4.0f} s)", flush=True)
        return
    os.makedirs(OUT, exist_ok=True)
    f_opt = true_optimum("complex")["f_opt"]
    rows = {}
    for v in VARIANTS:
        fin, mean_rec, earned, T_adv = [], [], [], []
        for s in range(a.seeds):
            t0 = time.time()
            h = one(v, s, a.budget)
            rec = h["rec"]
            fin.append(rec[-1])
            mean_rec.append(np.mean(rec[len(rec) - 2 * (a.budget - 5):]))      # the advised part of the campaign
            earned.append(np.sum(h["y_true"][5:]))
            T_adv.append(np.mean(unscale(h["X"][5:])[:, 4]) - 273.15)
            print(f"{v:8s} seed {s}: recommended at the end {rec[-1]:6.2f}   mean advised temperature "
                  f"{T_adv[-1]:5.0f} C   ({time.time() - t0:4.0f} s)", flush=True)
        rows[v] = dict(words=WORDS[v], final=fin, final_mean=float(np.mean(fin)), final_sd=float(np.std(fin)),
                       pct_of_best=float(100 * np.mean(fin) / f_opt), earned_mean=float(np.mean(earned)),
                       T_advised_mean=float(np.mean(T_adv)))
    base = np.array(rows["right"]["final"])
    for v in VARIANTS:
        d = np.array(rows[v]["final"]) - base
        rows[v].update(vs_right=float(np.mean(d)), worse_in=int(np.sum(d < -0.05)), better_in=int(np.sum(d > 0.05)))
    summary = dict(system="complex", budget=a.budget, seeds=a.seeds, f_opt=float(f_opt), advisor="v5 (physics + GP)", variants=rows)
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    lines = [f"# Does telling the advisor the heat of reaction help?", "",
             f"Complex network, {a.budget} runs per campaign (5 screening + {a.budget - 5} advised), {a.seeds} seeds, v5 advisor. "
             f"Best profit there is: {f_opt:.2f} per hour. All numbers are placeholders.", "",
             "| What the advisor is told about A + B <=> C | profit of its final recommendation | % of the best | vs the true heat | "
             "profit earned over the advised runs | mean advised temperature |",
             "|---|---|---|---|---|---|"]
    for v in VARIANTS:
        r = rows[v]
        lines.append(f"| {r['words']} | {r['final_mean']:.2f} +- {r['final_sd']:.2f} | {r['pct_of_best']:.0f} % | "
                     f"{r['vs_right']:+.2f} (worse in {r['worse_in']} of {a.seeds}, better in {r['better_in']}) | "
                     f"{r['earned_mean']:.0f} | {r['T_advised_mean']:.0f} C |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
