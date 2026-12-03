"""
Is fitting the ORDER of the ageing worth it?  (on the virtual reactor, where the truth is known)

    python ageing_order_study.py            # 36 forecasts, about 9 minutes on 18 cores

A real catalyst was found to age fast at first and then slowly (validation/ageing_kaps.py), which
the twin's first law (the same share of activity lost every day) cannot follow.  The twin can now
also fit the order n of the ageing, da/dt = -d a^n (smart/kinetics.py: 'decay_n').  This study asks
what that costs when the catalyst really does age steadily.

Virtual catalysts of true order 1, 2 and 3 (complex network, 4 seeds each) are run for 30 runs:
the 5 screening runs, then runs near the base case, with run 1 repeated every fourth run (the
check runs).  The kinetics are fitted to the first 17, 21 and 25 runs, once with the benchmarked
ladder (first law only) and once with the order allowed, and each fit forecasts the activity at
run 30.  The virtual reactor's real loss is also faster when hotter, which neither fit knows.

Results: results/ageing_order_study/summary.json and summary.md.  ALL NUMBERS ARE PLACEHOLDERS.
"""
import os
import sys
import json
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smart.systems import SYSTEMS, scale, physical, base_case, screening_runs
from smart.kinetics import KineticFit, AGEING_MODELS
from smart.advisor import VirtualReactor

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "ageing_order_study")
CASES = ((1.0, 0.03), (2.0, 0.06), (3.0, 0.10))           # true order, first loss per day
SEEDS, FITS, N_RUNS = (0, 1, 2, 3), (17, 21, 25), 30


def aged_log(order, rate, n_runs, seed, every=4):
    vr = VirtualReactor("complex", seed=seed, deactivation=rate / 24.0, deact_order=order)
    rng = np.random.default_rng(seed)
    X = list(scale(screening_runs(base_case(seed))))
    while len(X) < n_runs:
        X.append(X[0].copy() if len(X) % every == 0 else np.clip(X[0] + rng.normal(0, 0.06, 5), 0.02, 0.98))
    X = np.array(X)
    gc = np.array([vr.run(x)["gc"] for x in X])
    return physical(X, 1.0), gc, vr.activity()


def one(args):
    order, rate, seed, n_fit = args
    S = SYSTEMS["complex"]
    ph, gc, a_end = aged_log(order, rate, N_RUNS, seed)
    h = np.full(n_fit, 24.0)
    first = KineticFit(S, seed=0).fit(ph[:n_fit], gc[:n_fit], hours=h)
    both = KineticFit(S, seed=0, models=AGEING_MODELS).fit(ph[:n_fit], gc[:n_fit], hours=h)
    t_end = 24.0 * N_RUNS
    return dict(order=order, seed=seed, n_fit=n_fit, true=100 * a_end, first_law=100 * float(first.activity([t_end])[0][0]),
                with_order=100 * float(both.activity([t_end])[0][0]), model=both.model, order_fitted=both.describe().get("order"))


def main():
    os.makedirs(OUT, exist_ok=True)
    raw = os.path.join(OUT, "raw.json")
    if os.path.exists(raw):
        with open(raw) as fh:
            res = json.load(fh)
    else:
        from concurrent.futures import ProcessPoolExecutor
        jobs = [(o, r, s, n) for o, r in CASES for s in SEEDS for n in FITS]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=min(18, os.cpu_count() or 4)) as ex:
            res = list(ex.map(one, jobs))
        print(f"{len(res)} forecasts in {time.time() - t0:.0f} s")
        with open(raw, "w") as fh:
            json.dump(res, fh, indent=1)
    rows = {}
    for o, _ in CASES:
        rr = [r for r in res if r["order"] == o]
        e1 = np.array([r["first_law"] - r["true"] for r in rr])
        e2 = np.array([r["with_order"] - r["true"] for r in rr])
        early = [r for r in rr if r["n_fit"] == min(FITS)]
        rows[int(o)] = dict(n=len(rr), first_mae=float(np.abs(e1).mean()), order_mae=float(np.abs(e2).mean()), first_bias=float(e1.mean()),
                            order_bias=float(e2.mean()), first_worst=float(e1[np.argmax(np.abs(e1))]), order_worst=float(e2[np.argmax(np.abs(e2))]),
                            first_early=float(np.mean([abs(r["first_law"] - r["true"]) for r in early])),
                            order_early=float(np.mean([abs(r["with_order"] - r["true"]) for r in early])),
                            order_fitted=float(np.mean([r["order_fitted"] for r in rr if r["order_fitted"] is not None])),
                            picked_order=int(sum(r["order_fitted"] is not None for r in rr)))
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    words = {1: "steadily (order 1)", 2: "fast at first, then slower (order 2)", 3: "fast at first, then much slower (order 3)"}
    lines = ["# Fitting the order of the ageing, on the virtual reactor", "",
             f"Error of the forecast activity at run {N_RUNS}, in points of activity (100 = fresh), from fits on the first "
             f"{', '.join(map(str, FITS))} runs; {len(SEEDS)} seeds each. Minus = the catalyst called more worn than it is.", "",
             "| The virtual catalyst really ages | first law only: typical error | bias | worst | order allowed: typical error | bias | worst | order it fits |",
             "|---|---|---|---|---|---|---|---|"]
    for o, r in rows.items():
        lines.append(f"| {words[o]} | {r['first_mae']:.1f} | {r['first_bias']:+.1f} | {r['first_worst']:+.1f} | {r['order_mae']:.1f} | {r['order_bias']:+.1f} | "
                     f"{r['order_worst']:+.1f} | {r['order_fitted']:.1f} |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
