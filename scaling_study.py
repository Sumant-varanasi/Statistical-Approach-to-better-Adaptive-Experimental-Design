"""
What a bigger reaction network costs: computing time and the noise of the predictions.

    python scaling_study.py                 # -> analysis_scaling/scaling_summary.json, figures/scaling_*.png
    python scaling_study.py --quick         # fewer sizes and seeds, a minute

THE QUESTION (raised in a meeting with Prof. Khare).  The twin predicts a run by solving the mass
balance along the catalyst bed, one differential equation per species.  A carbon-coupling chemistry
(CO2 to C1, C2, C3, ... products) has one more species and one more reaction for every carbon number.
How fast does the computing time grow, and how much noisier do the predictions get, when the number
of runs stays what a laboratory can afford?

THE NETWORKS.  A chain with n reactions, built like the building blocks build it (power-law rates,
two parameters per reaction):

    A + B -> C            the first product (C1)
    C + A -> D1           one more carbon (C2)
    D1 + A -> D2          (C3)  ...                  n reactions, n + 3 species with the inert

WHAT IS MEASURED, for n = 1 ... 16:
  time_sim     one call of the bed model for 256 settings (what the advisor repeats when it plans a run)
  time_fit     one fit of the rate constants and activation energies to the runs
  noise        the rates are fitted to RUNS noisy runs of the virtual reactor (GC noise as in the twin,
               the model has exactly the true reactions, so the only error is the noise), then 200 unseen
               settings are predicted.  Reported: the typical miss of the outlet composition against the
               noise-free truth, relative to the amount of each product (%), and the spread of the fitted
               activation energies.  Repeated over seeds.

ALL NUMBERS ARE PLACEHOLDERS, like the rest of the twin: the trend is the result, not the values.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import json
import time
import argparse
import warnings
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from smart.systems import ReactionSystem, theta_from, unscale, feasible, R, T_REF, WCAT, A_SPEC
from smart.kinetics import KineticFit, GC_NOISE_REL, GC_NOISE_ABS
from scipy.stats import qmc

OUT = os.path.join(HERE, "analysis_scaling")
FIG = os.path.join(HERE, "figures")
# the window the runs are spread over: P bar, A, B, inert mL/min, T K (a laboratory's working range, not the safety box)
BOX = np.array([[5.0, 10.0, 10.0, 5.0, 520.0], [30.0, 40.0, 40.0, 20.0, 620.0]])
K_FIRST, K_GROW = 2.0e-7, 4.0e-7
PRICES = dict(v_C=1.0, c_feed=0.2, c_inert=0.02, c_comp=0.03, c_cat=3.0, disposal={})


def chain(n):
    """A + B -> C, then n - 1 growth steps that each add one A."""
    prod = ["C"] + [f"D{k}" for k in range(1, n)]
    species = ["A", "B"] + prod + ["I"]
    ns = len(species)
    nu, fwd = np.zeros((ns, n)), np.zeros((n, ns))
    nu[0, 0], nu[1, 0], nu[2, 0] = -1, -1, 1
    fwd[0, 0] = fwd[0, 1] = 1
    for j in range(1, n):
        nu[0, j], nu[1 + j, j], nu[2 + j, j] = -1, -1, 1
        fwd[j, 0] = fwd[j, 1 + j] = 1
    k = [K_FIRST] + [K_GROW] * (n - 1)
    Ea = [70e3] + [80e3 + 3e3 * (j % 4) for j in range(1, n)]
    return ReactionSystem(f"chain{n}", species, nu, fwd, np.zeros((n, ns)), [None] * n,
                          theta_true=theta_from(k, Ea), theta_guess=theta_from([1e-6] * n, [90e3] * n),
                          K_inhib=0.0, prices=PRICES, dH=[0.0] * n, description=f"chain of {n} reactions")


def settings(m, seed):
    """m feasible settings spread over the operating range (scaled 0..1 -> physical, with the catalyst mass)."""
    ph = BOX[0] + qmc.Sobol(5, seed=seed).random(4 * m) * (BOX[1] - BOX[0])
    ph = ph[feasible(ph)][:m]
    return np.column_stack([ph, np.full(len(ph), WCAT)])


def truth(S, ph6):
    P, VA, VB, VI, T, W = ph6.T
    F, _ = S.simulate(P, VA, VB, VI, W, T, truth=True, method="lsoda")
    return F / F.sum(1, keepdims=True)


def one(n, runs, seed, n_test=200):
    S = chain(n)
    rng = np.random.default_rng(seed)
    ph = settings(runs, seed)
    y0 = truth(S, ph)
    y = np.maximum(y0 * (1 + GC_NOISE_REL * rng.standard_normal(y0.shape)) + GC_NOISE_ABS * rng.standard_normal(y0.shape), 0)
    y /= y.sum(1, keepdims=True)
    kf = KineticFit(S, seed=seed, models=("plain",))
    t0 = time.perf_counter()
    kf.fit(ph, y)
    t_fit = time.perf_counter() - t0
    test = settings(n_test, 10_000 + seed)
    yt = truth(S, test)
    yp = kf.predict_gc(test)
    prod = slice(2, 2 + n)                                           # the products
    rel = np.abs(yp[:, prod] - yt[:, prod]) / np.maximum(yt[:, prod], 1e-4)
    seen = yt[:, prod] > 2 * GC_NOISE_ABS                            # products the GC can tell from zero
    Ea_fit = kf.theta_kin[1::2] * R * T_REF / 1000.0
    Ea_true = S.theta_true[1::2] * R * T_REF / 1000.0
    big = settings(256, 77)
    P, VA, VB, VI, T, W = big.T
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        S.simulate(P, VA, VB, VI, W, T, theta=kf.theta_kin)
        ts.append(time.perf_counter() - t0)
    return dict(n=n, runs=runs, seed=seed, time_fit=t_fit, time_sim=min(ts), n_fits=int(kf.n_fits),
                miss_rel_pct=float(100 * np.median(rel[seen])), below_gc_pct=float(100 * (1 - seen.mean())), miss_rel_last_pct=float(100 * np.median(rel[:, -1])),
                miss_abs_pp=float(100 * np.sqrt(np.mean((yp[:, :-1] - yt[:, :-1]) ** 2))),
                Ea_err_kJ=float(np.median(np.abs(Ea_fit - Ea_true))), Ea_err_last_kJ=float(abs(Ea_fit[-1] - Ea_true[-1])))


def power(x, y):
    """Exponent b of y ~ x^b (least squares on logs)."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--runs", type=int, default=15)
    a = ap.parse_args()
    sizes = [1, 2, 4, 8] if a.quick else [1, 2, 3, 4, 6, 8, 12, 16]
    seeds = range(2) if a.quick else range(6)
    rows = []
    import multiprocessing as mp
    with mp.Pool(min(len(list(seeds)), 6)) as pool:                  # one process per seed: the sizes of a seed run in turn
        jobs = [pool.apply_async(one, (n, a.runs, s)) for n in sizes for s in seeds]
        for j in jobs:
            r = j.get()
            rows.append(r)
            print(f"n={r['n']:2d} seed={r['seed']}  sim {1e3 * r['time_sim']:7.1f} ms   fit {r['time_fit']:7.2f} s   "
                  f"miss {r['miss_rel_pct']:5.2f} % (last product {r['miss_rel_last_pct']:5.2f} %)   Ea off {r['Ea_err_kJ']:5.1f} kJ/mol", flush=True)
    med = lambda n, k: float(np.median([r[k] for r in rows if r["n"] == n]))
    table = [dict(n=n, species=n + 3, parameters=2 * n, **{k: med(n, k) for k in
                  ("time_sim", "time_fit", "miss_rel_pct", "below_gc_pct", "miss_rel_last_pct", "miss_abs_pp", "Ea_err_kJ", "Ea_err_last_kJ")})
             for n in sizes]
    ns = np.array(sizes, float)
    big = ns >= 4
    summary = dict(runs=a.runs, seeds=len(list(seeds)), gc_noise=dict(rel=GC_NOISE_REL, abs=GC_NOISE_ABS), table=table,
                   exponent_sim=power(ns[big], [t["time_sim"] for t in table if t["n"] >= 4]),
                   exponent_fit=power(ns[big], [t["time_fit"] for t in table if t["n"] >= 4]), rows=rows)
    os.makedirs(OUT, exist_ok=True)
    name = "scaling_quick.json" if a.quick else "scaling_summary.json"
    json.dump(summary, open(os.path.join(OUT, name), "w"), indent=1)
    print(f"\ntime of the bed model grows like n^{summary['exponent_sim']:.1f}, of a fit like n^{summary['exponent_fit']:.1f} (n >= 4)")
    print(f"{'n':>3} {'sim ms':>8} {'fit s':>8} {'miss %':>8} {'last %':>8} {'Ea kJ':>7}")
    for t in table:
        print(f"{t['n']:3d} {1e3 * t['time_sim']:8.1f} {t['time_fit']:8.2f} {t['miss_rel_pct']:8.2f} {t['miss_rel_last_pct']:8.2f} {t['Ea_err_kJ']:7.1f}")


if __name__ == "__main__":
    main()
