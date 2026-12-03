"""
Validation on real data, 4: the advisor replayed on real methanol-synthesis runs.

    python validation/fetch_data.py                 # once
    python validation/methanol_replay.py            # about 10 minutes on 10 cores

THE DATA.  The plug-flow runs of Slotboom et al., Chem. Eng. J. 389 (2020) 124181 (see
methanol_equilibrium.py) done in the first bed (0.81-0.87 g of catalyst): 83 runs, 210-260 C,
20-50 bar, different feed flows and CO2 : H2 : N2 mixes.  The methanol yield (methanol made per CO2
fed, carbon basis) runs from 3 % to 28 %; only 3 of the 83 runs are within 10 % of the best.

THE TEST.  As in ocm_replay.py, but the runs do not lie on a grid: a campaign starts from 5 runs at
low pressure (20-30 bar, where an operator would start and where the yield is below 7 %), then a
method chooses 10 more.  It proposes settings (pressure, flows of CO2, H2 and N2, temperature); the
nearest run that was really measured and not yet used is looked up and its measured outlet handed
back.  Scored by the best methanol yield found, as a share of the best of the 83.

The advisor is given the two reactions of methanol_equilibrium.py with their published heats and
fits the 4 kinetic numbers from the runs of the campaign.  The variant 'no heats' is the same
advisor not told that the reactions run both ways.
"""
import os
import sys
import json
import time
import argparse
import warnings
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import methanol_equilibrium as ME                      # sets the operating box of this rig, then imports smart/
import smart.systems as SY

SY.MAX_STEP[:] = SY.HIGH - SY.LOW                       # the runs are scattered: any measured run may come next
from smart.systems import ReactionSystem, scale
from smart.advisor import SmartAdvisor
from bo.gp import GP
from bo.loop import LogInputs, copula_transform
from bo.acquisition import expected_improvement

OUT = os.path.join(HERE, "results", "methanol_replay")


class Methanol(ReactionSystem):
    """What the advisor maximises here: methanol made per CO2 fed, in %."""

    def profit(self, F, F0, P, W):
        return 100.0 * F[:, self.iC] / F0[:, 0]


def load():
    phys, y = ME.load()
    keep = phys[:, 5] < 1.0                             # the first bed
    phys, y = phys[keep], y[keep]
    yld = 100.0 * y[:, 2] / (y[:, 0] + y[:, 3] + y[:, 2])   # carbon basis: methanol / (CO2 + CO + methanol) at the outlet
    return dict(X=scale(phys[:, :5]), phys=phys, gc=y, y=yld)


def start_runs(g, seed):
    low_p = np.nonzero(g["phys"][:, 0] <= 30.0)[0]
    return [int(i) for i in np.random.default_rng(2000 + seed).choice(low_p, 5, replace=False)]


def left(g, used):
    ok = np.ones(len(g["y"]), bool)
    ok[used] = False
    return np.nonzero(ok)[0]


def run_advisor(g, start, budget, seed, variant="right"):
    S = ME.system(variant, cls=Methanol)
    adv = SmartAdvisor(S, wcat=0.86, seed=seed, remaining=budget - len(start), correction="gp")
    rng = np.random.default_rng(seed)
    used = list(start)
    while len(used) < budget:
        adv.remaining = budget - len(used)
        adv.update(g["X"][used], g["gc"][used], g["y"][used], wcat_rows=g["phys"][used, 5], hours=np.ones(len(used)))
        x, _ = adv.suggest(g["X"][used[-1]], rng)
        cand = left(g, used)
        used.append(int(cand[np.argmin(np.sum((g["X"][cand] - x) ** 2, 1))]))
    return used


def run_gp_ei(g, start, budget, seed):
    used = list(start)
    while len(used) < budget:
        X, y = g["X"][used], g["y"][used]
        gp = LogInputs(GP(seed=seed), (0,), SY.LOW, SY.HIGH).fit(X, copula_transform(y))
        cand = left(g, used)
        mu, sd = gp.predict(g["X"][cand])
        used.append(int(cand[int(np.argmax(expected_improvement(mu, np.maximum(sd, 1e-9), float(np.max(gp.predict(X)[0])))))]))
    return used


def run_random(g, start, budget, seed):
    rng = np.random.default_rng(seed)
    used = list(start)
    while len(used) < budget:
        used.append(int(rng.choice(left(g, used))))
    return used


METHODS = dict(advisor=lambda g, s, b, seed: run_advisor(g, s, b, seed),
               advisor_no_heat=lambda g, s, b, seed: run_advisor(g, s, b, seed, variant="one_way"),
               gp_ei=run_gp_ei, random=run_random)
WORDS = dict(advisor="the advisor (told the published heats)", advisor_no_heat="the advisor, not told the reactions run both ways",
             gp_ei="Bayesian optimisation without chemistry (Gaussian process + EI)", random="random choice")


def job(args):
    seed, method, budget, rep = args
    path = os.path.join(OUT, f"{method}__s{seed}_r{rep}.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    g = load()
    t0 = time.time()
    used = METHODS[method](g, start_runs(g, seed), budget, seed * 100 + rep)
    y = g["y"][used]
    out = dict(seed=seed, rep=rep, method=method, used=[int(u) for u in used], best_so_far=np.maximum.accumulate(y).tolist(),
               pool_best=float(g["y"].max()), seconds=time.time() - t0)
    with open(path, "w") as fh:
        json.dump(out, fh)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget", type=int, default=15)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    g = load()
    jobs = [(s, m, a.budget, rep) for s in range(a.seeds) for m in METHODS for rep in range(20 if m == "random" else 1)]
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(job, jobs, chunksize=1):
            res.append(r)
            if r["method"] != "random":
                print(f"[{time.time() - t0:5.0f} s] {r['method']:16s} start {r['seed']}: best found {r['best_so_far'][-1]:5.1f} of {r['pool_best']:5.1f} %", flush=True)
    rows = {}
    for m in METHODS:
        rs = [r for r in res if r["method"] == m]
        share = 100 * np.array([np.array(r["best_so_far"]) / r["pool_best"] for r in rs])
        need = [next((i + 1 for i, v in enumerate(r["best_so_far"]) if v >= 0.9 * r["pool_best"]), None) for r in rs]
        got = [v for v in need if v is not None]
        rows[m] = dict(words=WORDS[m], campaigns=len(rs), curve=share.mean(0).round(2).tolist(), at10=float(share[:, 9].mean()),
                       at_end=float(share[:, -1].mean()), at_end_sd=float(share[:, -1].std()), reached90=len(got),
                       runs_to_90=(float(np.median(got)) if got else None),
                       found_best=int(sum(abs(r["best_so_far"][-1] - r["pool_best"]) < 1e-9 for r in rs)))
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(dict(pool=int(len(g["y"])), pool_best=float(g["y"].max()), seeds=a.seeds, budget=a.budget, methods=rows), fh, indent=1)
    lines = ["# Replay on real data: methanol synthesis (Slotboom et al., Chem. Eng. J. 2020)", "",
             f"{a.seeds} starting sets of 5 low-pressure runs, {a.budget} runs per campaign, out of {len(g['y'])} measured runs. "
             f"Score: best methanol yield found, as % of the best of the {len(g['y'])} ({g['y'].max():.1f} %).", "",
             "| Method | campaigns | after 10 runs | after 15 runs | reached 90 % of the best | found the very best |", "|---|---|---|---|---|---|"]
    for m, r in rows.items():
        lines.append(f"| {r['words']} | {r['campaigns']} | {r['at10']:.1f} % | {r['at_end']:.1f} +- {r['at_end_sd']:.1f} % | "
                     f"{r['reached90']} of {r['campaigns']}"
                     + (f" (median at run {r['runs_to_90']:.0f})" if r["runs_to_90"] else "") + f" | {r['found_best']} |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
