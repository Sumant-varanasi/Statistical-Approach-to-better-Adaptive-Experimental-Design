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


def what_it_knows(adv, g, used):
    """The typical miss of the advisor's predicted methanol yield (points) on the runs it has not been given."""
    rest = np.setdiff1d(np.arange(len(g["y"])), used)
    err = adv.predict(g["X"][rest])[0] - g["y"][rest]
    return dict(rmse_unseen=float(np.sqrt(np.mean(err ** 2))),
                r2_unseen=float(1 - np.sum(err ** 2) / np.sum((g["y"][rest] - g["y"][rest].mean()) ** 2)))


def run_advisor(g, start, budget, seed, variant="right", frozen=False, log=None):
    """As ocm_replay.run_advisor: after every run its measured outlet goes back into the model, which is fitted
    again before the next advice.  frozen=True switches that feedback off after the first runs."""
    S = ME.system(variant, cls=Methanol)
    adv = SmartAdvisor(S, wcat=0.86, seed=seed, remaining=budget - len(start), correction="gp")
    rng = np.random.default_rng(seed)
    used = list(start)
    while len(used) < budget:
        adv.remaining = budget - len(used)
        if not (frozen and adv.n):
            adv.update(g["X"][used], g["gc"][used], g["y"][used], wcat_rows=g["phys"][used, 5], hours=np.ones(len(used)))
        x, _ = adv.suggest(g["X"][used[-1]], rng)
        cand = left(g, used)
        j = int(cand[np.argmin(np.sum((g["X"][cand] - x) ** 2, 1))])
        if log is not None:
            mu, sd = adv.predict(g["X"][[j]])
            log.append(dict(run=len(used) + 1, condition=j, predicted=float(mu[0]), predicted_sd=float(sd[0]), measured=float(g["y"][j]),
                            **what_it_knows(adv, g, used)))
        used.append(j)
    return used


RULES = dict(conversion=["P+", "T+", "flow-"], selectivity=["T-", "P+", "flow-"], fine=["P+", "flow-", "T-"])
X_LOW, S_LOW = 0.15, 0.50


def run_rules(g, start, budget, seed):
    """A scripted rules-of-thumb routine for this chemistry (a fixed script, not a person): read the CO2 conversion and
    the share of it that became methanol (the rest is CO) at the best run so far, and apply the textbook rule,
        conversion poor (< 15 %):    more pressure; then hotter; then less flow
        selectivity poor (< 50 %):   cooler; then more pressure; then less flow (the yield per pass rises with contact time)
        both fine:                   more pressure; then less flow; then cooler
    Momentum: a change that gave a new best is repeated; otherwise back to the best run and the next rule.  The
    runs are scattered, so a rule takes the unused run that changes its knob the wanted way and is otherwise most
    like the run it starts from; when no rule leads to a new run, a random one.  Written by us knowing that
    pressure favours methanol: a generous version of the heuristic."""
    ph, y6 = g["phys"], g["gc"]
    conv = (y6[:, 2] + y6[:, 3]) / (y6[:, 0] + y6[:, 2] + y6[:, 3])
    sel = y6[:, 2] / np.maximum(y6[:, 2] + y6[:, 3], 1e-12)
    rng = np.random.default_rng(seed)
    used, last, best_seen, k = list(start), None, -1, 0

    def target(i_from, mv):
        """Among the runs not used yet, the one that changes the rule's knob the wanted way (pressure by 5 bar or more,
        temperature by 5 C or more, total flow by 15 % or more) and is otherwise most like the run it starts from:
        what a person looking down the table for 'the same, at more pressure' would pick."""
        cand = left(g, used)
        P, T, F = ph[cand, 0], ph[cand, 4], ph[cand, 1:4].sum(1)
        P0, T0, F0 = ph[i_from, 0], ph[i_from, 4], ph[i_from, 1:4].sum()
        ok = {"P+": P >= P0 + 5, "T+": T >= T0 + 5, "T-": T <= T0 - 5, "flow+": F >= 1.15 * F0, "flow-": F <= F0 / 1.15}[mv]
        if not ok.any():
            return None
        other = dict(P=[1, 2, 3, 4], T=[0, 1, 2, 3], f=[0, 4])[mv[0]]            # the knobs the rule does not touch
        z = g["X"][cand] - g["X"][i_from]
        feed = ph[cand, 1:4] / ph[cand, 1:4].sum(1, keepdims=True) - ph[i_from, 1:4] / ph[i_from, 1:4].sum()
        d = np.sum(z[:, other] ** 2, 1) + (np.sum(feed ** 2, 1) if mv[0] == "f" else 0.0)
        step = {"P": np.abs(P - P0) / 100.0, "T": np.abs(T - T0) / 100.0, "f": np.abs(np.log(F / F0))}[mv[0]]
        score = np.where(ok, d + 0.05 * step, np.inf)                              # most alike first, then the smaller step
        return int(cand[int(np.argmin(score))])

    while len(used) < budget:
        ib = used[int(np.argmax(g["y"][used]))]
        pick = None
        if ib == used[-1] and last is not None:
            pick = target(used[-1], last)
        if pick is None:
            if ib != best_seen:
                best_seen, k = ib, 0
            state = "conversion" if conv[ib] < X_LOW else "selectivity" if sel[ib] < S_LOW else "fine"
            for _ in range(len(RULES[state])):
                mv = RULES[state][k % len(RULES[state])]
                k += 1
                pick = target(ib, mv)
                if pick is not None:
                    last = mv
                    break
        if pick is None:
            pick, last = int(rng.choice(left(g, used))), None
        used.append(pick)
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
               advisor_frozen=lambda g, s, b, seed: run_advisor(g, s, b, seed, frozen=True),
               advisor_log=None,                         # the advisor again, with what it knows written down after every run
               rules=run_rules, gp_ei=run_gp_ei, random=run_random)
WORDS = dict(advisor="the advisor (told the published heats)", advisor_no_heat="the advisor, not told the reactions run both ways",
             advisor_frozen="the advisor with the feedback switched off after the 5 first runs",
             advisor_log="the advisor, with its learning written down", rules="rules of thumb for this chemistry (a fixed script)",
             gp_ei="Bayesian optimisation without chemistry (Gaussian process + EI)", random="random choice")


def job(args):
    seed, method, budget, rep = args
    path = os.path.join(OUT, f"{method}__s{seed}_r{rep}.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    g = load()
    t0 = time.time()
    steps = [] if method == "advisor_log" else None
    used = (run_advisor(g, start_runs(g, seed), budget, seed * 100 + rep, log=steps) if method == "advisor_log"
            else METHODS[method](g, start_runs(g, seed), budget, seed * 100 + rep))
    y = g["y"][used]
    out = dict(seed=seed, rep=rep, method=method, used=[int(u) for u in used], best_so_far=np.maximum.accumulate(y).tolist(),
               pool_best=float(g["y"].max()), seconds=time.time() - t0)
    if steps is not None:
        out["steps"] = steps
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
        if m == "advisor_log":
            st = [r["steps"] for r in rs if r.get("steps")]
            rows[m]["learning"] = dict(
                run=[s["run"] for s in st[0]],
                rmse_unseen=np.mean([[s["rmse_unseen"] for s in c] for c in st], 0).round(3).tolist(),
                r2_unseen=np.mean([[s["r2_unseen"] for s in c] for c in st], 0).round(3).tolist(),
                miss_next=np.mean([[abs(s["predicted"] - s["measured"]) for s in c] for c in st], 0).round(3).tolist())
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
