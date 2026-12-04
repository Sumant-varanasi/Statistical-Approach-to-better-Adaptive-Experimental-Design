"""
Validation on real data, 1: would the advisor have found a real reactor's best conditions sooner?

    python validation/fetch_data.py                 # once: downloads the public data files
    python validation/ocm_replay.py --fit           # how well the physics fits one catalyst (1 min)
    python validation/ocm_replay.py                 # the replay: 10 catalysts x 3 starts (about 30 min on 12 cores)

THE DATA.  Nguyen, Nishimura, Takahashi, Taniike et al., "High-Throughput Experimentation and
Catalyst Informatics for Oxidative Coupling of Methane", ACS Catal. 2020, 10, 921-932.  59 catalysts,
each measured at the same 216 conditions in a parallel fixed-bed rig at 1 bar:
    6 temperatures (700-900 C) x 3 total flows (10/15/20 mL/min) x 4 CH4/O2 ratios (2-6) x 3 argon
    dilutions (15/40/70 %),  with the yields of C2H6, C2H4, CO and CO2.
These are exactly the advisor's knobs (temperature, flow of A = methane, flow of B = oxygen, inert
flow).  The file is free to download but may not be redistributed, so it is NOT in this repository.

THE TEST.  For one catalyst the 216 conditions are a table of answers.  A campaign is replayed on it:
5 first runs an operator might do, then 15 runs chosen by a method.  The method proposes settings, the
nearest condition that was really measured and not yet used is looked up, and its measured result is
handed back.  Every method obeys the same rule of the rig: the furnace moves at most one temperature
level per run.  Scored by the best C2 yield found, as a share of the best of the 216.

THE ADVISOR'S MODEL of this chemistry (written down before looking at any fit; A = CH4, B = O2,
C = C2 (ethane + ethylene), D = CO, E = CO2, I = Ar; water is not tracked, as on a dry GC):
    2 A + 0.875 B -> C        coupling                rate k1 P_A P_B^0.5
    A + 1.5 B     -> D        methane burnt to CO     rate k2 P_A P_B
    C + 2.125 B   -> 2 D      C2 burnt to CO          rate k3 P_C P_B^0.5
    D + 0.5 B     -> E        CO burnt to CO2         rate k4 P_D P_B^0.5
(0.875 and 2.125 because the C2 made is about three quarters ethylene.)  Oxygen at the outlet was not
measured; it is worked out from the products with the same numbers.  Eight kinetic parameters are
fitted from the runs of the campaign, nothing else is told to the advisor.

The operating box of the twin (pressure, flows, 177-577 C) is set to this rig's (1 bar, 700-900 C)
at the top of this file, before the advisor is imported.  Nothing in smart/ is changed.
"""
import os
import sys
import csv
import json
import time
import argparse
import warnings
import collections
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import smart.systems as SY

# ---- the operating box of this rig (must be set before smart.advisor is imported)
SY.T_REF = 1073.15                                             # 800 C: the reference temperature of the rate constants
SY.LOW[:] = [1.0, 1.5, 0.3, 1.0, 950.0]                        # P bar, CH4, O2, Ar in mL/min, T in K
SY.HIGH[:] = [100.0, 15.0, 6.0, 14.5, 1200.0]
SY.MAX_STEP[:] = [10.0, 13.5, 5.7, 13.5, 50.0]                 # flows free, temperature one grid level
SY.MIN_TOTAL_FLOW = 9.0
from smart.systems import ReactionSystem, theta_from, scale, physical
from smart.kinetics import KineticFit
from smart.advisor import SmartAdvisor, profit_from_gc
from bo.gp import GP
from bo.loop import LogInputs, copula_transform
from bo.acquisition import expected_improvement

DATA = os.path.join(HERE, "data", "ocm_nguyen", "ocm_hte.csv")
OUT = os.path.join(HERE, "results", "ocm_replay")
T_LEVELS = [700.0, 750.0, 775.0, 800.0, 850.0, 900.0]
O2_C2, O2_CO, O2_CO2 = 0.875, 1.5, 2.0                         # O2 used per C2, CO and CO2 made


class OCM(ReactionSystem):
    """The four-reaction scheme of the docstring.  The 'profit' the advisor maximises is the C2 yield
    in % of the methane fed (carbon basis), the number the data set itself reports."""

    def profit(self, F, F0, P, W):
        return 100.0 * 2.0 * F[:, self.iC] / F0[:, 0]


def ocm_system():
    return OCM("ocm", species=["A", "B", "C", "D", "E", "I"],
               #    r1      r2    r3      r4
               nu=[[-2.0, -1.0, 0.0, 0.0],                      # A  CH4
                   [-O2_C2, -O2_CO, -(2 * O2_CO - O2_C2), -(O2_CO2 - O2_CO)],   # B  O2
                   [1.0, 0.0, -1.0, 0.0],                       # C  C2
                   [0.0, 1.0, 2.0, -1.0],                       # D  CO
                   [0.0, 0.0, 0.0, 1.0],                        # E  CO2
                   [0.0, 0.0, 0.0, 0.0]],                       # I  Ar
               fwd=[[1, 0.5, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [0, 0.5, 1, 0, 0, 0], [0, 0.5, 0, 1, 0, 0]],
               rev=np.zeros((4, 6)), thermo=[None] * 4,
               theta_true=theta_from([1e-5] * 4, [150e3, 150e3, 150e3, 100e3]),
               theta_guess=theta_from([1e-5] * 4, [150e3, 150e3, 150e3, 100e3]),
               K_inhib=0.0, dH=[0.0] * 4, prices=dict(v_C=1.0, c_feed=0.0, c_inert=0.0, c_comp=0.0, c_cat=0.0, disposal={}),
               description="oxidative coupling of methane, four global reactions")


def load(path=DATA):
    """{catalyst: dict(X scaled (n, 5), phys (n, 6), gc (n, 6), y = C2 yield %, lev (n, 4) grid levels)}"""
    if not os.path.exists(path):
        raise SystemExit("The data file is not here. Run:  python validation/fetch_data.py")
    by = collections.defaultdict(list)
    with open(path, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            by[r["Name"].strip()].append(r)
    out = {}
    for name, rows in by.items():
        if len(rows) != 216 or name == "Blank":
            continue
        f = lambda k: np.array([float(r[k]) for r in rows])
        A0, B0, I0, T = f("CH4_flow"), f("O2_flow"), f("Ar_flow"), f("Temp")
        c2, co, co2 = f("C2y") / 100 * A0 / 2, f("COy") / 100 * A0, f("CO2y") / 100 * A0
        a = np.maximum(A0 - 2 * c2 - co - co2, 1e-3 * A0)
        b = np.maximum(B0 - O2_C2 * c2 - O2_CO * co - O2_CO2 * co2, 1e-3 * B0)
        n = np.column_stack([a, b, c2, co, co2, I0])
        phys5 = np.column_stack([np.ones(len(T)), A0, B0, I0, T + 273.15])
        lev = np.column_stack([[T_LEVELS.index(t) for t in T], f("Total_flow"), f("CH4/O2"),
                               np.round(I0 / f("Total_flow"), 2)])
        out[name] = dict(X=scale(phys5), phys=np.column_stack([phys5, np.ones(len(T))]), gc=n / n.sum(1, keepdims=True),
                         y=f("C2y"), lev=lev, yields=np.column_stack([f("C2y"), f("COy"), f("CO2y")]))
    return out


def model_yields(S, phys, F, F0):
    """C2, CO and CO2 yields (% of the methane fed, carbon basis) of simulated outlet flows."""
    return np.column_stack([200 * F[:, 2], 100 * F[:, 3], 100 * F[:, 4]]) / F0[:, [0]]


def r2(meas, pred):
    return float(1 - np.sum((meas - pred) ** 2) / np.sum((meas - np.mean(meas)) ** 2))


def fit_quality(g, seed=0, points=False, halves_only=False):
    """Fit the four-reaction scheme to half of a catalyst's 216 runs and predict the other half.
    points=True: the measured and predicted yields (C2, CO, CO2) of the tested runs are kept as well.
    halves_only=True: only the fit on one half tested on the other (half the time)."""
    S = ocm_system()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(216)
    tr, te = idx[:108], idx[108:]
    out = {}
    for label, fit_on, test_on in (("all 216 runs fitted", idx, idx), ("fitted on 108, tested on the other 108", tr, te))[int(halves_only):]:
        kf = KineticFit(S, seed=seed).fit(g["phys"][fit_on], g["gc"][fit_on], hours=np.ones(len(fit_on)))
        F, F0 = kf.simulate(g["phys"][test_on], kf.theta[None])
        pr = model_yields(S, g["phys"][test_on], F, F0)
        me = g["yields"][test_on]
        out[label] = dict(model=kf.model, r2_C2=r2(me[:, 0], pr[:, 0]), r2_CO=r2(me[:, 1], pr[:, 1]), r2_CO2=r2(me[:, 2], pr[:, 2]),
                          rmse_C2=float(np.sqrt(np.mean((me[:, 0] - pr[:, 0]) ** 2))),
                          best_measured=float(me[:, 0].max()), model_at_best=float(pr[int(np.argmax(me[:, 0])), 0]),
                          Ea_kJ=[round(float(v) * 8.314462618 * SY.T_REF / 1000, 0) for v in kf.theta_kin[1::2]])
        if points:
            out[label].update(measured=me, predicted=pr, T_C=g["phys"][test_on][:, 4] - 273.15)
    return out


# =================================================================================== the replay
def start_runs(g, seed):
    """Five first runs: a mild base condition (700-775 C) and one change of each knob from it."""
    rng = np.random.default_rng(1000 + seed)
    lev = g["lev"]
    flows, ratios, ars = sorted(set(lev[:, 1])), sorted(set(lev[:, 2])), sorted(set(lev[:, 3]))
    base = [int(rng.integers(0, 3)), flows[int(rng.integers(3))], ratios[int(rng.integers(4))], ars[int(rng.integers(3))]]

    def nxt(levels, v, prefer_up):
        i = levels.index(v)
        j = i + 1 if (prefer_up and i + 1 < len(levels)) or i == 0 else i - 1
        return levels[j]

    pts = [list(base) for _ in range(5)]
    pts[1][0] = base[0] + 1                                   # hotter
    pts[2][2] = nxt(ratios, base[2], False)                   # more oxygen (a lower CH4/O2)
    pts[3][3] = nxt(ars, base[3], True)                       # more dilution
    pts[4][1] = nxt(flows, base[1], True)                     # more flow
    return [int(np.nonzero(np.all(np.isclose(lev, p), 1))[0][0]) for p in pts]


def allowed(g, used):
    """Conditions not used yet whose temperature is at most one grid level from the last run's."""
    lev = g["lev"]
    ok = np.abs(lev[:, 0] - lev[used[-1], 0]) <= 1
    ok[used] = False
    return np.nonzero(ok)[0]


def what_it_knows(adv, g, used):
    """How good the advisor's model is right now, on the conditions it has NOT been given: the typical miss
    of its predicted C2 yield (points) over all of them, and the activation energies it currently holds."""
    rest = np.setdiff1d(np.arange(len(g["y"])), used)
    mu = adv.predict(g["X"][rest])[0]
    err = mu - g["y"][rest]
    return dict(rmse_unseen=float(np.sqrt(np.mean(err ** 2))), r2_unseen=float(1 - np.sum(err ** 2) / np.sum((g["y"][rest] - g["y"][rest].mean()) ** 2)),
                Ea_kJ=[float(v) * 8.314462618 * SY.T_REF / 1000 for v in adv.kin.theta_kin[1::2]],
                best_guess=int(np.argmax(adv.predict(g["X"])[0])))


def run_advisor(g, start, budget, seed, correction="gp", residual_gp=True, frozen=False, log=None, on_step=None):
    """One replayed campaign of the advisor.  After every run the measured result of the condition it was given is
    added to its log and the whole model is fitted again (SmartAdvisor.update) before the next advice.
    frozen=True: the same advisor with that feedback switched off after the first runs: it keeps advising from
    what the first runs taught it and never sees another result.
    log: a list that receives, per step, what the advisor predicted for the run it was about to be given, what
    was measured, and how good its model was on everything it had not seen (what_it_knows).
    on_step(step dict, advisor): called after every step (the demo prints from it)."""
    S = ocm_system()
    adv = SmartAdvisor(S, wcat=1.0, seed=seed, fixed={0: 0.0}, remaining=budget - len(start), correction=correction,
                       residual_gp=residual_gp)
    rng = np.random.default_rng(seed)
    used = list(start)
    while len(used) < budget:
        adv.remaining = budget - len(used)
        if not (frozen and adv.n):                             # the feedback: every result so far goes back into the model
            adv.update(g["X"][used], g["gc"][used], g["y"][used], hours=np.ones(len(used)))
        x, info = adv.suggest(g["X"][used[-1]], rng)
        cand = allowed(g, used)
        j = int(cand[np.argmin(np.sum((g["X"][cand] - x) ** 2, 1))])
        if log is not None or on_step is not None:
            mu, sd = adv.predict(g["X"][[j]])
            step = dict(run=len(used) + 1, condition=j, predicted=float(mu[0]), predicted_sd=float(sd[0]), measured=float(g["y"][j]),
                        **what_it_knows(adv, g, used))
            if log is not None:
                log.append(step)
            if on_step is not None:
                on_step(step, adv)
        used.append(j)
    return used


RULES = dict(conversion=[("T", +1), ("ratio", -1), ("flow", -1)],                 # hotter; more oxygen; longer contact
             selectivity=[("ratio", +1), ("Ar", +1), ("flow", +1), ("T", -1)],      # less oxygen; dilute; shorter contact; cooler
             fine=[("T", +1), ("ratio", -1), ("Ar", +1)])
RULE_WORDS = {("T", 1): "hotter", ("T", -1): "cooler", ("ratio", -1): "more oxygen", ("ratio", 1): "less oxygen", ("flow", -1): "less flow",
              ("flow", 1): "more flow", ("Ar", 1): "more argon"}
X_LOW, S_LOW = 0.20, 0.50


def run_rules(g, start, budget, seed, on_step=None):
    """A scripted rules-of-thumb routine for this chemistry (a fixed script, not a person), built like the project's
    rules-of-thumb policy (smart.advisor.ChemistPolicy): read the methane conversion and the C2 selectivity of the
    best run so far off the GC and apply the textbook rule for oxidative coupling,
        conversion poor (< 20 %):    hotter; then more oxygen (a lower CH4/O2); then less flow (longer contact)
        selectivity poor (< 50 %):   less oxygen; then more argon; then more flow; then cooler
        both fine:                   hotter; then more oxygen; then more argon
    one grid level at a time.  Momentum: a change that gave a new best is repeated; otherwise back to the best run
    and the next rule.  A condition is never repeated, the furnace moves one level per run, and when no rule gives
    a new condition a random allowed one is taken.  The rules were written by us for this chemistry, knowing that
    dilution and the oxygen ratio matter here: a generous version of the heuristic."""
    lev, yl = g["lev"], g["yields"]
    levels = [sorted(set(lev[:, k])) for k in range(4)]
    col = dict(T=0, flow=1, ratio=2, Ar=3)
    conv, sel = yl.sum(1) / 100.0, yl[:, 0] / np.maximum(yl.sum(1), 1e-9)
    rng = np.random.default_rng(seed)
    used, last, best_seen, k = list(start), None, -1, 0

    def move(i_from, mv):
        c = col[mv[0]]
        j = levels[c].index(lev[i_from, c]) + mv[1]
        if not 0 <= j < len(levels[c]):
            return None
        p = lev[i_from].copy()
        p[c] = levels[c][j]
        hit = np.nonzero(np.all(np.isclose(lev, p), 1))[0]
        return int(hit[0]) if len(hit) else None

    while len(used) < budget:
        ib = used[int(np.argmax(g["y"][used]))]
        cand, pick, why = set(allowed(g, used).tolist()), None, ""
        if ib == used[-1] and last is not None and move(used[-1], last) in cand:       # the last change worked: again
            pick, why = move(used[-1], last), f"that worked, so {RULE_WORDS[last]} again"
        if pick is None:
            if ib != best_seen:
                best_seen, k = ib, 0
            state = "conversion" if conv[ib] < X_LOW else "selectivity" if sel[ib] < S_LOW else "fine"
            for _ in range(len(RULES[state])):
                mv = RULES[state][k % len(RULES[state])]
                k += 1
                if move(ib, mv) in cand:
                    pick, last = move(ib, mv), mv
                    why = ({"conversion": "conversion is poor", "selectivity": "selectivity is poor", "fine": "both are fine"}[state]
                           + f" at the best run, so {RULE_WORDS[mv]}")
                    break
        if pick is None:
            pick, last, why = int(rng.choice(sorted(cand))), None, "every rule has been tried from the best run: try something"
        if on_step is not None:
            on_step(dict(run=len(used) + 1, condition=pick, measured=float(g["y"][pick]), why=why), None)
        used.append(pick)
    return used


def run_gp_ei(g, start, budget, seed):
    """Bayesian optimisation without any chemistry: a Gaussian process on the yield + Expected Improvement."""
    used = list(start)
    while len(used) < budget:
        X, y = g["X"][used], g["y"][used]
        gp = LogInputs(GP(seed=seed), (0,), SY.LOW, SY.HIGH).fit(X, copula_transform(y))
        cand = allowed(g, used)
        mu, sd = gp.predict(g["X"][cand])
        ei = expected_improvement(mu, np.maximum(sd, 1e-9), float(np.max(gp.predict(X)[0])))
        used.append(int(cand[int(np.argmax(ei))]))
    return used


def run_random(g, start, budget, seed):
    rng = np.random.default_rng(seed)
    used = list(start)
    while len(used) < budget:
        used.append(int(rng.choice(allowed(g, used))))
    return used


def run_ofat(g, start, budget, seed):
    """One factor at a time, the classical lab routine: from the best run so far change one knob by one
    level, taking the knobs in turn; keep a change that helps."""
    lev, y = g["lev"], g["y"]
    levels = [sorted(set(lev[:, k])) for k in range(4)]
    rng = np.random.default_rng(seed)
    used, knob = list(start), 0
    while len(used) < budget:
        best = used[int(np.argmax(y[used]))]
        cand, pick = set(allowed(g, used).tolist()), None
        for turn in range(4):
            k = (knob + turn) % 4
            i = levels[k].index(lev[best, k])
            for j in (i + 1, i - 1):
                if 0 <= j < len(levels[k]):
                    p = lev[best].copy()
                    p[k] = levels[k][j]
                    hit = np.nonzero(np.all(np.isclose(lev, p), 1))[0]
                    if len(hit) and int(hit[0]) in cand:
                        pick = int(hit[0])
                        break
            if pick is not None:
                knob = (k + 1) % 4
                break
        used.append(pick if pick is not None else int(rng.choice(sorted(cand))))
    return used


METHODS = dict(advisor=lambda g, s, b, seed: run_advisor(g, s, b, seed),
               advisor_v6=lambda g, s, b, seed: run_advisor(g, s, b, seed, correction="committee"),
               advisor_v7=lambda g, s, b, seed: run_advisor(g, s, b, seed, correction="hybrid"),
               physics_only=lambda g, s, b, seed: run_advisor(g, s, b, seed, residual_gp=False),
               advisor_frozen=lambda g, s, b, seed: run_advisor(g, s, b, seed, frozen=True),
               advisor_log=None,                         # the v5 advisor again, with what it knows written down after every run
               rules=run_rules, gp_ei=run_gp_ei, ofat=run_ofat, random=run_random)
WORDS = dict(advisor="the advisor (physics + Gaussian-process correction, v5)", advisor_v6="the advisor, v6 committee",
             advisor_v7="the advisor, v7 committee (network taken as given)",
             physics_only="the physics model alone (no correction)",
             advisor_frozen="the advisor with the feedback switched off after the 5 first runs",
             advisor_log="the advisor (v5), with its learning written down",
             rules="rules of thumb for this chemistry (a fixed script)",
             gp_ei="Bayesian optimisation without chemistry (Gaussian process + EI)",
             ofat="one factor at a time (the classical lab routine)", random="random choice")


def job(args):
    name, seed, method, budget, rep = args
    path = os.path.join(OUT, f"{method}__{name.replace('/', '_')}__s{seed}_r{rep}.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    g = load()[name]
    t0 = time.time()
    steps = [] if method == "advisor_log" else None
    used = (run_advisor(g, start_runs(g, seed), budget, seed * 100 + rep, log=steps) if method == "advisor_log"
            else METHODS[method](g, start_runs(g, seed), budget, seed * 100 + rep))
    y = g["y"][used]
    out = dict(catalyst=name, seed=seed, rep=rep, method=method, used=[int(u) for u in used], y=y.tolist(),
               best_so_far=np.maximum.accumulate(y).tolist(), grid_best=float(g["y"].max()), seconds=time.time() - t0)
    if steps is not None:
        out["steps"] = steps
    with open(path, "w") as fh:
        json.dump(out, fh)
    return out


def summarise(res, budget):
    rows = {}
    for m in METHODS:
        rs = [r for r in res if r["method"] == m]
        if not rs:
            continue
        share = np.array([np.array(r["best_so_far"]) / r["grid_best"] for r in rs]) * 100
        reach = [next((i + 1 for i, v in enumerate(r["best_so_far"]) if v >= 0.95 * r["grid_best"]), None) for r in rs]
        got = [v for v in reach if v is not None]
        rows[m] = dict(words=WORDS[m], campaigns=len(rs), at10=float(share[:, 9].mean()), at15=float(share[:, 14].mean()),
                       at_end=float(share[:, -1].mean()), at_end_sd=float(share[:, -1].std()),
                       reached95=int(len(got)), reached95_pct=float(100 * len(got) / len(rs)),
                       runs_to_95=(float(np.mean(got)) if got else None),
                       found_best=int(sum(abs(r["best_so_far"][-1] - r["grid_best"]) < 1e-9 for r in rs)),
                       curve=share.mean(0).round(2).tolist())
        if m == "advisor_log":                             # what the advisor knew before each chosen run, averaged
            st = [r["steps"] for r in rs if r.get("steps")]
            rows[m]["learning"] = dict(
                run=[s["run"] for s in st[0]],
                rmse_unseen=np.mean([[s["rmse_unseen"] for s in c] for c in st], 0).round(3).tolist(),
                r2_unseen=np.mean([[s["r2_unseen"] for s in c] for c in st], 0).round(3).tolist(),
                miss_next=np.mean([[abs(s["predicted"] - s["measured"]) for s in c] for c in st], 0).round(3).tolist())
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true", help="only the fit quality of the physics on one catalyst")
    ap.add_argument("--catalysts", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--methods", default="advisor,physics_only,gp_ei,ofat,random")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    data = load()
    names = sorted(data, key=lambda k: -data[k]["y"].max())[:a.catalysts]
    if a.fit:
        q = {n: fit_quality(data[n]) for n in names[:3]}
        with open(os.path.join(OUT, "fit_quality.json"), "w") as fh:
            json.dump(q, fh, indent=1)
        for n, v in q.items():
            for label, d in v.items():
                print(f"{n:22s} {label:40s} R2: C2 {d['r2_C2']:.2f}  CO {d['r2_CO']:.2f}  CO2 {d['r2_CO2']:.2f}   "
                      f"C2 yield miss {d['rmse_C2']:.1f} points   kinetic model '{d['model']}'  Ea {d['Ea_kJ']}")
        return
    methods = [m for m in a.methods.split(",") if m in METHODS]
    jobs = [(n, s, m, a.budget, rep) for n in names for s in range(a.seeds) for m in methods
            for rep in range(10 if m == "random" else 1)]
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = []
        for k, r in enumerate(ex.map(job, jobs, chunksize=1)):
            res.append(r)
            if r["method"] != "random":
                print(f"[{time.time() - t0:5.0f} s] {r['method']:13s} {r['catalyst']:20s} start {r['seed']}: best found "
                      f"{r['best_so_far'][-1]:5.2f} of {r['grid_best']:5.2f} %", flush=True)
    rows = summarise(res, a.budget)
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(dict(catalysts=names, seeds=a.seeds, budget=a.budget, methods=rows), fh, indent=1)
    lines = ["# Replay on real data: oxidative coupling of methane (Nguyen et al., ACS Catal. 2020)", "",
             f"{len(names)} catalysts x {a.seeds} starting points, {a.budget} runs per campaign (5 first runs + {a.budget - 5} chosen), "
             f"out of 216 measured conditions per catalyst. Score: best C2 yield found, as % of the best of the 216.", "",
             "| Method | campaigns | after 10 runs | after 15 runs | after 20 runs | reached 95 % of the best | runs needed for that | found the very best |",
             "|---|---|---|---|---|---|---|---|"]
    for m, r in rows.items():
        lines.append(f"| {r['words']} | {r['campaigns']} | {r['at10']:.1f} % | {r['at15']:.1f} % | {r['at_end']:.1f} +- {r['at_end_sd']:.1f} % | "
                     f"{r['reached95']} of {r['campaigns']} ({r['reached95_pct']:.0f} %) | "
                     f"{'-' if r['runs_to_95'] is None else format(r['runs_to_95'], '.1f')} | {r['found_best']} |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
