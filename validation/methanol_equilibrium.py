"""
Validation on real data, 2: does knowing the heat of reaction help on a real reactor?

    python validation/fetch_data.py                    # once
    python validation/methanol_equilibrium.py          # about 3 minutes

THE DATA.  Slotboom, Bos, Pieper, Vrieswijk, Likozar, Kersten, Brilman, "Critical assessment of
steady-state kinetic models for the synthesis of methanol over an industrial Cu/ZnO/Al2O3 catalyst",
Chem. Eng. J. 389 (2020) 124181; data: Mendeley Data, doi 10.17632/fxwg9nbz2z.1 (CC BY 4.0).
Of its 234 runs, the 94 done in a plug-flow fixed bed are used: feed of CO2 + H2 (+ N2), 178-260 C,
20-50 bar, with the full outlet composition (CO2, CO, H2, methanol, water, N2).

THE CHEMISTRY, in the twin's letters (A = CO2, B = H2, C = methanol, D = CO, E = water, I = N2):
    A + 3 B <=> C + E     methanol synthesis    gives off heat   (-58.7 kJ/mol)
    A + B   <=> D + E     reverse water-gas shift   takes in heat   (+39.7 kJ/mol)
Both run both ways and both are close to their equilibrium in much of this data, so this is where a
model that knows the heats of reaction should beat one that does not.  The heats and entropies are
the published equilibrium constants of Graaf et al. (Chem. Eng. Sci. 41 (1986) 2883):
    log10 K1 = 3066 / T - 10.592 (bar^-2),   log10 K2 = -2073 / T + 2.029.
Rate laws: the numerators of the Vanden Bussche-Froment rate laws (methanol: P_CO2 P_H2, shift: P_CO2),
each multiplied by its distance from equilibrium; the twin's own site-blocking term may be added by
the fit.  Only the 4 kinetic numbers (and that term) are fitted.

THE TEST.  The same reactions are fitted four times, differing only in what the model is told about
the heats, exactly as in heat_study.py:
    right     the published heats
    neutral   "hardly any heat" (0 kJ/mol; equilibrium constants right at 220 C)
    wrong     the wrong direction (signs swapped; constants right at 220 C)
    one_way   not told that the reactions run both ways
Each is fitted on part of the runs and scored on runs it has not seen: (a) five random halves,
(b) fitted on the runs below 225 C and scored on the hotter ones, where the equilibrium bites.

The operating box of the twin is set to this rig's at the top of this file, before smart/ is
imported.  Nothing in smart/ is changed.
"""
import os
import sys
import csv
import json
import warnings
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import smart.systems as SY

SY.T_REF = 493.15                                              # 220 C
SY.LOW[:] = [1.0, 1.0, 10.0, 0.0, 440.0]
SY.HIGH[:] = [100.0, 50.0, 140.0, 25.0, 540.0]
from smart.systems import ReactionSystem, theta_from, R, T_REF
from smart.kinetics import KineticFit

DATA = os.path.join(HERE, "data", "methanol_slotboom", "Data_Methanol_Kinetics.csv")
OUT = os.path.join(HERE, "results", "methanol_equilibrium")
LN10 = np.log(10.0)
GRAAF = [(-R * LN10 * 3066.0, -R * LN10 * 10.592),            # A + 3 B <=> C + E: dH J/mol, dS J/mol/K
         (R * LN10 * 2073.0, R * LN10 * 2.029)]               # A + B <=> D + E
VARIANTS = ("right", "neutral", "wrong", "one_way")
WORDS = dict(right="told the published heats (methanol -59, shift +40 kJ/mol)", neutral="told 'hardly any heat' (0 kJ/mol)",
             wrong="told the wrong directions (+59 and -40 kJ/mol)", one_way="not told that the reactions run both ways")


def thermo_for(variant):
    out = []
    for dH, dS in GRAAF:
        lnK = -dH / (R * T_REF) + dS / R                       # right at 220 C in every variant that has an equilibrium
        out.append(dict(right=(dH, dS), neutral=(0.0, R * lnK), wrong=(-dH, R * lnK - dH / T_REF), one_way=None)[variant])
    return out


def system(variant, cls=ReactionSystem):
    th = thermo_for(variant)
    rev = [[0, -2, 1, 0, 1, 0], [0, -1, 0, 1, 1, 0]] if th[0] is not None else np.zeros((2, 6))
    return cls(f"methanol_{variant}", species=["A", "B", "C", "D", "E", "I"],
                          #    r1  r2
                          nu=[[-1, -1], [-3, -1], [1, 0], [0, 1], [1, 1], [0, 0]],
                          fwd=[[1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]], rev=rev, thermo=th,
                          theta_true=theta_from([1e-7, 1e-7], [80e3, 100e3]), theta_guess=theta_from([1e-7, 1e-7], [80e3, 100e3]),
                          K_inhib=0.0, dH=[t[0] if t else 0.0 for t in th],
                          prices=dict(v_C=1.0, c_feed=0.0, c_inert=0.0, c_comp=0.0, c_cat=0.0, disposal={}),
                          description="CO2 hydrogenation to methanol with the reverse water-gas shift")


def load(path=DATA):
    if not os.path.exists(path):
        raise SystemExit("The data file is not here. Run:  python validation/fetch_data.py")
    with open(path, encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if r["Reactor"].strip() == "0"]          # the plug-flow runs
    f = lambda k: np.array([float(r[k]) for r in rows])
    W = f("Density") * np.pi * f("d") ** 2 / 4 * f("L") * 1000.0                        # g of catalyst in the bed
    V = f("phiV")
    phys = np.column_stack([f("P"), V * f("CO2_in") / 100, V * f("H2_in") / 100, V * f("N2_in") / 100, f("T") + 273.15, W])
    y = np.column_stack([f("CO2_out"), f("H2_out"), f("MeOH_out"), f("CO_out"), f("H2O_out"), f("N2_out")])
    return phys, y / y.sum(1, keepdims=True)


def fit_and_score(variant, phys, y, tr, te, seed=0):
    S = system(variant)
    kf = KineticFit(S, seed=seed, models=("plain", "inhib", "inhib_T")).fit(phys[tr], y[tr], hours=np.ones(len(tr)))
    out = {}
    for label, ix in (("train", tr), ("test", te)):
        pr = kf.predict_gc(phys[ix])
        err = 100 * (pr - y[ix])                                # mol-%
        out[label] = dict(meoh=float(np.sqrt(np.mean(err[:, 2] ** 2))), co=float(np.sqrt(np.mean(err[:, 3] ** 2))),
                          all=float(np.sqrt(np.mean(err[:, :5] ** 2))),
                          r2_meoh=float(1 - np.sum(err[:, 2] ** 2) / np.sum((100 * y[ix, 2] - np.mean(100 * y[ix, 2])) ** 2)),
                          r2_co=float(1 - np.sum(err[:, 3] ** 2) / np.sum((100 * y[ix, 3] - np.mean(100 * y[ix, 3])) ** 2)))
    out["model"] = kf.model
    out["Ea_kJ"] = [float(v) * R * T_REF / 1000 for v in kf.theta_kin[1::2]]
    out["pred_test"], out["meas_test"] = (100 * kf.predict_gc(phys[te])[:, [2, 3]]).round(3).tolist(), (100 * y[te][:, [2, 3]]).round(3).tolist()
    return out


def how_close(phys, y):
    """How near each run is to the equilibrium of the two reactions (1 = at equilibrium)."""
    P, T = phys[:, 0], phys[:, 4]
    p = y * P[:, None]
    K1 = 10 ** (3066.0 / T - 10.592)
    K2 = 10 ** (-2073.0 / T + 2.029)
    return p[:, 2] * p[:, 4] / (p[:, 0] * p[:, 1] ** 3) / K1, p[:, 3] * p[:, 4] / (p[:, 0] * p[:, 1]) / K2


def main():
    os.makedirs(OUT, exist_ok=True)
    phys, y = load()
    n = len(phys)
    q1, q2 = how_close(phys, y)
    print(f"{n} plug-flow runs, {phys[:, 4].min() - 273.15:.0f}-{phys[:, 4].max() - 273.15:.0f} C, {phys[:, 0].min():.0f}-{phys[:, 0].max():.0f} bar, "
          f"catalyst {phys[:, 5].min():.2f}-{phys[:, 5].max():.2f} g")
    print(f"closeness to equilibrium (1 = there): methanol synthesis median {np.median(q1):.2f} (up to {q1.max():.2f}), "
          f"water-gas shift median {np.median(q2):.2f} (up to {q2.max():.2f})")
    res = {v: dict(random=[], hot=None) for v in VARIANTS}
    for v in VARIANTS:
        for s in range(5):
            idx = np.random.default_rng(100 + s).permutation(n)
            res[v]["random"].append(fit_and_score(v, phys, y, idx[:n // 2], idx[n // 2:], seed=s))
        cold, hot = np.nonzero(phys[:, 4] < 225 + 273.15)[0], np.nonzero(phys[:, 4] >= 225 + 273.15)[0]
        res[v]["hot"] = fit_and_score(v, phys, y, cold, hot)
        res[v]["hot"]["n_train"], res[v]["hot"]["n_test"] = int(len(cold)), int(len(hot))
        rr = res[v]["random"]
        print(f"{v:8s} random halves: unseen runs missed by {np.mean([r['test']['meoh'] for r in rr]):.2f} mol-% methanol, "
              f"{np.mean([r['test']['co'] for r in rr]):.2f} mol-% CO  (R2 {np.mean([r['test']['r2_meoh'] for r in rr]):.2f} / "
              f"{np.mean([r['test']['r2_co'] for r in rr]):.2f});   cold -> hot: {res[v]['hot']['test']['meoh']:.2f} / "
              f"{res[v]['hot']['test']['co']:.2f} mol-%  (R2 {res[v]['hot']['test']['r2_meoh']:.2f} / {res[v]['hot']['test']['r2_co']:.2f})", flush=True)
    summary = dict(n=n, closeness=dict(methanol_median=float(np.median(q1)), shift_median=float(np.median(q2)),
                                       methanol_max=float(q1.max()), shift_max=float(q2.max())), variants={})
    for v in VARIANTS:
        rr, h = res[v]["random"], res[v]["hot"]
        m = lambda key, sub: float(np.mean([r["test"][key] for r in rr])) if sub == "random" else float(h["test"][key])
        summary["variants"][v] = dict(words=WORDS[v],
                                      random=dict(meoh=m("meoh", "random"), co=m("co", "random"), r2_meoh=m("r2_meoh", "random"), r2_co=m("r2_co", "random"),
                                                  train_meoh=float(np.mean([r["train"]["meoh"] for r in rr]))),
                                      hot=dict(meoh=m("meoh", "hot"), co=m("co", "hot"), r2_meoh=m("r2_meoh", "hot"), r2_co=m("r2_co", "hot"),
                                               n_train=h["n_train"], n_test=h["n_test"]),
                                      Ea_kJ=[float(np.mean([r["Ea_kJ"][j] for r in rr])) for j in range(2)],
                                      parity_hot=dict(pred=h["pred_test"], meas=h["meas_test"]))
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    h0 = summary["variants"]["right"]["hot"]
    lines = ["# Real data: methanol synthesis (Slotboom et al., Chem. Eng. J. 2020), 94 plug-flow runs", "",
             f"Typical miss on runs the model has NOT seen, in mol-% of the outlet (methanol / CO). "
             f"Random halves: mean of 5 splits. Cold to hot: fitted on the {h0['n_train']} runs below 225 C, "
             f"scored on the {h0['n_test']} hotter ones.", "",
             "| What the model is told about the heats | random halves: methanol | CO | R2 methanol / CO | cold -> hot: methanol | CO | R2 methanol / CO |",
             "|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        d = summary["variants"][v]
        lines.append(f"| {d['words']} | {d['random']['meoh']:.2f} | {d['random']['co']:.2f} | {d['random']['r2_meoh']:.2f} / {d['random']['r2_co']:.2f} | "
                     f"{d['hot']['meoh']:.2f} | {d['hot']['co']:.2f} | {d['hot']['r2_meoh']:.2f} / {d['hot']['r2_co']:.2f} |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
