"""
Validation on real data, 3: does the twin's ageing law describe a real catalyst?

    python validation/fetch_data.py            # once
    python validation/ageing_kaps.py           # a few seconds

THE DATA.  Kaps, Kortuz, Stefanova Wolff, Seidel-Morgenstern, "Methanol synthesis in a Berty reactor"
(time-resolved kinetic experiments), Edmond repository of the Max Planck Society, doi 10.17617/3.ANXNFF
(CC BY 4.0).  Its table DataInfo.csv gives, for three charges of a commercial CuO/ZnO/Al2O3 catalyst,
the activity (1 = fresh) measured again and again at one reference condition while the charge was in
use: 43 points over 162 days for charge 6, 15 over 119 days for charge 5, 4 for charge 12.

THE QUESTION.  Until December 2026 the twin took the activity to fall by a constant share per day,
    exponential     a = exp(-d t)                       the twin's first law
A copper catalyst that sinters loses activity fast at first and then ever more slowly, which the
textbook describes with a higher order of decay, da/dt = -d a^n:
    second order    a = 1 / (1 + d t)
    order n         a = (1 + (n - 1) d t)^(-1 / (n - 1))    (n fitted; n = 1 is the exponential)
The first check showed the exponential failing, so the twin now has the last law as well
(smart/kinetics.py: ln_activity, model classes 'decay_n' and 'plain_decay_n'), and chooses between
the two by how much better the curve fits.  The laws below ARE the twin's own function.

Each law is fitted to each charge and asked the practical question the Catalyst health card answers:
from the first 30 days only, when will the activity reach 30 % of fresh?  The same is done with one
point every 5 days only (7 points), which is what check runs every 5 runs would give an operator,
and the twin's rule for choosing between the laws (BIC) is applied to both.
"""
import os
import sys
import csv
import json
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from smart.kinetics import ln_activity, MIN_TIMES_FOR_ORDER      # the twin's own ageing law and its rule for fitting the order

DATA = os.path.join(HERE, "data", "methanol_kaps", "DataInfo.csv")
OUT = os.path.join(HERE, "results", "ageing_kaps")

LAWS = dict(
    exponential=(lambda t, p: np.exp(ln_activity(p[0], 0.0, t)), [0.02], "the twin's first law: the same share lost every day"),
    second_order=(lambda t, p: np.exp(ln_activity(p[0], 1.0, t)), [0.02], "second order: fast at first, then slower"),
    order_n=(lambda t, p: np.exp(ln_activity(p[0], p[1] - 1.0, t)), [0.05, 3.0], "the twin's law now: the order of the ageing fitted"),
)


def load(path=DATA):
    if not os.path.exists(path):
        raise SystemExit("The data file is not here. Run:  python validation/fetch_data.py")
    out = {}
    with open(path, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            a = (r["activity_in_[-]"] or "").strip()
            if a:
                out.setdefault(r["catalyst_charge-Nr"].strip(), []).append((float(r["catalyst_runtime_in_[d]"]), float(a)))
    return {k: np.array(sorted(v)) for k, v in out.items()}


def fit(law, t, a):
    f, p0, _ = LAWS[law]
    lb = [1e-6] if len(p0) == 1 else [1e-6, 1.0]
    ub = [10.0] if len(p0) == 1 else [10.0, 5.0]             # the order between 1 and 5, as in the twin
    res = least_squares(lambda p: f(t, p) - a, p0, bounds=(lb, ub))
    return res.x, float(np.sqrt(np.mean(res.fun ** 2)))


def bic(rmse, n, p):
    return float(n * np.log(max(rmse, 1e-9) ** 2) + p * np.log(n))


def choose(t, a):
    """The twin's rule: the law with the fitted order is tried only with four points in time or more (two cannot
    show a curve, three fix it exactly), and taken only if it buys more than its extra number costs."""
    pe, re_ = fit("exponential", t, a)
    pn, rn = fit("order_n", t, a)
    be, bn = bic(re_, len(t), 1), bic(rn, len(t), 2)
    picked = "order_n" if len(t) >= MIN_TIMES_FOR_ORDER and bn < be else "exponential"
    return picked, dict(exponential=pe, order_n=pn), dict(exponential=be, order_n=bn)


def day_reaching(law, p, level, t_max=2000.0):
    tt = np.linspace(0.0, t_max, 200001)
    aa = LAWS[law][0](tt, p)
    hit = np.nonzero(aa <= level)[0]
    return float(tt[hit[0]]) if len(hit) else None


def every_5_days(t, a, until=30.0):
    """One point about every 5 days up to `until`: what a check run every 5 runs of a day each would give."""
    idx = sorted({int(np.argmin(np.abs(t - d))) for d in np.arange(0.0, until + 0.1, 5.0) if np.min(np.abs(t - d)) <= 2.5})
    return t[idx], a[idx]


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load()
    summary = {}
    for charge, pts in data.items():
        t, a = pts[:, 0], pts[:, 1]
        if len(t) < 10:
            continue
        early, late = t <= 30.0, t > 30.0
        actual_30 = float(t[np.nonzero(a <= 0.30)[0][0]]) if np.any(a <= 0.30) else None
        row = dict(points=int(len(t)), days=float(t.max()), activity_end=float(a[-1]), day_first_below_30pct=actual_30, laws={})
        print(f"\nCharge {charge}: {len(t)} points over {t.max():.0f} days, activity at the end {100 * a[-1]:.0f} %"
              + (f", first below 30 % on day {actual_30:.0f}" if actual_30 else ""))
        for law in LAWS:
            p_all, rmse_all = fit(law, t, a)
            p_early, _ = fit(law, t[early], a[early])
            pred_late = LAWS[law][0](t[late], p_early)
            rmse_fore = float(np.sqrt(np.mean((pred_late - a[late]) ** 2)))
            d30 = day_reaching(law, p_early, 0.30)
            row["laws"][law] = dict(words=LAWS[law][2], params=[float(v) for v in p_all], rmse_all=rmse_all, n_early=int(early.sum()),
                                    params_early=[float(v) for v in p_early], rmse_forecast=rmse_fore, day_30pct_forecast=d30,
                                    curve=dict(t=np.linspace(0, t.max(), 60).round(1).tolist(),
                                               a=LAWS[law][0](np.linspace(0, t.max(), 60), p_all).round(4).tolist()))
            print(f"  {law:13s} fitted to all points: typical miss {100 * rmse_all:4.1f} points of activity"
                  + (f" (n = {p_all[1]:.1f})" if law == "order_n" else "")
                  + f";  from the first 30 days ({int(early.sum())} points): later points missed by {100 * rmse_fore:4.1f}, "
                  + (f"30 % forecast for day {d30:.0f}" if d30 else "30 % never reached"))
        # ---- which law the twin's own rule picks, from all early points and from one point every 5 days
        row["choice"] = {}
        for label, (tt, aa) in (("first_30_days", (t[early], a[early])), ("every_5_days", every_5_days(t, a))):
            picked, pp, bb = choose(tt, aa)
            d_exp, d_n = day_reaching("exponential", pp["exponential"], 0.30), day_reaching("order_n", pp["order_n"], 0.30)
            late_err = float(np.sqrt(np.mean((LAWS[picked][0](t[late], pp[picked]) - a[late]) ** 2)))
            row["choice"][label] = dict(n=int(len(tt)), picked=picked, order=float(pp["order_n"][1]), bic=bb,
                                        day_30pct=(d_n if picked == "order_n" else d_exp), day_30pct_first_law=d_exp,
                                        rmse_forecast=late_err, params=[float(v) for v in pp[picked]])
            c = row["choice"][label]
            print(f"  the twin's rule on {label.replace('_', ' ')} ({len(tt)} points): picks "
                  + ("the fitted order" if picked == "order_n" else "the first law") + f" (order {pp['order_n'][1]:.1f}); "
                  + f"30 % expected on day {'-' if c['day_30pct'] is None else format(c['day_30pct'], '.0f')} "
                  + f"(the first law alone: day {'-' if d_exp is None else format(d_exp, '.0f')}); later points missed by {100 * late_err:.1f}")
        row["points_t"], row["points_a"] = t.round(2).tolist(), a.round(4).tolist()
        summary[charge] = row
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    lines = ["# Real data: ageing of a Cu/ZnO/Al2O3 methanol catalyst (Kaps et al., Edmond 2026)", "",
             "Typical miss in points of activity (100 = fresh). 'Forecast' = the law fitted to the first 30 days only, "
             "scored on the later points, and the day it expects the activity to reach 30 %.", "",
             "| Charge | Ageing law | fitted to all points | forecast from the first 30 days | 30 % expected on day | 30 % really reached on day |",
             "|---|---|---|---|---|---|"]
    for charge, row in summary.items():
        for law, d in row["laws"].items():
            lines.append(f"| {charge} ({row['points']} points, {row['days']:.0f} days) | {d['words']} | {100 * d['rmse_all']:.1f} | {100 * d['rmse_forecast']:.1f} | "
                         f"{'never' if d['day_30pct_forecast'] is None else format(d['day_30pct_forecast'], '.0f')} | "
                         f"{'-' if row['day_first_below_30pct'] is None else format(row['day_first_below_30pct'], '.0f')} |")
    lines += ["", "What the twin's own rule for choosing between its two laws does with the first 30 days:", "",
              "| Charge | activity points it is given | law it picks | 30 % expected on day | with the first law alone | really reached on day |", "|---|---|---|---|---|---|"]
    for charge, row in summary.items():
        for label, c in row["choice"].items():
            lines.append(f"| {charge} | {c['n']} ({label.replace('_', ' ')}) | "
                         + (f"order fitted ({c['order']:.1f})" if c["picked"] == "order_n" else "the first law (no curve seen)")
                         + f" | {'-' if c['day_30pct'] is None else format(c['day_30pct'], '.0f')} | "
                         f"{'-' if c['day_30pct_first_law'] is None else format(c['day_30pct_first_law'], '.0f')} | {row['day_first_below_30pct']:.0f} |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
