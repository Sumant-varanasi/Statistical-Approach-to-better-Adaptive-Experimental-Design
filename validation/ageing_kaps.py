"""
Validation on real data, 3: does the twin's ageing law describe a real catalyst?

    python validation/fetch_data.py            # once
    python validation/ageing_kaps.py           # a few seconds

THE DATA.  Kaps, Kortuz, Stefanova Wolff, Seidel-Morgenstern, "Methanol synthesis in a Berty reactor"
(time-resolved kinetic experiments), Edmond repository of the Max Planck Society, doi 10.17617/3.ANXNFF
(CC BY 4.0).  Its table DataInfo.csv gives, for three charges of a commercial CuO/ZnO/Al2O3 catalyst,
the activity (1 = fresh) measured again and again at one reference condition while the charge was in
use: 43 points over 162 days for charge 6, 15 over 119 days for charge 5, 4 for charge 12.

THE QUESTION.  The twin (smart/kinetics.py) takes the activity to fall by a constant share per day,
    exponential     a = exp(-d t)                       the twin's law
A copper catalyst that sinters usually loses activity fast at first and then ever more slowly, which
the textbook describes with a higher order of decay:
    second order    a = 1 / (1 + d t)
    order n         a = (1 + (n - 1) d t)^(-1 / (n - 1))    (n fitted; n -> 1 is the exponential)
Each law is fitted to each charge, and then asked the practical question the Catalyst health card
answers: from the first 30 days only, when will the activity reach 30 % of fresh?
"""
import os
import sys
import csv
import json
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "methanol_kaps", "DataInfo.csv")
OUT = os.path.join(HERE, "results", "ageing_kaps")

LAWS = dict(
    exponential=(lambda t, p: np.exp(-p[0] * t), [0.02], "the twin's law: a constant share lost per day"),
    second_order=(lambda t, p: 1.0 / (1.0 + p[0] * t), [0.02], "second order: fast at first, then slower"),
    order_n=(lambda t, p: (1.0 + (p[1] - 1.0) * p[0] * t) ** (-1.0 / (p[1] - 1.0)), [0.05, 3.0], "order n, with n fitted"),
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
    lb = [1e-6] if len(p0) == 1 else [1e-6, 1.05]
    ub = [10.0] if len(p0) == 1 else [10.0, 12.0]
    res = least_squares(lambda p: f(t, p) - a, p0, bounds=(lb, ub))
    return res.x, float(np.sqrt(np.mean(res.fun ** 2)))


def day_reaching(law, p, level, t_max=2000.0):
    tt = np.linspace(0.0, t_max, 200001)
    aa = LAWS[law][0](tt, p)
    hit = np.nonzero(aa <= level)[0]
    return float(tt[hit[0]]) if len(hit) else None


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load()
    summary = {}
    for charge, pts in data.items():
        t, a = pts[:, 0], pts[:, 1]
        if len(t) < 10:
            continue
        early = t <= 30.0
        late = t > 30.0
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
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
