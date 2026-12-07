"""
The figures of the A0 poster, drawn at the size they are printed (type of 19-21 pt, vector):

    python poster/make_poster_figures.py        # writes poster/fig/*.svg from validation/results/*/summary.json

  ocm.svg        methane coupling replay: best yield found against runs, per method
  methanol.svg   methanol synthesis replay, the same
  learning.svg   the model's miss on the conditions it has not seen, run by run
  virtual.svg    the virtual reactor: runs needed to reach 90 % of the best profit (README section 3.5)
  heat.svg       methanol, fitted on cold runs and tested on hot ones: the miss by what the model is told about the heats
  ageing.svg     a real catalyst's activity, and the two ageing laws fitted to its first 30 days

A figure is as wide in millimetres as its place on the poster, so the type sizes below are the printed ones.
"""
import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, "fig")
MM = 1 / 25.4
BLUE, ORANGE, GREEN, YELLOW, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"   # the page's colours, fixed order
GREY = "#9aa3b2"
INK, INK2, LINE, SURFACE = "#141820", "#4a5160", "#d7dbe3", "#ffffff"
T, TS = 22, 20                                                     # type sizes in points: labels, ticks
plt.rcParams.update({"font.family": "Segoe UI", "font.size": T, "svg.fonttype": "none", "axes.edgecolor": "#aab1bf", "axes.linewidth": 1.2,
                     "axes.labelcolor": INK2, "axes.labelsize": T, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "xtick.labelsize": TS, "ytick.labelsize": TS, "xtick.major.size": 6, "ytick.major.size": 0, "xtick.major.width": 1.2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": LINE, "grid.linewidth": 1.0,
                     "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none", "legend.frameon": False,
                     "axes.labelpad": 10, "axes.axisbelow": True})


def read(name):
    with open(os.path.join(ROOT, "validation", "results", name, "summary.json"), encoding="utf-8") as fh:
        return json.load(fh)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), format="svg")
    plt.close(fig)
    print("wrote poster/fig/" + name)


def replay(name, s, lines, w, h, ylo, label_w, even=()):
    """Best yield found so far against runs.  lines: (key, label, colour, style, hero).  The labels sit at the line
    ends; those listed in `even` are spaced evenly around their mean and tied to their lines by a short lead."""
    n = s["budget"]
    x = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(w * MM, h * MM))
    ax.axvspan(0.5, 5.5, color=INK, alpha=0.055, lw=0)
    ax.text(3, 99.3, "5 first runs,\nthe same\nfor all", ha="center", va="top", color=INK2, fontsize=TS, linespacing=1.15)
    ends = {k: s["methods"][k]["curve"][-1] for k, *_ in lines}
    gap = 10.6 / ((h - 32) / (101 - ylo))                       # 10.6 mm between label centres, in y units
    ys = dict(ends)
    grp = sorted(even, key=lambda k: ends[k])
    mid = np.mean([ends[k] for k in grp]) if grp else 0
    for i, k in enumerate(grp):
        ys[k] = mid + (i - (len(grp) - 1) / 2) * gap
    top = max(ys.values())
    if top > 99.5:                                               # keep the top label inside the axes
        for k in grp:
            ys[k] -= top - 99.5
    for k, label, c, ls, hero in lines:
        cv = s["methods"][k]["curve"]
        ax.plot(x, cv, color=c, lw=5.5 if hero else 3.6, ls=ls, marker="o", ms=11 if hero else 8.5, mec="white", mew=1.6, zorder=6 if hero else 3,
                solid_capstyle="round")
        ax.plot([n + 0.25, n + 1.25], [cv[-1], ys[k]], color=c, lw=2.0, clip_on=False)
        ax.text(n + 1.6, ys[k], f"{label}  {cv[-1]:.0f} %", color=INK, va="center", fontsize=T, fontweight="bold" if hero else "normal", clip_on=False)
    ax.set_xlim(0.5, n + 0.6)
    ax.set_ylim(ylo, 101)
    ax.set_xticks([1, 5, 10, 15, 20][: 5 if n >= 20 else 4])
    ax.set_xlabel("runs done")
    ax.set_ylabel("best yield found so far,\n% of the best in the data")
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(left=33 / w, right=1 - label_w / w, bottom=27 / h, top=1 - 5 / h)
    save(fig, name)


def ocm():
    s = read("ocm_replay")
    replay("ocm.svg", s, [("advisor_v7", "our advisor", BLUE, "-", True), ("advisor", "its older version (v5)", BLUE, (0, (4, 2.2)), False),
                          ("rules", "rule of thumb", ORANGE, "-", False), ("ofat", "one knob at a time", YELLOW, "-", False),
                          ("random", "random choice", PINK, "-", False), ("advisor_frozen", "v5, feedback off", GREEN, "-", False)],
           w=292, h=166, ylo=40, label_w=110, even=("advisor_v7", "advisor", "rules", "ofat", "random", "advisor_frozen"))


def methanol():
    s = read("methanol_replay")
    replay("methanol.svg", s, [("advisor", "our advisor (v5)", BLUE, "-", True), ("advisor_frozen", "v5, feedback off", GREEN, "-", False),
                               ("random", "random choice", PINK, "-", False), ("rules", "rule of thumb", ORANGE, "-", False)],
           w=258, h=166, ylo=10, label_w=102)


def learning():
    o, m = read("ocm_replay")["methods"]["advisor_log"]["learning"], read("methanol_replay")["methods"]["advisor_log"]["learning"]
    w, h = 205, 166
    fig, ax = plt.subplots(figsize=(w * MM, h * MM))
    for L, c, mk, ls in ((o, INK, "o", "-"), (m, INK2, "s", (0, (4, 2.2)))):
        x = np.array(L["run"]) - 1                                # runs the model had been given when it made the prediction
        ax.plot(x, L["rmse_unseen"], color=c, lw=4.2, ls=ls, marker=mk, ms=9.5, mec="white", mew=1.5)
    ax.text(7.4, 12.4, f"methane coupling\n{o['rmse_unseen'][0]:.1f} → {o['rmse_unseen'][-1]:.1f} points", color=INK, fontsize=T, va="center", linespacing=1.2)
    ax.text(8.6, 1.35, f"methanol synthesis\n{m['rmse_unseen'][0]:.1f} → {m['rmse_unseen'][-1]:.1f} points", color=INK, fontsize=T, va="center", linespacing=1.2)
    ax.set_xlim(4.4, 19.6)
    ax.set_ylim(0, 17)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xticks([5, 10, 15, 19])
    ax.set_xlabel("runs the model has been given")
    ax.set_ylabel("typical miss of its predicted yield on\nconditions it has not seen, points")
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(left=36 / w, right=1 - 5 / w, bottom=27 / h, top=1 - 5 / h)
    save(fig, "learning.svg")


def virtual():
    """README section 3.5: median runs to reach 90 % of the best profit, 10 campaigns of 25 runs per method and chemistry."""
    rows = [("our advisor", BLUE, 9.5, 9.0), ("rule of thumb", ORANGE, 21.0, None), ("Bayesian optimisation\nwithout chemistry", GREY, None, None)]
    w, h = 236, 116
    fig, axs = plt.subplots(1, 2, figsize=(w * MM, h * MM), sharey=True)
    for ax, col, name in zip(axs, (2, 3), ("simple reaction", "complex reaction")):
        for i, r in enumerate(rows):
            v = r[col]
            y = len(rows) - 1 - i
            if v is None:
                ax.barh(y, 25, height=0.56, color=r[1], alpha=0.28, lw=0)
                ax.text(24.0, y, "over 25", ha="right", va="center", fontsize=T, color=INK)
            else:
                ax.barh(y, v, height=0.56, color=r[1], lw=0)
                ax.text(v + 0.9, y, f"{v:g}", va="center", fontsize=T, fontweight="bold" if i == 0 else "normal", color=INK)
        ax.set_xlim(0, 25)
        ax.set_xticks([0, 10, 20])
        ax.set_ylim(-0.55, len(rows) - 0.45)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=T, color=INK, linespacing=1.05)
        ax.grid(axis="y", visible=False)
        ax.set_title(name, loc="left", fontsize=T, color=INK2, pad=10)
    fig.supxlabel("runs needed to reach 90 % of the best profit", fontsize=T, color=INK2, x=0.5, y=0.015)
    fig.subplots_adjust(left=88 / w, right=1 - 4 / w, bottom=27 / h, top=1 - 14 / h, wspace=0.14)
    save(fig, "virtual.svg")


def heat():
    v = read("methanol_equilibrium")["variants"]
    rows = [("right", "the published heats"), ("neutral", "no heat (0 kJ/mol)"), ("wrong", "the wrong sign"), ("one_way", "one-way reactions")]
    w, h = 236, 116
    fig, axs = plt.subplots(1, 2, figsize=(w * MM, h * MM), sharey=True)
    for ax, key, name in zip(axs, ("meoh", "co"), ("methanol", "CO")):
        for i, (k, _) in enumerate(rows):
            y = len(rows) - 1 - i
            val = v[k]["hot"][key]
            ax.barh(y, val, height=0.58, color=BLUE if i == 0 else GREY, lw=0)
            ax.text(val + 0.05, y, f"{val:.2f}", va="center", fontsize=T, fontweight="bold" if i == 0 else "normal", color=INK)
        ax.set_xlim(0, 2.75)
        ax.set_xticks([0, 1, 2])
        ax.set_ylim(-0.55, len(rows) - 0.45)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[1] for r in rows][::-1], fontsize=T, color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_title(name, loc="left", fontsize=T, color=INK2, pad=10)
    fig.supxlabel("typical miss on the hot runs, mol-% of the outlet", fontsize=T, color=INK2, x=0.5, y=0.015)
    fig.subplots_adjust(left=80 / w, right=1 - 4 / w, bottom=27 / h, top=1 - 14 / h, wspace=0.12)
    save(fig, "heat.svg")


def ageing(charge="6"):
    row = read("ageing_kaps")[charge]
    t, a = np.array(row["points_t"]), 100 * np.array(row["points_a"])
    d1 = row["laws"]["exponential"]["params_early"][0]
    dn, order = row["laws"]["order_n"]["params_early"]
    q = order - 1
    tt = np.linspace(0, t.max(), 300)
    w, h = 236, 116
    fig, ax = plt.subplots(figsize=(w * MM, h * MM))
    ax.axvspan(0, 30, color=INK, alpha=0.055, lw=0)
    ax.text(15, 2.5, "fitted on\n30 days", ha="center", va="bottom", color=INK2, fontsize=TS, linespacing=1.15)
    ax.axhline(30, color=INK2, lw=1.4, ls=(0, (2, 3)))
    ax.plot(tt, 100 * np.exp(-d1 * tt), color=ORANGE, lw=4)
    ax.plot(tt, 100 * (1 + q * dn * tt) ** (-1 / q), color=BLUE, lw=5)
    ax.scatter(t, a, s=95, color=INK, edgecolor="white", linewidth=1.5, zorder=5)
    f1, fn, real = row["laws"]["exponential"]["day_30pct_forecast"], row["laws"]["order_n"]["day_30pct_forecast"], row["day_first_below_30pct"]
    ax.text(47, 97, "30 % of fresh is reached on", color=INK2, fontsize=TS, va="center", ha="left")
    for y, mark, text, bold in ((85, dict(color=INK, marker="o", ms=10, mec="white", mew=1.5, lw=0), f"measured: day {real:.0f}", True),
                                (73, dict(color=BLUE, lw=5), f"order of the ageing fitted: day {fn:.0f}", True),
                                (61, dict(color=ORANGE, lw=4), f"first law: day {f1:.0f}", False)):
        ax.plot([48, 57] if mark.get("lw") else [52.5], [y, y] if mark.get("lw") else [y], **mark)
        ax.text(61, y, text, color=INK, fontsize=T, va="center", ha="left", fontweight="bold" if bold else "normal")
    ax.set_xlim(0, t.max() + 3)
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 30, 50, 100])
    ax.set_xlabel("days on stream")
    ax.set_ylabel("activity, % of fresh")
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(left=33 / w, right=1 - 4 / w, bottom=27 / h, top=1 - 5 / h)
    save(fig, "ageing.svg")


def scaling():
    """What a longer chain of reactions costs (scaling_study.py): the time of one fit and the miss of the predictions."""
    with open(os.path.join(ROOT, "analysis_scaling", "scaling_summary.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    t = d["table"]
    n = np.array([r["n"] for r in t])
    fit, miss = np.array([r["time_fit"] for r in t]), np.array([r["miss_rel_pct"] for r in t])
    w, h = 232, 84
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(w * MM, h * MM))
    ax.plot(n, fit, color=BLUE, lw=5, marker="o", ms=11, mec="white", mew=1.5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.set_xticklabels(["1", "2", "4", "8", "16"])
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(["1 s", "10 s", "100 s"])
    ax.set_ylim(1.5, 600)
    ax.minorticks_off()
    ax.text(1.15, fit[0] * 0.95, f"{fit[0]:.0f} s", fontsize=T, fontweight="bold", va="top", ha="left")
    ax.text(15, fit[-1] * 1.35, f"{fit[-1] / 60:.1f} min", fontsize=T, fontweight="bold", va="bottom", ha="right")
    ax.set_title("time of one fit", loc="left", fontsize=T, color=INK2, pad=10)
    bx.plot(n, miss, color=ORANGE, lw=5, marker="o", ms=11, mec="white", mew=1.5)
    bx.set_xscale("log", base=2)
    bx.set_xticks([1, 2, 4, 8, 16])
    bx.set_xticklabels(["1", "2", "4", "8", "16"])
    bx.minorticks_off()
    bx.set_ylim(0, 1.0)
    bx.set_yticks([0, 0.5, 1.0])
    bx.set_yticklabels(["0", "0.5 %", "1 %"])
    bx.text(1.15, miss[0] - 0.04, f"{miss[0]:.1f} %", fontsize=T, fontweight="bold", va="top", ha="left")
    bx.text(15, miss[-1] + 0.13, f"{miss[-1]:.1f} %", fontsize=T, fontweight="bold", va="bottom", ha="right")
    bx.set_title("prediction miss", loc="left", fontsize=T, color=INK2, pad=10)
    fig.supxlabel("reactions in the network", fontsize=T, color=INK2, x=0.53, y=0.01)
    fig.subplots_adjust(left=25 / w, right=1 - 5 / w, bottom=25 / h, top=1 - 13 / h, wspace=0.34)
    save(fig, "scaling.svg")


if __name__ == "__main__":
    ocm()
    methanol()
    learning()
    virtual()
    heat()
    ageing()
    scaling()
