"""
Figures of the checks against real data, from validation/results/*/summary.json:

    python validation/make_figures.py      # writes figures/validation_*.png

  validation_ocm_replay.png        best C2 yield found against the number of runs, per method
  validation_methanol_heat.png     predicted against measured outlet of hot runs, by what the model is told about the heats
  validation_ageing.png            a real catalyst's activity and three ageing laws fitted to its first 30 days
"""
import os
import sys
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FIG = os.path.join(os.path.dirname(HERE), "figures")
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]      # the page's categorical colours, in their fixed order
INK, INK2, LINE, SURFACE = "#141820", "#4a5160", "#d7dbe3", "#fcfcfb"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": LINE, "axes.labelcolor": INK2, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": LINE, "grid.linewidth": 0.6, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "legend.frameon": False})


def read(*parts):
    p = os.path.join(HERE, "results", *parts)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def spread(ys, gap):
    """Label heights for line ends: the given values, pushed apart to at least `gap`."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def ocm():
    s = read("ocm_replay", "summary.json")
    if not s:
        return print("no replay results yet")
    order = [k for k in ("advisor", "gp_ei", "physics_only", "ofat", "random") if k in s["methods"]]
    short = dict(advisor="the advisor", gp_ei="Bayesian optimisation without chemistry", physics_only="the physics model alone",
                 ofat="one factor at a time", random="random choice")
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    n = s["budget"]
    x = np.arange(1, n + 1)
    ax.axvspan(0.5, 5.5, color=INK, alpha=0.05, lw=0)
    ax.text(3, 101.2, "5 first runs\n(the same for all)", ha="center", va="top", color=INK2, fontsize=9)
    ends = np.array([s["methods"][k]["curve"][-1] for k in order])
    rank = np.argsort(np.argsort(ends))                       # labels evenly spaced, in the order of the line ends,
    ys = ends.mean() + (rank - (len(order) - 1) / 2) * 3.6     # each tied to its line by a short lead in the line's colour
    for j, k in enumerate(order):
        cv = s["methods"][k]["curve"]
        ax.plot(x, cv, color=C[j], lw=2.4 if k == "advisor" else 2, marker="o", ms=4, mec=SURFACE, mew=1, zorder=5 if k == "advisor" else 3)
        ax.plot([n + 0.15, n + 0.9], [cv[-1], ys[j]], color=C[j], lw=1.2, clip_on=False)
        ax.text(n + 1.05, ys[j], f"{short[k]}  {cv[-1]:.0f} %", color=INK, va="center", fontsize=9)
    ax.set_xlim(0.5, n + 9.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    lo = min(min(s["methods"][k]["curve"]) for k in order)
    ax.set_ylim(np.floor(lo / 5) * 5, 102)
    ax.set_xlabel("runs done")
    ax.set_ylabel("best C2 yield found, % of the best of the 216")
    ax.set_title(f"Real methane-coupling data: {len(s['catalysts'])} catalysts x {s['seeds']} starting points, replayed", loc="left", fontsize=11, color=INK)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "validation_ocm_replay.png"), dpi=170)
    plt.close(fig)
    print("wrote validation_ocm_replay.png")


def methanol():
    s = read("methanol_equilibrium", "summary.json")
    if not s:
        return print("no methanol results yet")
    order = ("right", "neutral", "wrong", "one_way")
    title = dict(right="told the true heats", neutral="told 'hardly any heat'", wrong="told the wrong directions", one_way="not told they run both ways")
    fig, axs = plt.subplots(1, 4, figsize=(11.5, 3.6), sharex=True, sharey=True)
    top = 0.0
    for k in order:
        d = s["variants"][k]["parity_hot"]
        top = max(top, np.max(d["meas"]), np.percentile(np.array(d["pred"]), 98))
    top = float(np.ceil(top))
    for ax, k in zip(axs, order):
        v = s["variants"][k]
        pr, me = np.array(v["parity_hot"]["pred"]), np.array(v["parity_hot"]["meas"])
        ax.plot([0, top], [0, top], color=INK2, lw=1)
        ax.scatter(me[:, 0], np.clip(pr[:, 0], 0, top), s=26, color=C[0], edgecolor=SURFACE, linewidth=0.8, label="methanol", zorder=3)
        ax.scatter(me[:, 1], np.clip(pr[:, 1], 0, top), s=26, color=C[1], marker="s", edgecolor=SURFACE, linewidth=0.8, label="CO", zorder=3)
        ax.set_title(f"{title[k]}\nmissed by {v['hot']['meoh']:.2f} (methanol), {v['hot']['co']:.2f} (CO)", fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.set_xlabel("measured, mol-%")
    axs[0].set_ylabel("the model's prediction, mol-%")
    axs[0].legend(loc="upper left", fontsize=9, handletextpad=0.3)
    h = s["variants"]["right"]["hot"]
    fig.suptitle(f"Real methanol-synthesis data: fitted on the {h['n_train']} runs below 225 C, predicting the {h['n_test']} hotter runs it has not seen",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(FIG, "validation_methanol_heat.png"), dpi=170, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote validation_methanol_heat.png")


def ageing():
    s = read("ageing_kaps", "summary.json")
    if not s:
        return print("no ageing results yet")
    from ageing_kaps import LAWS
    charge = max(s, key=lambda k: s[k]["points"])
    row = s[charge]
    t, a = np.array(row["points_t"]), 100 * np.array(row["points_a"])
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ax.axvspan(0, 30, color=INK, alpha=0.05, lw=0)
    ax.text(15, 103, "fitted on\nthese 30 days", ha="center", va="top", color=INK2, fontsize=9)
    ax.axhline(30, color=INK2, lw=1, ls=(0, (2, 3)))
    ax.text(t.max() + 93, 31.5, "30 % of fresh", ha="right", color=INK2, fontsize=9)
    tt = np.linspace(0, t.max(), 300)
    names = dict(exponential="the twin's law (the same share lost every day)", second_order="second-order law", order_n="law with a fitted order")
    ends, keys = [], ("exponential", "second_order", "order_n")
    for k in keys:
        ends.append(100 * LAWS[k][0](np.array([t.max()]), row["laws"][k]["params_early"])[0])
    ys = spread([max(e, 4.0) for e in ends], 7.5)
    for j, k in enumerate(keys):
        ax.plot(tt, 100 * LAWS[k][0](tt, row["laws"][k]["params_early"]), color=C[j], lw=2)
        d = row["laws"][k]["day_30pct_forecast"]
        ax.text(t.max() + 3, ys[j], f"{names[k]}:\nexpects 30 % on day {'-' if d is None else format(d, '.0f')}", color=INK, va="center", fontsize=9, linespacing=1.0)
    ax.scatter(t, a, s=30, color=INK, edgecolor=SURFACE, linewidth=0.8, zorder=4, label="measured activity")
    ax.set_xlim(0, t.max() + 95)
    ax.set_xticks(np.arange(0, t.max() + 1, 25))
    ax.set_ylim(0, 105)
    ax.set_xlabel("days in use")
    ax.set_ylabel("activity, % of fresh")
    ax.set_title(f"A real methanol catalyst (charge {charge}): it reached 30 % on day {row['day_first_below_30pct']:.0f}", loc="left", fontsize=11, color=INK)
    ax.legend(loc="upper left", fontsize=9, bbox_to_anchor=(0.2, 0.98))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "validation_ageing.png"), dpi=170)
    plt.close(fig)
    print("wrote validation_ageing.png")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    ocm()
    methanol()
    ageing()
