"""
Figures of the checks against real data, from validation/results/*/summary.json:

    python validation/make_figures.py      # writes figures/validation_*.png

  validation_ocm_replay.png        best C2 yield found against the number of runs, per method
  validation_methanol_heat.png     predicted against measured outlet of hot runs, by what the model is told about the heats
  validation_ageing.png            a real catalyst's activity and three ageing laws fitted to its first 30 days
  validation_three_datasets.png    the three real data sets side by side: runs against best yield found for the two
                                   that are optimisation tests, days against activity for the ageing record
  validation_vs_rule_of_thumb.png  the advisor against a rule-of-thumb routine on both optimisation data sets, the
                                   same advisor with its feedback switched off, and how its model improves run by run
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
    names = dict(exponential="the twin's first law (the same share lost every day)", second_order="second-order law",
                 order_n="the twin's law now (order of the ageing fitted)")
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


def _replay_panel(ax, s, order, names, colours, shade, pass_at=90.0, hero="advisor", dashed=()):
    """Runs done against the best yield found (% of the best there is), one line per method."""
    n = s["budget"]
    x = np.arange(1, n + 1)
    ax.axvspan(0.5, shade + 0.5, color=INK, alpha=0.05, lw=0)
    ax.axhline(pass_at, color=INK2, lw=1, ls=(0, (2, 3)))
    ends = np.array([s["methods"][k]["curve"][-1] for k in order])
    lo = min(min(s["methods"][k]["curve"]) for k in order)
    span = 102 - np.floor(lo / 10) * 10
    rank = np.argsort(np.argsort(ends))
    ys = np.clip(ends.mean() + (rank - (len(order) - 1) / 2) * span * 0.075, None, 100.5 - (len(order) - 1 - rank) * span * 0.075)
    for j, k in enumerate(order):
        cv = s["methods"][k]["curve"]
        ax.plot(x, cv, color=colours[k], lw=2.6 if k == hero else 1.8, marker=None if k in dashed else "o", ms=3.5, mec=SURFACE, mew=0.8,
                zorder=5 if k == hero else 3, ls=(0, (4, 2)) if k in dashed else "-")
        ax.plot([n + 0.15, n + 0.8], [cv[-1], ys[j]], color=colours[k], lw=1.2, clip_on=False)
        ax.text(n + 0.95, ys[j], f"{names[k]}  {cv[-1]:.0f} %", color=INK, va="center", fontsize=8.5, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2), zorder=6)
    ax.set_xlim(0.5, n + 0.5 + n * 0.62)
    ax.set_xticks([1] + list(range(5, n + 1, 5)))
    ax.set_ylim(np.floor(lo / 10) * 10, 102)
    ax.set_xlabel("runs done")
    ax.grid(axis="x", visible=False)
    cv = s["methods"][hero]["curve"]
    return next((i + 1 for i, v in enumerate(cv) if v >= pass_at), None)


def three():
    o, m, a = read("ocm_replay", "summary.json"), read("methanol_replay", "summary.json"), read("ageing_kaps", "summary.json")
    if not (o and m and a):
        return print("the three-data-set figure needs ocm_replay, methanol_replay and ageing_kaps results")
    from ageing_kaps import LAWS
    col = dict(advisor=C[0], advisor_v7=C[0], gp_ei=C[1], advisor_no_heat=C[2], ofat=C[3], random=C[4])
    v7 = "advisor_v7" in o["methods"]                       # the page's default advisor, when it has been replayed
    fig, axs = plt.subplots(1, 3, figsize=(15.6, 4.9), gridspec_kw=dict(width_ratios=[1.12, 1.12, 1.0]))
    # ---- 1. methane coupling
    r1 = _replay_panel(axs[0], o, [k for k in ("advisor_v7", "advisor", "gp_ei", "ofat", "random") if k in o["methods"]],
                       dict(advisor_v7="our advisor (v7, the page's)", advisor="our advisor (v5)" if v7 else "our advisor",
                            gp_ei="standard optimiser,\nno chemistry", ofat="one knob at a time", random="random choice"), col, 5,
                       hero="advisor_v7" if v7 else "advisor", dashed=("advisor",) if v7 else ())
    axs[0].set_ylabel("best yield found so far, % of the best there is")
    axs[0].set_title(f"1. Methane coupling: {len(o['catalysts'])} catalysts, 216 measured conditions each\n"
                     + (f"our advisor passes 90 % of the best yield at run {r1}; the methods without chemistry have not by run {o["budget"]}" if r1 else "no method passes 90 %"),
                     loc="left", fontsize=10, color=INK)
    # ---- 2. methanol synthesis
    r2 = _replay_panel(axs[1], m, [k for k in ("advisor", "advisor_no_heat", "gp_ei", "random") if k in m["methods"]],
                       dict(advisor="our advisor (v5)", advisor_no_heat="our advisor, not told\nthe heats of reaction", gp_ei="standard optimiser,\nno chemistry", random="random choice"), col, 5)
    others = [k for k in ("gp_ei", "random") if next((i for i, v in enumerate(m["methods"][k]["curve"]) if v >= 90.0), None) is None]
    axs[1].set_title(f"2. Methanol synthesis: {m['pool']} measured runs, {m['seeds']} starting sets\n"
                     + (f"our advisor passes 90 % of the best yield at run {r2}" if r2 else f"our advisor reaches {m['methods']['advisor']['curve'][-1]:.0f} % by run {m['budget']}"),
                     loc="left", fontsize=10, color=INK)
    for ax in axs[:2]:
        ax.text(3, ax.get_ylim()[0] + 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "5 first runs", ha="center", color=INK2, fontsize=8.5)
        ax.text(ax.get_xlim()[1], 90.8, "90 %", ha="right", color=INK2, fontsize=8.5)
    # ---- 3. ageing (not an optimisation: days against activity)
    ax = axs[2]
    row = a[max(a, key=lambda k: a[k]["points"])]
    t, act = np.array(row["points_t"]), 100 * np.array(row["points_a"])
    tt = np.linspace(0, t.max(), 300)
    ax.axvspan(0, 30, color=INK, alpha=0.05, lw=0)
    ax.axhline(30, color=INK2, lw=1, ls=(0, (2, 3)))
    for k, c, lab in (("exponential", C[1], "our first ageing law"), ("order_n", C[0], "our ageing law now (order fitted)")):
        ax.plot(tt, 100 * LAWS[k][0](tt, row["laws"][k]["params_early"]), color=c, lw=2, label=f"{lab}: 30 % on day {row['laws'][k]['day_30pct_forecast']:.0f}")
    ax.scatter(t, act, s=22, color=INK, edgecolor=SURFACE, linewidth=0.7, zorder=4, label=f"measured: 30 % on day {row['day_first_below_30pct']:.0f}")
    ax.set_xlim(0, t.max() + 4)
    ax.set_ylim(0, 105)
    ax.set_xlabel("days in use")
    ax.set_ylabel("catalyst activity, % of fresh")
    ax.text(15, 3, "fitted on\nthese 30 days", ha="center", color=INK2, fontsize=8.5)
    ax.legend(loc="upper right", fontsize=8.5, handlelength=1.6)
    ax.grid(axis="x", visible=False)
    ax.set_title("3. Catalyst ageing: an activity record, not an optimisation\n"
                 f"30 % activity: first law day {row['laws']['exponential']['day_30pct_forecast']:.0f}, fixed law day "
                 f"{row['laws']['order_n']['day_30pct_forecast']:.0f}, real day {row['day_first_below_30pct']:.0f}", loc="left", fontsize=10, color=INK)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIG, "validation_three_datasets.png"), dpi=170)
    plt.close(fig)
    print("wrote validation_three_datasets.png", "| advisor passes 90 % at run", r1, "(methane coupling),", r2, "(methanol)")


def vs_rules():
    o, m = read("ocm_replay", "summary.json"), read("methanol_replay", "summary.json")
    if not (o and m and "rules" in o["methods"] and "rules" in m["methods"] and "advisor_log" in o["methods"]):
        return print("the rule-of-thumb figure needs the replays with the methods rules, advisor_frozen and advisor_log")
    col = dict(advisor=C[0], advisor_v7=C[0], advisor_frozen=C[2], rules=C[1], ofat=C[3], random=C[4])
    fig, axs = plt.subplots(1, 3, figsize=(16.4, 5.0), gridspec_kw=dict(width_ratios=[1.15, 1.15, 0.9]))
    v7 = "advisor_v7" in o["methods"]
    hero = "advisor_v7" if v7 else "advisor"
    r1 = _replay_panel(axs[0], o, [k for k in ("advisor_v7", "advisor", "advisor_frozen", "rules", "ofat", "random") if k in o["methods"]],
                       dict(advisor_v7="our advisor (v7, the page's)", advisor="our advisor (v5)", advisor_frozen="v5, feedback switched off",
                            rules="rule of thumb for this chemistry", ofat="one knob at a time", random="random choice"), col, 5,
                       hero=hero, dashed=("advisor",) if v7 else ())
    rr = o["methods"]["rules"]["curve"]
    axs[0].set_ylabel("best yield found so far, % of the best there is")
    axs[0].set_title(f"1. Methane coupling: {len(o['catalysts'])} catalysts x {o['seeds']} starts, 216 measured conditions\n"
                     f"after {o['budget']} runs: advisor {o['methods'][hero]['curve'][-1]:.0f} %, rule of thumb {rr[-1]:.0f} %", loc="left", fontsize=10, color=INK)
    r2 = _replay_panel(axs[1], m, [k for k in ("advisor", "advisor_frozen", "rules", "random") if k in m["methods"]],
                       dict(advisor="our advisor (v5)", advisor_frozen="v5, feedback switched off", rules="rule of thumb for this chemistry",
                            random="random choice"), col, 5)
    axs[1].set_title(f"2. Methanol synthesis: {m['pool']} measured runs, {m['seeds']} starts\n"
                     f"after {m['budget']} runs: advisor {m['methods']['advisor']['curve'][-1]:.0f} %, rule of thumb {m['methods']['rules']['curve'][-1]:.0f} %",
                     loc="left", fontsize=10, color=INK)
    for ax in axs[:2]:
        ax.text(3, ax.get_ylim()[0] + 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "5 first runs", ha="center", color=INK2, fontsize=8.5)
        ax.text(ax.get_xlim()[1], 90.8, "90 %", ha="right", color=INK2, fontsize=8.5)
    # ---- 3. does it learn?  the model's miss on the conditions it has NOT been given, before each chosen run
    ax = axs[2]
    for s_, name, c, mk in ((o, "methane coupling", C[0], "o"), (m, "methanol synthesis", C[3], "s")):
        L = s_["methods"]["advisor_log"]["learning"]
        x = np.array(L["run"]) - 1                       # runs the model has been given when it makes this prediction
        ax.plot(x, L["rmse_unseen"], color=c, lw=2, marker=mk, ms=4, mec=SURFACE, mew=0.8)
        up = name == "methane coupling"                  # the two line ends are close: one label above its line, one below
        ax.text(x[-1] + 0.4, L["rmse_unseen"][-1] + (1.5 if up else -1.3), f"{name}\n{L['rmse_unseen'][0]:.1f} -> {L['rmse_unseen'][-1]:.1f} points",
                color=INK, va="center", fontsize=8.5)
    ax.set_xlim(4.5, max(o["budget"], m["budget"]) + 9)
    ax.set_ylim(0, None)
    ax.set_xticks([5, 10, 15, 20][: 4 if o["budget"] >= 20 else 3])
    ax.set_xlabel("runs the model has been given")
    ax.set_ylabel("typical miss of its predicted yield\non the conditions it has not seen, points")
    ax.grid(axis="x", visible=False)
    ax.set_title("3. Does it learn from the feedback?\nits picture of the unseen conditions, run by run", loc="left", fontsize=10, color=INK)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(FIG, "validation_vs_rule_of_thumb.png"), dpi=170)
    plt.close(fig)
    print("wrote validation_vs_rule_of_thumb.png")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    ocm()
    methanol()
    ageing()
    three()
    vs_rules()
