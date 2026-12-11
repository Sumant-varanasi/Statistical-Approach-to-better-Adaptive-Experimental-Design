"""
Draws Figure 1 of the final report from the stored results of the real-data checks.

    python make_report_figure.py <project_files folder> <output.pdf>

Reads validation/results/ocm_replay/summary.json and validation/results/methanol_replay/summary.json
(written by validation/ocm_replay.py and validation/methanol_replay.py). Nothing is simulated here.
"""
import os
import sys
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = sys.argv[1], sys.argv[2]
res = os.path.join(root, "validation", "results")
o = json.load(open(os.path.join(res, "ocm_replay", "summary.json")))["methods"]
m = json.load(open(os.path.join(res, "methanol_replay", "summary.json")))["methods"]

INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "Times New Roman"],
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "legend.fontsize": 7, "legend.frameon": False,
})

# one colour per method in every panel (categorical slots 1-5 of the validated palette; linestyle as a second cue)
STYLE = {
    "advisor":  dict(color="#257de0", lw=1.9, ls="-"),
    "rules":    dict(color="#f47230", lw=1.2, ls=(0, (5, 2))),
    "gp_ei":    dict(color="#00b894", lw=1.2, ls=(0, (6, 2, 1.5, 2))),
    "frozen":   dict(color="#f2a600", lw=1.2, ls=(0, (1.5, 1.5))),
    "random":   dict(color="#ee7fac", lw=1.0, ls="-"),
}
LABEL = {"advisor": "our advisor", "rules": "rule of thumb (script)", "gp_ei": "BO without chemistry",
         "frozen": "advisor, feedback off after run 5", "random": "random choice"}

fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.05), gridspec_kw=dict(width_ratios=[1.25, 1.0, 0.95]))
panels = [
    (axs[0], o, dict(advisor="advisor_v7", rules="rules", gp_ei="gp_ei", frozen="advisor_frozen", random="random"),
     "(a) Methane coupling: 10 catalysts $\\times$ 3 starts", (40, 100)),
    (axs[1], m, dict(advisor="advisor", rules="rules", gp_ei="gp_ei", frozen="advisor_frozen", random="random"),
     "(b) Methanol synthesis: 10 starts", (10, 100)),
]
handles = {}
for ax, d, keys, title, ylim in panels:
    n = len(d[keys["advisor"]]["curve"])
    ax.axvspan(0.5, 5.5, color="#f2f2f2", lw=0, zorder=0)
    ax.text(3.0, ylim[1] - 0.03 * (ylim[1] - ylim[0]), "5 shared\nfirst runs", ha="center", va="top", fontsize=6.3, color=INK2)
    for k in ("random", "frozen", "gp_ei", "rules", "advisor"):
        c = d[keys[k]]["curve"]
        h, = ax.plot(range(1, len(c) + 1), c, solid_capstyle="round", zorder=3 if k == "advisor" else 2, **STYLE[k])
        handles[k] = h
    end = d[keys["advisor"]]["curve"][-1]
    ax.annotate(f"{end:.0f}%", (n, end), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.8,
                color=INK, fontweight="bold")
    rule_end = d[keys["rules"]]["curve"][-1]
    ax.annotate(f"{rule_end:.0f}%", (n, rule_end), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.8, color=INK2)
    ax.set_xlim(0.5, n + 2.6)
    ax.set_ylim(*ylim)
    ax.set_xticks([1, 5, 10, 15, 20] if n == 20 else [1, 5, 10, 15])
    ax.set_xlabel("runs done")
    ax.set_title(title, loc="left", pad=3)
axs[0].set_ylabel("best yield found, % of best in table")

# (c) does it learn: error of its yield prediction on conditions it has not been given
ax = axs[2]
lo, lm = o["advisor_log"]["learning"], m["advisor_log"]["learning"]
ax.plot(lo["run"], lo["rmse_unseen"], color=INK, lw=1.3, marker="o", ms=2.8, mec="white", mew=0.5)
ax.plot(lm["run"], lm["rmse_unseen"], color=INK2, lw=1.3, ls=(0, (4, 1.5)), marker="s", ms=2.6, mec="white", mew=0.5)
ax.annotate(f"methane coupling\n{lo['rmse_unseen'][0]:.1f} $\\to$ {lo['rmse_unseen'][-1]:.1f}", (lo["run"][-1], lo["rmse_unseen"][-1]),
            xytext=(-2, 16), textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=INK)
ax.text(6.3, 1.2, f"methanol {lm['rmse_unseen'][0]:.1f} $\\to$ {lm['rmse_unseen'][-1]:.1f}", ha="left", va="center", fontsize=6.5, color=INK2)
ax.set_ylim(0, 17)
ax.set_xlim(5, 21)
ax.set_xticks([6, 10, 15, 20])
ax.set_xlabel("runs given to the model")
ax.set_ylabel("RMSE, unseen conditions (points)")
ax.set_title("(c) Error on unseen conditions (v5)", loc="left", pad=3)

order = ["advisor", "rules", "gp_ei", "frozen", "random"]
fig.legend([handles[k] for k in order], [LABEL[k] for k in order], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0),
           handlelength=2.4, columnspacing=1.0, borderaxespad=0.1)
fig.subplots_adjust(left=0.065, right=0.99, bottom=0.18, top=0.80, wspace=0.34)
fig.savefig(out)
fig.savefig(os.path.splitext(out)[0] + ".png", dpi=200)
print("wrote", out)
