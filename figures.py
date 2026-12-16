"""Figures for the paper, drawn from the saved test results."""
import json, sys; sys.path.insert(0, "code")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from collections import defaultdict
from checks import ci, ind
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
B, O, INK, G = "#2a78d6", "#eb6834", "#222222", "#d9d9d9"
R = json.load(open("outputs/main/test.json"))
def cov(tag, rate, m):
    by = defaultdict(list); [by[r["review"]].append(r["covered"]) for r in R if r["tag"] == tag and r["rate"] == rate and r["method"] == m]
    a = [x for v in by.values() for x in v]; c = ci(lambda L: np.mean(L), by); return np.mean(a), c
rows = [("Health to newer health", "1 older->newer health"), ("Health to social science", "2 health->social"), ("Health to software", "2 health->software"), ("Health to newer environment", "3 health->newer environment"), ("Environment to newer environment", "3 same field->newer environment")]
f, ax = plt.subplots(1, 2, figsize=(6.3, 2.05), sharey=True)
for a, (rate, t) in zip(ax, (("TPR", "Catching wrong answers (TPR)"), ("TNR", "Approving right answers (TNR)"))):
    a.axvline(90, color="#777777", lw=1, ls=(0, (4, 3)), zorder=0)
    for y, (_, tag) in enumerate(rows):
        for m, c, d, k in (("pooled", O, -.16, "s"), ("certifier+flags", B, .16, "o")):
            v, (lo, hi) = cov(tag, rate, m); a.plot([100 * lo, 100 * hi], [y - d] * 2, color=c, lw=1.6, solid_capstyle="round"); a.plot(100 * v, y - d, k, color=c, ms=5, mec="white", mew=.7, label={"pooled": "Average of past reviews", "certifier+flags": "Certifier with flag counts"}[m] if y == 0 else None)
    a.set_title(t, fontsize=8.5, color=INK); a.set_xlim(20, 103); a.set_xticks([25, 50, 75, 90, 100]); a.set_xlabel("New reviews' rates inside the 90% range (%)"); a.grid(axis="x", color=G, lw=.5); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_yticks(range(len(rows)), [r[0] for r in rows]); ax[0].invert_yaxis()
h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.55, -.09)); f.tight_layout(w_pad=1.5); f.savefig("paper/figs/coverage.pdf", bbox_inches="tight"); f.savefig("paper/figs/coverage.png", dpi=220, bbox_inches="tight")
f, ax = plt.subplots(1, 2, figsize=(3.1, 1.9), sharey=True)
for a, (s, t) in zip(ax, (("health_bank", "Older reviews"), ("health_test", "Newer reviews"))):
    p = ind.stat(ind.gather([s])); x = [0, 1]
    for v, c, k, n, dy in (((p[0], p[2]), O, "s", "Haiku reviews", 5), ((p[1], p[3]), B, "o", "Sonnet reviews", -11)):
        a.plot(x, [100 * q for q in v], "-" + k, color=c, lw=1.8, ms=5, mec="white", mew=.7, label=n)
        for i, q in zip(x, v): a.annotate(f"{100*q:.0f}", (i, 100 * q), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7, color=INK)
    a.set_xticks(x, [f"Only Haiku\npicked it", f"Only Sonnet\npicked it"]); a.set_xlim(-.45, 1.45); a.set_ylim(0, 100); a.set_title(t, fontsize=8.5); a.grid(axis="y", color=G, lw=.5); a.set_axisbelow(True); a.tick_params(length=0, labelsize=6.8)
ax[0].set_ylabel("Wrong answers caught (%)"); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.55, -.1), fontsize=7.5); f.tight_layout(w_pad=1); f.savefig("paper/figs/independence.pdf", bbox_inches="tight"); f.savefig("paper/figs/independence.png", dpi=260, bbox_inches="tight")
