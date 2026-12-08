"""Idea 6 (manual) - figures for the report: options (silhouette + smallest group), stability per group."""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
TEXT, TEXT2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
K = int((OUT / "k_chosen.txt").read_text())


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.grid(axis="y", color=GRID, lw=0.6)


o = pd.read_csv(OUT / "options.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
for ax in (a1, a2):
    style(ax)
a1.axhspan(0, .25, color="#f5f7fa", zorder=0)
a1.plot(o.groups, o.silhouette, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2, zorder=3)
a1.text(2, .252, "below 0.25: no real structure", fontsize=8, color=TEXT2, va="bottom")
a1.set_ylim(.2, .33)
a1.set_title("Average silhouette", loc="left", color=TEXT, fontsize=11, fontweight="bold")
a1.set_xlabel("number of groups", color=TEXT)
cols = [BLUE if k else "#c9d6e8" for k in o.kept]
a2.bar(o.groups, o.smallest_group_pct, color=cols, width=.6)
a2.axhline(5, color=ORANGE, lw=1.5, ls="--")
a2.text(10.4, 5.3, "5% rule", color=TEXT2, fontsize=8, ha="right")
a2.set_title("Smallest group, % of pool (light = crossed off)", loc="left", color=TEXT, fontsize=11, fontweight="bold")
a2.set_xlabel("number of groups", color=TEXT)
for ax in (a1, a2):
    ax.set_xticks(o.groups)
fig.tight_layout()
fig.savefig(OUT / "fig_options.png", dpi=120, facecolor="white")
plt.close(fig)

s = pd.read_csv(OUT / "stability_groups.csv")
fig, ax = plt.subplots(figsize=(10, 3.8))
style(ax)
ax.axhspan(.75, 1.02, color="#ecfdf5", zorder=0)
ax.axhspan(.6, .75, color="#fffbeb", zorder=0)
ax.axhspan(0, .6, color="#fef2f2", zorder=0)
for k, d in s.groupby("k"):
    ax.scatter([k] * len(d), d.mean_jaccard, s=55, color=BLUE if k != K else ORANGE, edgecolor="white", lw=1.5, zorder=3)
ax.set_ylim(max(0, s.mean_jaccard.min() - .08), 1.02)
ax.set_xticks(sorted(s.k.unique()))
ax.set_xlabel("number of groups (one dot per group)", color=TEXT)
ax.set_ylabel("average Jaccard overlap", color=TEXT)
ax.set_title(f"Do the groups come back in 100 bootstrap samples? (chosen: {K} groups, orange)", loc="left",
             color=TEXT, fontsize=11, fontweight="bold")
fig.text(0.01, 0.01, "Green band: 0.75 or more = stable (Hennig 2007). Every group of every option is in it.", fontsize=8, color=TEXT2)
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig(OUT / "fig_stability.png", dpi=120, facecolor="white")
plt.close(fig)
print("figures written")
