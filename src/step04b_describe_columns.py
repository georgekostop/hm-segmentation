"""Step 4 (first part) - Descriptive statistics of the 13 candidate columns, before choosing which form the groups.

For each column, over the 79,889 customers kept in Step 3: missing values, share of zeros, mean, standard deviation,
min, quartiles, 99th percentile and max. Plus one histogram per column and the Spearman correlation of every pair.
The zeros and the "most common value" feed rule 4; the correlations feed rule 3 (Step 4, next script).
Reads:  outputs/steps1-3/candidates.parquet
Output: outputs/steps4-10/describe_columns.csv, fig_histograms.png, fig_correlations.png
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "steps4-10"
OUT.mkdir(parents=True, exist_ok=True)
TEXT, TEXT2, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
c = pd.read_parquet(ROOT / "outputs" / "steps1-3" / "candidates.parquet")
ORDER = ["purchase_days", "items", "avg_item_price", "markdown_share", "online_share", "ladieswear_share",
         "divided_share", "menswear_share", "children_share", "n_product_groups", "weeks_since_last", "days_before", "age"]
c = c[ORDER]

# ---- table
q = c.quantile([.25, .5, .75, .99])
d = pd.DataFrame({"missing": c.isna().sum(), "zero_pct": (100 * (c == 0).mean()).round(1), "mean": c.mean(), "sd": c.std(),
                  "min": c.min(), "p25": q.loc[.25], "median": q.loc[.5], "p75": q.loc[.75], "p99": q.loc[.99], "max": c.max(),
                  "skew": c.skew()})
d.index.name = "column"
d.to_csv(OUT / "describe_columns.csv")
pd.set_option("display.width", 200)
print(d.round(3).to_string())


# ---- histograms: one per column, same blue, x cut at the 99th percentile so a few extreme values do not flatten it
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=TEXT2, labelsize=7)
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)


fig, axes = plt.subplots(4, 4, figsize=(10, 8.6))
for ax, col in zip(axes.flat, ORDER):
    style(ax)
    v = c[col].dropna()
    hi = v.quantile(.99)
    discrete = v.nunique() <= 25 and (v == v.round()).all()
    if discrete:
        vals = v[v <= hi].value_counts().sort_index()
        ax.bar(vals.index, 100 * vals / len(v), color=BLUE, width=.8)
        ax.set_xticks(vals.index[:: max(1, len(vals) // 8)].astype(int))
    else:
        ax.hist(v.clip(upper=hi), bins=30, color=BLUE, weights=np.full(len(v), 100 / len(v)), edgecolor="white", lw=.6)
    ax.axvline(v.median(), color=TEXT, lw=1, ls="--")
    ax.set_title(col, loc="left", fontsize=9, color=TEXT, fontweight="bold")
    ax.text(.98, .95, f"median {v.median():.3g}\nzeros {100 * (v == 0).mean():.0f}%", transform=ax.transAxes,
            ha="right", va="top", fontsize=7, color=TEXT2, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
for ax in list(axes.flat)[len(ORDER):]:
    ax.axis("off")
fig.text(.01, .5, "% of customers", rotation=90, va="center", color=TEXT2, fontsize=9)
fig.text(.99, .01, "79,889 customers. Dashed line: median. The x-axis stops at the 99th percentile (larger values are "
                   "counted in the last bar).", ha="right", fontsize=8, color=TEXT2)
fig.tight_layout(rect=[.02, .03, 1, 1])
fig.savefig(OUT / "fig_histograms.png", dpi=110, facecolor="white")
plt.close(fig)

# ---- Spearman correlations: diverging blue (negative) - gray (none) - red (positive)
r = c.corr(method="spearman")
cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#b8282a"])
fig, ax = plt.subplots(figsize=(8.6, 7.4))
m = r.to_numpy().copy()
np.fill_diagonal(m, np.nan)          # a column with itself is always 1: leave it blank
cmap.set_bad("white")
im = ax.imshow(m, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(ORDER)), ORDER, rotation=45, ha="right", fontsize=8, color=TEXT)
ax.set_yticks(range(len(ORDER)), ORDER, fontsize=8, color=TEXT)
for i in range(len(ORDER)):
    for j in range(len(ORDER)):
        if i != j:
            val = r.iat[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color="white" if abs(val) > .55 else TEXT)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.02)
cb.ax.tick_params(labelsize=7, colors=TEXT2)
cb.outline.set_visible(False)
ax.set_title("Spearman correlation between the candidate columns (rule 3: copies would be above 0.9)",
             loc="left", fontsize=10, color=TEXT)
fig.tight_layout()
fig.savefig(OUT / "fig_correlations.png", dpi=110, facecolor="white")
plt.close(fig)
print("figures written")
