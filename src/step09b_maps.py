"""Step 9 (pictures) - Maps of the groups: PCA, UMAP and t-SNE, used ONLY to look at the groups, not to make them.

The groups live in 8 dimensions (the prepared columns of Step 5). Each method draws them on a flat page in a
different way:
  PCA    keeps the two directions with the most spread; distances stay honest, but groups overlap.
  UMAP   keeps who is near whom; clouds look separate, but distances between clouds mean little.
  t-SNE  like UMAP, even more so; it also cannot place new customers.
The same 15,000 customers (random) are drawn on all three maps. The three target groups (Step 10) get the first
three colours of the palette; the six other groups are gray.
Reads:  outputs/steps4-10/features_prepared.parquet, segments.csv, decisions.csv, names.csv
Output: outputs/steps4-10/fig_maps.png
"""
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
TEXT, TEXT2, OTHER = "#191919", "#666666", "#cfcfcf"
SLOTS = ["#257de0", "#f47230", "#00b894"]          # categorical slots 1-3: the only three that pass all-pairs
X = pd.read_parquet(OUT / "features_prepared.parquet")
seg = pd.read_csv(OUT / "segments.csv", index_col=0).loc[X.index]
targets = pd.read_csv(OUT / "decisions.csv").query("decision == 'keep'").group.tolist()
names = pd.read_csv(OUT / "names.csv", index_col=0).name
idx = np.random.default_rng(7).choice(len(X), 15_000, replace=False)
A, g = X.to_numpy(), seg.group.to_numpy()
pca = PCA(2, random_state=42).fit(A)
maps = {f"PCA ({100 * pca.explained_variance_ratio_.sum():.0f}% of the spread)": pca.transform(A[idx])}
import umap  # noqa: E402  (slow import)

maps["UMAP"] = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=42).fit_transform(A[idx])
maps["t-SNE"] = TSNE(2, perplexity=50, init="pca", random_state=42).fit_transform(A[idx])

fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.7))
gs = g[idx]
for ax, (title, Z) in zip(axes, maps.items()):
    other = ~np.isin(gs, targets)
    ax.scatter(Z[other, 0], Z[other, 1], s=2, color=OTHER, alpha=.5, lw=0, rasterized=True)
    for col, t in zip(SLOTS, targets):
        m = gs == t
        ax.scatter(Z[m, 0], Z[m, 1], s=2, color=col, alpha=.6, lw=0, rasterized=True)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#e7e7e7")
handles = [plt.Line2D([], [], marker="o", ls="", color=col, ms=7, label=f"{t}. {names[t]}") for col, t in zip(SLOTS, targets)]
handles.append(plt.Line2D([], [], marker="o", ls="", color=OTHER, ms=7, label="the six groups that are not targets"))
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=TEXT)
fig.text(.5, .14, "15,000 random customers. The axes have no units: each method squeezes 8 columns into 2 in its own way.",
         ha="center", fontsize=8, color=TEXT2)
fig.tight_layout(rect=[0, .18, 1, 1])
fig.savefig(OUT / "fig_maps.png", dpi=110, facecolor="white")
print("fig_maps.png written")
