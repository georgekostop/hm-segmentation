"""Step 7 (more scores) - Do other ways of counting groups agree on a number?

Besides the silhouette of Step 7, three common scores for the k-means options of Step 6, and one Bayesian method:
  elbow (inertia)        total squared distance to the centres; look for a bend where adding groups stops helping
  Calinski-Harabasz      spread between groups / spread within groups; higher is better
  Davies-Bouldin         how much each group overlaps its most similar group; lower is better
  Bayesian mixture       a Gaussian mixture that starts with 10 groups and, with a Dirichlet prior, empties the ones
                         the data do not need; the groups it keeps (weight >= 1%) are its count
Scores use a 20,000 sample (Calinski-Harabasz and Davies-Bouldin on the Step 6 labels; inertia is from Step 6).
Reads:  outputs/steps4-10/features_prepared.parquet, kmeans_labels.parquet, kmeans_runs.csv
Output: outputs/steps4-10/indices.csv, bayes_mixture.csv, fig_indices.png
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score
from sklearn.mixture import BayesianGaussianMixture

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
TEXT, TEXT2, GRID, AXIS, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230"
X = pd.read_parquet(OUT / "features_prepared.parquet")
L = pd.read_parquet(OUT / "kmeans_labels.parquet").loc[X.index]
runs = pd.read_csv(OUT / "kmeans_runs.csv").set_index("k")
opt = pd.read_csv(OUT / "options.csv").set_index("groups")
idx = np.random.default_rng(0).choice(len(X), 20_000, replace=False)
A = X.to_numpy()[idx]
rows = []
for k in range(2, 11):
    lab = L[f"k{k}"].to_numpy()[idx]
    rows.append(dict(groups=k, inertia=runs.loc[k, "inertia"], silhouette=opt.loc[k, "silhouette"],
                     calinski_harabasz=calinski_harabasz_score(A, lab), davies_bouldin=davies_bouldin_score(A, lab)))
ind = pd.DataFrame(rows)
# elbow: the k where the drop in inertia slows most. The second difference at row i measures the bend at row i-1.
d2 = ind.inertia.diff().diff().shift(-1)
ind["elbow"] = ind.groups == ind.groups[d2.idxmax()]
ind.round(4).to_csv(OUT / "indices.csv", index=False)
print(ind.round(3).to_string(index=False))

# Bayesian Gaussian mixture: how many groups does it keep?
bg = []
for seed in (1, 2, 3):
    m = BayesianGaussianMixture(n_components=10, weight_concentration_prior_type="dirichlet_process",
                                weight_concentration_prior=0.01, covariance_type="full", max_iter=500,
                                n_init=1, random_state=seed).fit(A)
    w = np.sort(m.weights_)[::-1]
    bg.append(dict(seed=seed, groups_kept=int((w >= .01).sum()), weights=" / ".join(f"{100 * x:.0f}%" for x in w if x >= .005)))
bg = pd.DataFrame(bg)
bg.to_csv(OUT / "bayes_mixture.csv", index=False)
print(bg.to_string(index=False))

# figure: four small panels, the best value of each marked
fig, axes = plt.subplots(2, 2, figsize=(9, 6.2))
axes = axes.flat
spec = [("inertia", "Elbow: total distance to centres", None), ("silhouette", "Silhouette (higher is better)", "max"),
        ("calinski_harabasz", "Calinski-Harabasz (higher)", "max"), ("davies_bouldin", "Davies-Bouldin (lower)", "min")]
for ax, (col, title, best) in zip(axes, spec):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.plot(ind.groups, ind[col], color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
    k_best = ind.groups[ind.elbow].iloc[0] if best is None else ind.groups[getattr(ind[col], "idx" + best)()]
    ax.scatter([k_best], [ind.set_index("groups").loc[k_best, col]], s=90, color=ORANGE, zorder=4, edgecolor="white")
    ax.axvline(9, color=AXIS, lw=1, ls="--")
    ax.set_xticks(ind.groups)
    ax.set_title(title, loc="left", fontsize=9.5, color=TEXT, fontweight="bold")
    ax.set_xlabel("number of groups", fontsize=8, color=TEXT2)
fig.text(.01, .01, "Orange: the number each score prefers. Dashed: the 9 groups chosen in Step 8.", fontsize=8, color=TEXT2)
fig.tight_layout(rect=[0, .03, 1, 1])
fig.savefig(OUT / "fig_indices.png", dpi=120, facecolor="white")
print("fig_indices.png written")
