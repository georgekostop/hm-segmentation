"""Idea 6 (manual) - Step 8a: Check the groups are real (bootstrap stability, Hennig 2007 / fpc::clusterboot).
For every option kept in Step 7: 100 times, draw 50,000 customers with replacement, run k-means (same k,
50 starts), and for each ORIGINAL group take the Jaccard overlap with its best-matching new group, measured on
the distinct customers drawn. Average per group. (50,000 instead of 79,889 per draw only to keep run time sane.)
Also writes every centre back in original units (undoing Step 5) so the options can be described.
Output: outputs/steps4-10/stability_groups.csv, stability_options.csv, centres_original_units.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
RS, B, STARTS, M = 42, 100, 50, 50_000
KEPT = pd.read_csv(OUT / "options.csv").query("kept").groups.tolist()
X = pd.read_parquet(OUT / "features_prepared.parquet")
A = X.to_numpy()
L = pd.read_parquet(OUT / "kmeans_labels.parquet").loc[X.index]
n = len(A)
rng = np.random.default_rng(RS)
T0 = time.time()
group_rows, option_rows = [], []
for k in KEPT:
    orig = L[f"k{k}"].to_numpy()
    jac = np.zeros((B, k))
    for b in range(B):
        idx = rng.integers(0, n, M)
        new = KMeans(k, n_init=STARTS, random_state=int(rng.integers(1e9))).fit_predict(A[idx])
        uniq, first = np.unique(idx, return_index=True)
        o, nw = orig[uniq], new[first]
        for g in range(1, k + 1):
            in_o = o == g
            jac[b, g - 1] = max((np.sum(in_o & (nw == h)) / np.sum(in_o | (nw == h))) for h in range(k))
    means = jac.mean(axis=0)
    for g in range(1, k + 1):
        group_rows.append(dict(k=k, group=g, size=int((orig == g).sum()), mean_jaccard=round(means[g - 1], 3),
                               dissolved_pct=round(100 * (jac[:, g - 1] < .5).mean(), 1)))
    option_rows.append(dict(groups=k, weakest_group_jaccard=round(means.min(), 3),
                            all_groups=" / ".join(f"{m:.2f}" for m in means), stable=bool(means.min() >= .75)))
    print(f"[{time.time() - T0:5.0f}s] k={k}: {option_rows[-1]['all_groups']}")
pd.DataFrame(group_rows).to_csv(OUT / "stability_groups.csv", index=False)
pd.DataFrame(option_rows).to_csv(OUT / "stability_options.csv", index=False)
