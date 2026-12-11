"""Idea 6 (manual) - Step 6: Find the groups. k-means for k = 2..10, 50 random starts each, best kept.
Groups numbered by size (1 = largest). Output: outputs/steps4-10/kmeans_labels.parquet, kmeans_centres.csv, kmeans_runs.csv
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT = Path(os.environ.get("HM_OUTPUTS", Path(__file__).resolve().parents[1] / "outputs")) / "steps4-10"
X = pd.read_parquet(OUT / "features_prepared.parquet")
labels, cents, runs = {}, [], []
for k in range(2, 11):
    t0 = time.time()
    km = KMeans(k, n_init=50, random_state=42).fit(X.values)
    order = np.argsort(-np.bincount(km.labels_))
    remap = np.empty(k, int); remap[order] = np.arange(1, k + 1)
    labels[f"k{k}"] = remap[km.labels_]
    sizes = np.bincount(labels[f"k{k}"])[1:]
    for g in range(1, k + 1):
        cents.append({"k": k, "group": g, "customers": sizes[g - 1], **dict(zip(X.columns, km.cluster_centers_[order[g - 1]]))})
    runs.append(dict(k=k, inertia=km.inertia_, smallest_group_pct=round(100 * sizes.min() / len(X), 1),
                     group_sizes=" / ".join(f"{s:,}" for s in sizes)))
    print(f"k={k:2d} {time.time() - t0:5.1f}s  sizes {runs[-1]['group_sizes']}")
pd.DataFrame(labels, index=X.index).to_parquet(OUT / "kmeans_labels.parquet")
pd.DataFrame(cents).to_csv(OUT / "kmeans_centres.csv", index=False)
pd.DataFrame(runs).to_csv(OUT / "kmeans_runs.csv", index=False)
