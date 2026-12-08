"""Idea 6 (manual) - Step 7: List the options. Silhouette (Rousseeuw 1987) on 5 random samples of 10,000
customers (full silhouette needs all 80k x 80k distances), smallest group >= 5% of the pool.
Bands (Kaufman & Rousseeuw): > 0.7 strong, 0.5-0.7 reasonable, 0.25-0.5 weak, < 0.25 no real structure.
Output: outputs/steps4-10/options.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
X = pd.read_parquet(OUT / "features_prepared.parquet").values
L = pd.read_parquet(OUT / "kmeans_labels.parquet")
rng = np.random.default_rng(42)
S = [rng.choice(len(X), 10_000, replace=False) for _ in range(5)]
band = lambda s: "strong" if s > .7 else "reasonable" if s > .5 else "weak" if s > .25 else "no real structure"
rows = []
for col in L.columns:
    y = L[col].values
    vals = [silhouette_samples(X[s], y[s]) for s in S]
    sil = np.mean([v.mean() for v in vals])
    sizes = np.bincount(y)[1:]
    rows.append(dict(groups=int(col[1:]), silhouette=round(sil, 3), spread=round(np.std([v.mean() for v in vals]), 3),
                     band=band(sil), negative_silhouette_pct=round(100 * np.mean(np.concatenate(vals) < 0), 1),
                     smallest_group=sizes.min(), smallest_group_pct=round(100 * sizes.min() / len(y), 1),
                     kept=bool(sizes.min() / len(y) >= .05)))
o = pd.DataFrame(rows)
o.to_csv(OUT / "options.csv", index=False)
print(o.to_string(index=False))
