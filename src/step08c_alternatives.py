"""Step 8 (check) - Could fewer columns, or a dimension reduction, give better groups for the goal?

A. Every combination of the 8 forming columns (1 to 8 columns: 255), prepared as in Step 5, k-means with the
   chosen number of groups (K = 9) on all customers. For each:
     silhouette (10,000 sample), smallest group, and the goal written as the Step 10 knock-outs:
     kept groups, campaign customers, and MIXING = share of the kept groups' members who are sale hunters
     (>= half on sale) or lapsing (last bought > 26 weeks ago) - the people Step 1 says the targets must not be mixed
     with. For every combination that keeps >= 3 groups with the smallest >= 5%, also bootstrap stability
     (20 draws of 30,000, 10 starts; lighter than Step 8, so compare the numbers with each other).
B. Dimension reduction before k-means (K = 9): PCA (2-7 components), UMAP (2 and 5 dimensions), t-SNE (2 dimensions,
   on a 15,000 sample: t-SNE cannot place new customers and is slow). Silhouette both in the reduced space and in
   the original 8 columns (the reduced-space score can be inflated by the reduction itself), the goal as above,
   agreement with today's groups, and stability (PCA: bootstrap; UMAP and t-SNE: agreement between 3 runs).
Reads:  outputs/steps4-10/features_form.parquet, features_prepared.parquet, kmeans_labels.parquet, k_chosen.txt
Output: outputs/steps4-10/alternatives_columns.csv, alternatives_dr.csv
"""
import itertools
import sys
import time
import warnings

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
K = int((OUT / "k_chosen.txt").read_text())
T0 = time.time()
F = pd.read_parquet(OUT / "features_form.parquet")
XP = pd.read_parquet(OUT / "features_prepared.parquet").loc[F.index]
X = XP.to_numpy()
OURS = pd.read_parquet(OUT / "kmeans_labels.parquet").loc[F.index, f"k{K}"].to_numpy()
TARGETS = pd.read_csv(OUT / "decisions.csv").query("decision == 'keep'").group.tolist()
wk, md, on = F.weeks_since_last.to_numpy(), F.markdown_share.to_numpy(), F.online_share.to_numpy()
warm, usual = wk <= 26, md < .5
S10 = np.random.default_rng(0).choice(len(F), 10_000, replace=False)


def log(m):
    print(f"[{time.time() - T0:5.0f}s] {m}")


def goal(lab, idx=None):
    """Step 10 knock-outs as rules (they reproduce the main pipeline: groups 1, 2, 3 kept)."""
    idx = np.arange(len(lab)) if idx is None else idx
    w, u, k_, m_, o_ = warm[idx], usual[idx], wk[idx], md[idx], on[idx]
    camp, inside, kept = np.zeros(len(lab), bool), np.zeros(len(lab), bool), 0
    for g in np.unique(lab):
        m = lab == g
        oo, so = (o_[m] == 1).mean(), (o_[m] == 0).mean()
        if np.median(k_[m]) <= 26 and (k_[m] <= 26).mean() >= .6 and m_[m].mean() < .5 and max(oo, so) >= .7:
            kept += 1
            inside |= m
            camp |= m & w & u & (o_ >= .5 if oo > so else o_ < .5)
    mixing = 100 * (inside & (~w | ~u)).sum() / inside.sum() if inside.any() else np.nan
    return kept, int(camp.sum()), round(mixing, 1)


def same_targets(lab, idx=None):
    ours = OURS if idx is None else OURS[idx]
    return round(np.mean([max(((ours == g) & (lab == h)).sum() / ((ours == g) | (lab == h)).sum() for h in np.unique(lab))
                          for g in TARGETS]), 3)


def boot_stab(A, lab, B=20, M=30_000):
    r = np.random.default_rng(42)
    jac = np.zeros((B, K))
    for b in range(B):
        idx = r.integers(0, len(A), M)
        new = KMeans(K, n_init=10, random_state=int(r.integers(1e9))).fit_predict(A[idx])
        u, first = np.unique(idx, return_index=True)
        o, nw = lab[u], new[first]
        for g in range(K):
            jac[b, g] = max(np.sum((o == g) & (nw == h)) / np.sum((o == g) | (nw == h)) for h in range(K))
    return round(jac.mean(0).min(), 3)


# ------------------------------------------------------------------ A. every combination of columns
COLS = list(XP.columns)
rows = []
for n in range(1, len(COLS) + 1):
    for combo in itertools.combinations(COLS, n):
        A = XP[list(combo)].to_numpy()
        # today's 8 columns: use the real Step 6 groups (50 starts), so the numbers match the rest of the report
        lab = OURS - 1 if n == len(COLS) else KMeans(K, n_init=10, random_state=42).fit_predict(A)
        kept, camp, mixing = goal(lab)
        rows.append(dict(n_columns=n, columns=" + ".join(combo), silhouette=round(silhouette_score(A[S10], lab[S10]), 3),
                         smallest_pct=round(100 * np.bincount(lab).min() / len(lab), 1), kept_groups=kept,
                         campaign=camp, mixing_pct=mixing, same_targets_as_today=same_targets(lab), stability=np.nan))
    log(f"{n} columns done")
res = pd.DataFrame(rows)
for i in res.index[(res.kept_groups >= 3) & (res.smallest_pct >= 5)]:
    A = XP[res.at[i, "columns"].split(" + ")].to_numpy()
    lab = OURS - 1 if res.at[i, "n_columns"] == len(COLS) else KMeans(K, n_init=10, random_state=42).fit_predict(A)
    res.at[i, "stability"] = boot_stab(A, lab)
res["passes_all"] = (res.kept_groups >= 3) & (res.smallest_pct >= 5) & (res.stability >= .75)
res.to_csv(OUT / "alternatives_columns.csv", index=False)
log(f"combinations: {len(res)}, stability measured for {res.stability.notna().sum()}, passing all checks: {res.passes_all.sum()}")


# ------------------------------------------------------------------ B. dimension reduction
def dr_row(name, Z, lab, idx=None, stability=np.nan, how=""):
    Xo = X if idx is None else X[idx]
    s = S10 if idx is None else np.arange(min(10_000, len(lab)))
    kept, camp, mixing = goal(lab, idx)
    r = dict(method=name, silhouette_reduced=round(silhouette_score(Z[s], lab[s]), 3),
             silhouette_original=round(silhouette_score(Xo[s], lab[s]), 3),
             smallest_pct=round(100 * np.bincount(lab).min() / len(lab), 1), kept_groups=kept, mixing_pct=mixing,
             same_targets_as_today=same_targets(lab, idx), stability=stability, stability_measure=how)
    log(str(r))
    return r


dr = []
lab = OURS - 1                         # today's groups, as found in Step 6
dr.append(dr_row("none: the 8 prepared columns (today)", X, lab, stability=boot_stab(X, lab), how="bootstrap"))
ev = PCA(random_state=42).fit(X).explained_variance_ratio_
for n in range(2, 8):
    Z = PCA(n, random_state=42).fit_transform(X)
    lab = KMeans(K, n_init=20, random_state=42).fit_predict(Z)
    dr.append(dr_row(f"PCA, {n} components ({100 * ev[:n].sum():.0f}% of the variance)", Z, lab,
                     stability=boot_stab(Z, lab), how="bootstrap"))
import umap  # noqa: E402  (slow import, only needed here)

for dims in (2, 5):
    labs, Zs = [], []
    for seed in (1, 2, 3):
        Z = umap.UMAP(n_components=dims, n_neighbors=30, min_dist=0.0, random_state=seed).fit_transform(X)
        labs.append(KMeans(K, n_init=20, random_state=42).fit_predict(Z))
        Zs.append(Z)
    agree = round(np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)]), 3)
    dr.append(dr_row(f"UMAP, {dims} dimensions", Zs[0], labs[0], stability=agree, how="agreement between 3 runs (ARI)"))
idx = np.random.default_rng(1).choice(len(F), 15_000, replace=False)
labs, Zs = [], []
for seed in (1, 2, 3):
    Z = TSNE(2, perplexity=50, init="pca", random_state=seed).fit_transform(X[idx])
    labs.append(KMeans(K, n_init=20, random_state=42).fit_predict(Z))
    Zs.append(Z)
agree = round(np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)]), 3)
dr.append(dr_row("t-SNE, 2 dimensions (15,000 customers)", Zs[0], labs[0], idx=idx, stability=agree,
                 how="agreement between 3 runs (ARI)"))
pd.DataFrame(dr).to_csv(OUT / "alternatives_dr.csv", index=False)
log("done")
