"""Check (Step 5) - Would another way of preparing the columns, or removing unusual customers, change the groups?

A. Scaling. Step 5 takes logs of the skewed columns and puts every column on 0 to 1 (min-max). Alternatives, each
   followed by k-means with 9 groups:
     z-score       logs, then (x - mean) / sd
     robust        logs, then (x - median) / interquartile range
     no logs       min-max on the raw columns
     ranks         every column replaced by its rank (quantile transform to 0-1)
B. Multivariate outliers. A customer can be ordinary in every column alone but unusual in the combination. On the
   8 prepared columns: Isolation Forest (1% most isolated) and robust Mahalanobis distance (minimum covariance
   determinant; 1% farthest). Who are they, which groups do they sit in, and do the groups change without them?
Every alternative is judged as in Step 8's check: target groups kept (Step 10's knock-outs), smallest group, how many
sale hunters or lapsing members get mixed into the target groups, agreement with today's target groups, and
stability (20 bootstrap draws of 30,000, 10 starts).
Reads:  outputs/steps4-10/features_form.parquet, features_prepared.parquet, kmeans_labels.parquet, k_chosen.txt
Output: outputs/steps4-10/check_scaling.csv, check_outliers.csv, check_outlier_profile.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import QuantileTransformer

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
K = int((OUT / "k_chosen.txt").read_text())
F = pd.read_parquet(OUT / "features_form.parquet")
XP = pd.read_parquet(OUT / "features_prepared.parquet").loc[F.index]
F = F[XP.columns]
OURS = pd.read_parquet(OUT / "kmeans_labels.parquet").loc[F.index, f"k{K}"].to_numpy()
TARGETS = pd.read_csv(OUT / "decisions.csv").query("decision == 'keep'").group.tolist()
wk, md, on = F.weeks_since_last.to_numpy(), F.markdown_share.to_numpy(), F.online_share.to_numpy()
warm, usual = wk <= 26, md < .5
S10 = np.random.default_rng(0).choice(len(F), 10_000, replace=False)


def goal(lab, keep=None):
    keep = np.ones(len(lab), bool) if keep is None else keep
    w, u, k_, m_, o_ = warm[keep], usual[keep], wk[keep], md[keep], on[keep]
    camp, inside, kept = np.zeros(len(lab), bool), np.zeros(len(lab), bool), 0
    for g in np.unique(lab):
        m = lab == g
        oo, so = (o_[m] == 1).mean(), (o_[m] == 0).mean()
        if np.median(k_[m]) <= 26 and (k_[m] <= 26).mean() >= .6 and m_[m].mean() < .5 and max(oo, so) >= .7:
            kept += 1
            inside |= m
            camp |= m & w & u & (o_ >= .5 if oo > so else o_ < .5)
    return kept, int(camp.sum()), round(100 * (inside & (~w | ~u)).sum() / max(inside.sum(), 1), 1)


def same_targets(lab, keep=None):
    ours = OURS if keep is None else OURS[keep]
    return round(np.mean([max(((ours == g) & (lab == h)).sum() / ((ours == g) | (lab == h)).sum() for h in np.unique(lab))
                          for g in TARGETS]), 3)


def stab(A, lab, B=20, M=30_000):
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


def judge(name, A, lab, keep=None):
    kept, camp, mixing = goal(lab, keep)
    s = np.arange(min(10_000, len(lab))) if keep is not None else S10
    r = dict(variant=name, customers=len(lab), silhouette=round(silhouette_score(A[s], lab[s]), 3),
             smallest_pct=round(100 * np.bincount(lab).min() / len(lab), 1), kept_groups=kept, campaign=camp,
             mixing_pct=mixing, same_targets_as_today=same_targets(lab, keep), stability=stab(A, lab))
    print(r)
    return r


# ------------------------------------------------------------------ A. scaling
logged = F.copy()
logged[["items", "days_before"]] = np.log1p(logged[["items", "days_before"]])
logged["avg_item_price"] = np.log(logged["avg_item_price"])
iqr = (logged.quantile(.75) - logged.quantile(.25)).replace(0, np.nan).fillna(logged.std())
variants = {
    "today: logs + 0-to-1 (min-max)": XP,
    "logs + z-score": (logged - logged.mean()) / logged.std(),
    "logs + robust (median, IQR)": (logged - logged.median()) / iqr,
    "no logs + 0-to-1 (min-max)": (F - F.min()) / (F.max() - F.min()),
    "ranks (quantile transform)": pd.DataFrame(QuantileTransformer(n_quantiles=1000, random_state=0).fit_transform(F),
                                               index=F.index, columns=F.columns),
}
rows = []
for name, Xv in variants.items():
    A = Xv.to_numpy()
    lab = OURS - 1 if name.startswith("today") else KMeans(K, n_init=20, random_state=42).fit_predict(A)
    rows.append(judge(name, A, lab))
pd.DataFrame(rows).to_csv(OUT / "check_scaling.csv", index=False)

# ------------------------------------------------------------------ B. multivariate outliers
A = XP.to_numpy()
iso = IsolationForest(n_estimators=300, contamination=.01, random_state=42).fit(A)
out_iso = iso.predict(A) == -1
mcd = MinCovDet(random_state=42).fit(A[np.random.default_rng(1).choice(len(A), 20_000, replace=False)])
d2 = mcd.mahalanobis(A)
out_mah = d2 > np.quantile(d2, .99)
print(f"outliers: isolation forest {out_iso.sum():,}, Mahalanobis {out_mah.sum():,}, both {(out_iso & out_mah).sum():,}")
prof = []
for name, m in [("all customers", np.ones(len(A), bool)), ("Isolation Forest outliers", out_iso),
                ("Mahalanobis outliers", out_mah)]:
    d = F[m]
    prof.append(dict(who=name, customers=int(m.sum()), pieces_median=d["items"].median(),
                     price_x_median=round(d.avg_item_price.median() / F.avg_item_price.median(), 2),
                     on_sale_pct=round(100 * d.markdown_share.mean()), online_pct=round(100 * d.online_share.mean()),
                     ladieswear_pct=round(100 * d.ladieswear_share.mean()), divided_pct=round(100 * d.divided_share.mean()),
                     weeks_median=round(d.weeks_since_last.median(), 1), days_before_median=d.days_before.median(),
                     in_target_groups_pct=round(100 * np.isin(OURS[m], TARGETS).mean())))
pd.DataFrame(prof).to_csv(OUT / "check_outlier_profile.csv", index=False)
print(pd.DataFrame(prof).to_string(index=False))
rows = [judge("today: all 79,889 customers", A, OURS - 1)]
for name, m in [("without the Isolation Forest 1%", out_iso), ("without the Mahalanobis 1%", out_mah)]:
    keep = ~m
    lab = KMeans(K, n_init=20, random_state=42).fit_predict(A[keep])
    r = judge(name, A[keep], lab, keep)
    r["same_groups_ARI"] = round(adjusted_rand_score(OURS[keep], lab), 3)
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "check_outliers.csv", index=False)
print("done")
