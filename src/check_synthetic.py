"""Idea 6 (manual) - Check with synthetic data (methods of the IBM telco tutorial, index.html).

Question: are the groups real patterns of how customers combine their habits, or just slices of single columns?
And does the method (Steps 5-6: log, 0-1 scale, k-means with the chosen K) find groups when we know they are there?

Like the tutorial:
  * the forming columns are put into 4 bands each, so every field has a few answers;
  * every method learns from the same random 80% of customers (training); 20% are held out;
  * four methods make as many synthetic customers as there are training customers:
      1. one field at a time   (draw every field from all training customers; no links survive)
      2. cross-tabs            (each field looks back at ONE earlier field: the one with the largest Cramer's V, if >= 0.1)
      3. CART                  (Gini questions about earlier fields; max 3 questions, >= 20 per branch, >= 80 to ask, gain >= 0.005)
      4. TVAE                  (variational autoencoder: 8 numbers, one hidden layer of 64, 80 passes, batch 256)
  * fidelity: are single fields right, are pairs right (Cramer's V), how many impossible customers
    (a pair of answers that no training customer has, e.g. 100% Ladieswear and some Divided).

Then, new for this project:
  A. Segmentation on synthetic data: each synthetic set is turned back into numbers (each band value is a real value
     drawn from training customers in that band), prepared exactly as Step 5 and grouped with k-means with the chosen K.
     Its centres are used to place the REAL customers; agreement with the real groups = adjusted Rand
     index (ARI) and, per real group, the best Jaccard overlap. Method 1 is the null: it keeps every column but no
     links. If method 1 gave the same groups, our groups would be nothing more than single-column slices.
  B. Known answer: the group is drawn FIRST, then the fields (a) independently within the group, or (b) with CART
     that may also ask about the group. We know every synthetic customer's true group, so we can check that
     k-means with the chosen K finds it.
  C. Better generators, tuned fairly (the null stays exactly as it is, because it is the yardstick):
      * 5. CART and 6. a tuned TVAE (two hidden layers of 256, 16 numbers, 300 passes, KL warm-up, batch 512) on FINER
        bands (shares: 0, four quarters, 100%; amounts: up to 8 equal-count bands), so less detail is lost;
      * 7. sequential CART, synthpop style, on the real values: each column is a regression tree on the earlier
        columns (>= 20 customers per leaf) and the new value is a real training value from the same leaf;
      * copy check: what share of synthetic customers is an exact copy of a training customer, compared with real
        held-out customers (who were never seen), and the median distance to the closest training customer.
  D. Known answer, other methods: Gaussian mixture and latent class analysis, both started from the k-means answer,
     next to k-means. Latent class analysis assumes the fields are independent inside a group, which is exactly
     recipe (a), so a win there is circular; recipe (b) is the fair test.
Each run is repeated for 3 seeds (like pressing "Draw again" in the tutorial).
Output: outputs/steps4-10/synth_*.csv
"""
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeRegressor

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
K, SEEDS = int((OUT / "k_chosen.txt").read_text()), [7, 11, 23]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:5.0f}s] {msg}")


# ---------------------------------------------------------------- data, bands, split
F = pd.read_parquet(OUT / "features_form.parquet").round(12)  # drop 1e-17 noise from parallel sums: same result every run
REAL_LAB = pd.read_parquet(OUT / "kmeans_labels.parquet").loc[F.index, f"k{K}"].to_numpy()
ORDER = ["weeks_since_last", "online_share", "items", "days_before", "avg_item_price",
         "markdown_share", "ladieswear_share", "divided_share"]
ORDER = [c for c in ORDER if c in F.columns]   # two-stage: only the 5 message columns form the groups
F = F[ORDER]
q = F.avg_item_price.quantile([.25, .5, .75]).to_numpy()
SHARE = ["0%", "1-49%", "50-99%", "100%"]
BANDS = {
    "weeks_since_last": (lambda v: np.digitize(v, [8.0001, 26.0001, 39.0001]), ["0-8 wk", "9-26 wk", "27-39 wk", "40+ wk"]),
    "online_share": (None, SHARE),
    "items": (lambda v: np.digitize(v, [2.5, 4.5, 8.5]), ["1-2", "3-4", "5-8", "9+"]),
    "days_before": (lambda v: np.digitize(v, [1.5, 2.5, 4.5]), ["1 day", "2 days", "3-4 days", "5+ days"]),
    "avg_item_price": (lambda v: np.digitize(v, q), ["cheapest 25%", "2nd 25%", "3rd 25%", "dearest 25%"]),
    "markdown_share": (None, SHARE), "ladieswear_share": (None, SHARE), "divided_share": (None, SHARE),
}


def share_band(v):
    return np.where(v <= 1e-9, 0, np.where(v < .5 - 1e-9, 1, np.where(v < 1 - 1e-9, 2, 3)))


def to_bands(df):
    return np.column_stack([(BANDS[c][0] or share_band)(df[c].to_numpy()) for c in ORDER]).astype(np.int8)


ALL_B = to_bands(F)
NLEV = [len(BANDS[c][1]) for c in ORDER]
rng0 = np.random.default_rng(20241124)
perm = rng0.permutation(len(F))
n_tr = int(len(F) * .8)
TR, HO = perm[:n_tr], perm[n_tr:]
TRB, HOB = ALL_B[TR], ALL_B[HO]
TRV = F.to_numpy()[TR]
log(f"{len(F):,} customers: {n_tr:,} training, {len(HO):,} held out; bands per field {NLEV}")

# value pools: to turn a band back into a number, draw a real training value from that band
POOLS = [[TRV[TRB[:, j] == b, j] for b in range(NLEV[j])] for j in range(len(ORDER))]


def unband(B, rng):
    out = np.empty(B.shape, float)
    for j in range(B.shape[1]):
        for b in range(NLEV[j]):
            m = B[:, j] == b
            if m.any():
                out[m, j] = rng.choice(POOLS[j][b], m.sum())
    return pd.DataFrame(out, columns=ORDER)


# Step 5 preparation, with the REAL data's min and max so all sets are on one scale
LOG1P, LOGC = [c for c in ["items", "days_before"] if c in ORDER], ["avg_item_price"]


def prep(df):
    x = df[ORDER].copy()
    x[LOG1P] = np.log1p(x[LOG1P])
    x[LOGC] = np.log(x[LOGC])
    return x


PR = prep(F)
MN, MX = PR.min(), PR.max()
COLS6 = pd.read_parquet(OUT / "features_prepared.parquet").columns.tolist()  # Step 5/6 column order


def scale(df):
    return ((prep(df) - MN) / (MX - MN)).clip(0, 1)[COLS6].to_numpy()


REAL_X = scale(F)


# ---------------------------------------------------------------- helpers
def sample_dist(dist, n, rng):
    p = np.asarray(dist, float)
    return rng.choice(len(p), n, p=p / p.sum())


def counts(col, nlev):
    return np.bincount(col, minlength=nlev)


def gini(c):
    n = c.sum()
    return 1 - ((c / n) ** 2).sum() if n else 0


def cramers_v(a, b, na, nb):
    t = np.zeros((na, nb))
    np.add.at(t, (a, b), 1)
    t = t[t.sum(1) > 0][:, t.sum(0) > 0]
    if min(t.shape) < 2:
        return 0.0
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    chi2 = ((t - e) ** 2 / e).sum()
    return float(np.sqrt(chi2 / t.sum() / (min(t.shape) - 1)))


def vmatrix(B):
    return {(i, j): cramers_v(B[:, i], B[:, j], NLEV[i], NLEV[j]) for i, j in combinations(range(B.shape[1]), 2)}


# ---------------------------------------------------------------- method 1: one field at a time
MARG = [counts(TRB[:, j], NLEV[j]) for j in range(len(ORDER))]


def m_independent(n, rng):
    return np.column_stack([sample_dist(MARG[j], n, rng) for j in range(len(ORDER))]).astype(np.int8)


# ---------------------------------------------------------------- method 2: cross-tabs (one parent each)
V_TR = vmatrix(TRB)
PARENT, plan_rows = {}, []
for j in range(len(ORDER)):
    best = max(((V_TR[(i, j)], i) for i in range(j)), default=(0, None))
    PARENT[j] = best[1] if best[0] >= .1 else None
    plan_rows.append(dict(field=ORDER[j], looks_back_at=ORDER[PARENT[j]] if PARENT[j] is not None else "nothing",
                          cramers_v=round(best[0], 3)))
pd.DataFrame(plan_rows).to_csv(OUT / "synth_xtab_plan.csv", index=False)
log("cross-tab plan: " + "; ".join(f"{r['field']} <- {r['looks_back_at']} ({r['cramers_v']})" for r in plan_rows))
XT = {}
for j, p in PARENT.items():
    if p is not None:
        t = np.zeros((NLEV[p], NLEV[j]))
        np.add.at(t, (TRB[:, p], TRB[:, j]), 1)
        XT[j] = t


def m_xtab(n, rng):
    out = np.zeros((n, len(ORDER)), np.int8)
    for j in range(len(ORDER)):
        p = PARENT[j]
        if p is None:
            out[:, j] = sample_dist(MARG[j], n, rng)
            continue
        for v in range(NLEV[p]):
            m = out[:, p] == v
            if m.any():
                d = XT[j][v] if XT[j][v].sum() else MARG[j]  # empty hat -> all training customers
                out[m, j] = sample_dist(d, m.sum(), rng)
    return out


# ---------------------------------------------------------------- method 3: CART (multiway Gini trees)
def build(B, target, preds, depth, nlev_t):
    c = counts(B[:, target], nlev_t)
    node = {"dist": c, "leaf": True}
    if depth >= 3 or len(B) < 80 or (c > 0).sum() <= 1:
        return node
    parent, best = gini(c), None
    for f in preds:
        vals = np.unique(B[:, f])
        if len(vals) < 2:
            continue
        parts = {v: B[B[:, f] == v] for v in vals}
        if min(len(g) for g in parts.values()) < 20:
            continue
        gain = parent - sum(len(g) / len(B) * gini(counts(g[:, target], nlev_t)) for g in parts.values())
        if best is None or gain > best[0]:
            best = (gain, f, parts)
    if best is None or best[0] < .005:
        return node
    node.update(leaf=False, split=best[1],
                kids={v: build(g, target, preds, depth + 1, nlev_t) for v, g in best[2].items()})
    return node


def fit_cart(B, nlev):
    return [build(B, t, list(range(t)), 0, nlev[t]) for t in range(B.shape[1])]


def walk_sample(node, out, idx, target, rng):
    if node["leaf"]:
        out[idx, target] = sample_dist(node["dist"], len(idx), rng)
        return
    vals = out[idx, node["split"]]
    rest = np.ones(len(idx), bool)
    for v, kid in node["kids"].items():
        m = vals == v
        rest &= ~m
        if m.any():
            walk_sample(kid, out, idx[m], target, rng)
    if rest.any():  # no training customer had that answer: stay at this group
        out[idx[rest], target] = sample_dist(node["dist"], rest.sum(), rng)


def sample_trees(trees, n, width, rng, fixed=None):
    out = np.zeros((n, width), np.int8)
    start = 0
    if fixed is not None:
        out[:, 0] = fixed
        start = 1
    for t in range(start, width):
        walk_sample(trees[t], out, np.arange(n), t, rng)
    return out


TREES = fit_cart(TRB, NLEV)
log("CART trees: " + ", ".join(f"{ORDER[t]} " + ("no question" if TREES[t]["leaf"] else f"first asks {ORDER[TREES[t]['split']]}")
                                for t in range(len(ORDER))))


def m_cart(n, rng):
    return sample_trees(TREES, n, len(ORDER), rng)


# ---------------------------------------------------------------- method 4: TVAE
OFF = np.cumsum([0] + NLEV)


def onehot(B):
    x = np.zeros((len(B), OFF[-1]), np.float32)
    for j in range(B.shape[1]):
        x[np.arange(len(B)), OFF[j] + B[:, j]] = 1
    return x


class VAE(torch.nn.Module):
    def __init__(s, d, h=64, z=8):
        super().__init__()
        s.enc = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU())
        s.mu, s.lv = torch.nn.Linear(h, z), torch.nn.Linear(h, z)
        s.dec = torch.nn.Sequential(torch.nn.Linear(z, h), torch.nn.ReLU(), torch.nn.Linear(h, d))

    def forward(s, x):
        hh = s.enc(x)
        mu, lv = s.mu(hh), s.lv(hh)
        z = mu + torch.randn_like(mu) * torch.exp(.5 * lv)
        return s.dec(z), mu, lv


torch.manual_seed(0)
torch.set_num_threads(1)                 # one thread + deterministic kernels: the same network on every run
torch.use_deterministic_algorithms(True)
vae = VAE(OFF[-1])
opt = torch.optim.Adam(vae.parameters(), 1e-3)
X1 = torch.tensor(onehot(TRB))
Y1 = torch.tensor(TRB.astype(np.int64))
for ep in range(80):
    order = torch.randperm(len(X1))
    tot = 0.0
    for b in range(0, len(X1), 256):
        ix = order[b:b + 256]
        logits, mu, lv = vae(X1[ix])
        rec = sum(torch.nn.functional.cross_entropy(logits[:, OFF[j]:OFF[j + 1]], Y1[ix, j], reduction="sum")
                  for j in range(len(ORDER)))
        kl = -.5 * torch.sum(1 + lv - mu ** 2 - lv.exp())
        loss = (rec + kl) / len(ix)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item() * len(ix)
    if ep in (0, 39, 79):
        log(f"TVAE pass {ep + 1}: loss per customer {tot / len(X1):.3f}")


def m_tvae(n, rng):
    g = torch.Generator().manual_seed(int(rng.integers(1e9)))
    with torch.no_grad():
        logits = vae.dec(torch.randn(n, 8, generator=g)).numpy()
    out = np.zeros((n, len(ORDER)), np.int8)
    for j in range(len(ORDER)):
        lg = logits[:, OFF[j]:OFF[j + 1]]
        p = np.exp(lg - lg.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        u = rng.random((n, 1))
        out[:, j] = np.minimum((p.cumsum(1) < u).sum(1), NLEV[j] - 1)  # each field drawn from its own chances
    return out


# ---------------------------------------------------------------- C. finer bands: CART and a tuned TVAE
SHARES = [c for c in ORDER if c.endswith("_share")]


def fine_band(c, v):
    if c in SHARES:   # 0, four quarters, 100%
        return np.where(v <= 1e-9, 0, np.where(v >= 1 - 1e-9, 5, 1 + np.minimum((v / .25).astype(int), 3)))
    return np.digitize(v, np.unique(np.quantile(TRV[:, ORDER.index(c)], np.arange(1, 8) / 8)) + 1e-9)


FINE_B = np.column_stack([fine_band(c, F[c].to_numpy()) for c in ORDER]).astype(np.int8)
NLEV_F = [int(FINE_B[:, j].max()) + 1 for j in range(len(ORDER))]
TRBF = FINE_B[TR]
POOLS_F = [[TRV[TRBF[:, j] == b, j] for b in range(NLEV_F[j])] for j in range(len(ORDER))]
OFF_F = np.cumsum([0] + NLEV_F)
log(f"fine bands per field {NLEV_F}")


def unband_fine(B, rng):
    out = np.empty(B.shape, float)
    for j in range(B.shape[1]):
        for b in range(NLEV_F[j]):
            m = B[:, j] == b
            if m.any():
                pool = POOLS_F[j][b]
                out[m, j] = rng.choice(pool if len(pool) else TRV[:, j], m.sum())
    return pd.DataFrame(out, columns=ORDER)


TREES_F = fit_cart(TRBF, NLEV_F)


def m_cart_fine(n, rng):
    return unband_fine(sample_trees(TREES_F, n, len(ORDER), rng), rng)


class VAE2(torch.nn.Module):
    def __init__(s, d, h=256, z=16):
        super().__init__()
        s.enc = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Linear(h, h), torch.nn.ReLU())
        s.mu, s.lv = torch.nn.Linear(h, z), torch.nn.Linear(h, z)
        s.dec = torch.nn.Sequential(torch.nn.Linear(z, h), torch.nn.ReLU(), torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Linear(h, d))

    def forward(s, x):
        hh = s.enc(x)
        mu, lv = s.mu(hh), s.lv(hh)
        return s.dec(mu + torch.randn_like(mu) * torch.exp(.5 * lv)), mu, lv


torch.manual_seed(0)
vae2 = VAE2(OFF_F[-1])
opt2 = torch.optim.Adam(vae2.parameters(), 1e-3)
XF = np.zeros((len(TRBF), OFF_F[-1]), np.float32)
for j in range(len(ORDER)):
    XF[np.arange(len(TRBF)), OFF_F[j] + TRBF[:, j]] = 1
XF, YF = torch.tensor(XF), torch.tensor(TRBF.astype(np.int64))
for ep in range(300):
    beta = min(1.0, (ep + 1) / 30)          # KL warm-up: learn to rebuild first, then tidy the hidden numbers
    order = torch.randperm(len(XF))
    tot = 0.0
    for b in range(0, len(XF), 512):
        ix = order[b:b + 512]
        logits, mu, lv = vae2(XF[ix])
        rec = sum(torch.nn.functional.cross_entropy(logits[:, OFF_F[j]:OFF_F[j + 1]], YF[ix, j], reduction="sum")
                  for j in range(len(ORDER)))
        kl = -.5 * torch.sum(1 + lv - mu ** 2 - lv.exp())
        loss = (rec + beta * kl) / len(ix)
        opt2.zero_grad()
        loss.backward()
        opt2.step()
        tot += loss.item() * len(ix)
    if ep in (0, 149, 299):
        log(f"tuned TVAE pass {ep + 1}: loss per customer {tot / len(XF):.3f}")


def m_tvae_fine(n, rng):
    g = torch.Generator().manual_seed(int(rng.integers(1e9)))
    with torch.no_grad():
        logits = vae2.dec(torch.randn(n, 16, generator=g)).numpy()
    out = np.zeros((n, len(ORDER)), np.int8)
    for j in range(len(ORDER)):
        lg = logits[:, OFF_F[j]:OFF_F[j + 1]]
        p = np.exp(lg - lg.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        out[:, j] = np.minimum((p.cumsum(1) < rng.random((n, 1))).sum(1), NLEV_F[j] - 1)
    return unband_fine(out, rng)


# ---------------------------------------------------------------- C. method 7: sequential CART on real values (synthpop)
def make_seqcart(min_leaf):
    trees = []
    for j in range(1, len(ORDER)):
        t = DecisionTreeRegressor(min_samples_leaf=min_leaf, random_state=0).fit(TRV[:, :j], TRV[:, j])
        leaves = t.apply(TRV[:, :j])
        trees.append((t, {lf: TRV[leaves == lf, j] for lf in np.unique(leaves)}))

    def gen(n, rng):
        out = np.zeros((n, len(ORDER)))
        out[:, 0] = rng.choice(TRV[:, 0], n)
        for j, (t, donors) in enumerate(trees, start=1):
            lv = t.apply(out[:, :j])
            for lf in np.unique(lv):
                m = lv == lf
                out[m, j] = rng.choice(donors[lf], m.sum())   # a real value from customers like this one
        return pd.DataFrame(out, columns=ORDER)
    return gen


m_seqcart = make_seqcart(20)
log("finer-band CART, tuned TVAE and sequential CART fitted")


# ---------------------------------------------------------------- known-answer generators (group drawn first)
TRG = REAL_LAB[TR] - 1
TRB_G = np.column_stack([TRG, TRB]).astype(np.int8)
NLEV_G = [K] + NLEV
TREES_G = fit_cart(TRB_G, NLEV_G)
GROUP_MARG = counts(TRG, K)
WITHIN = [[counts(TRB[TRG == g, j], NLEV[j]) for j in range(len(ORDER))] for g in range(K)]


def m_planted_independent(n, rng):
    g = sample_dist(GROUP_MARG, n, rng)
    out = np.zeros((n, len(ORDER)), np.int8)
    for gg in range(K):
        m = g == gg
        for j in range(len(ORDER)):
            out[m, j] = sample_dist(WITHIN[gg][j], m.sum(), rng)
    return out, g


def bayes_independent(B):
    """The best any method can do: knows the exact recipe, picks the most likely group for each customer."""
    lp = np.tile(np.log(GROUP_MARG / GROUP_MARG.sum()), (len(B), 1))
    for g in range(K):
        for j in range(len(ORDER)):
            c = WITHIN[g][j] + 1e-9
            lp[:, g] += np.log(c / c.sum())[B[:, j]]
    return lp.argmax(1)


def walk_logp(node, full, idx, target, acc):
    if node["leaf"]:
        c = node["dist"] + 1e-9
        acc[idx] += np.log(c / c.sum())[full[idx, target]]
        return
    vals = full[idx, node["split"]]
    rest = np.ones(len(idx), bool)
    for v, kid in node["kids"].items():
        m = vals == v
        rest &= ~m
        if m.any():
            walk_logp(kid, full, idx[m], target, acc)
    if rest.any():
        c = node["dist"] + 1e-9
        acc[idx[rest]] += np.log(c / c.sum())[full[idx[rest], target]]


def bayes_cart(B):
    lp = np.zeros((len(B), K))
    for g in range(K):
        full = np.column_stack([np.full(len(B), g), B]).astype(np.int8)
        acc = np.log(GROUP_MARG[g] / GROUP_MARG.sum()) * np.ones(len(B))
        for t in range(1, len(NLEV_G)):
            walk_logp(TREES_G[t], full, np.arange(len(B)), t, acc)
        lp[:, g] = acc
    return lp.argmax(1)


def m_planted_cart(n, rng):
    g = sample_dist(GROUP_MARG, n, rng)
    full = sample_trees(TREES_G, n, len(NLEV_G), rng, fixed=g)
    return full[:, 1:], g


# ---------------------------------------------------------------- D. latent class analysis (EM on the bands)
def lca_from(B, init, iters=500):
    X = np.zeros((len(B), OFF[-1]))
    for j in range(B.shape[1]):
        X[np.arange(len(B)), OFF[j] + B[:, j]] = 1
    r = np.eye(K)[init]
    for _ in range(iters):
        pi = r.mean(0) + 1e-9
        th = r.T @ X + 1e-3
        lth = np.zeros_like(th)
        for j in range(B.shape[1]):
            blk = th[:, OFF[j]:OFF[j + 1]]
            lth[:, OFF[j]:OFF[j + 1]] = np.log(blk / blk.sum(1, keepdims=True))
        lp = X @ lth.T + np.log(pi)
        r = np.exp(lp - lp.max(1, keepdims=True))
        r /= r.sum(1, keepdims=True)
    return r.argmax(1)


# ---------------------------------------------------------------- evaluation
SEEN = {(i, j): set(zip(TRB[:, i].tolist(), TRB[:, j].tolist())) for i, j in combinations(range(len(ORDER)), 2)}
LAD, DIV, ONL = ORDER.index("ladieswear_share"), ORDER.index("divided_share"), ORDER.index("online_share")
MKD = ORDER.index("markdown_share") if "markdown_share" in ORDER else None


def fidelity(B):
    tv = np.mean([.5 * np.abs(counts(B[:, j], NLEV[j]) / len(B) - MARG[j] / MARG[j].sum()).sum() for j in range(len(ORDER))])
    v = vmatrix(B)
    dv = np.array([abs(v[k] - V_TR[k]) for k in V_TR])
    bad = np.zeros(len(B), bool)
    for (i, j), s in SEEN.items():
        code = B[:, i].astype(np.int32) * 10 + B[:, j]
        okc = np.array(sorted(a * 10 + b for a, b in s))
        bad |= ~np.isin(code, okc)
    over = ((B[:, LAD] == 3) & (B[:, DIV] > 0)) | ((B[:, DIV] == 3) & (B[:, LAD] > 0))
    sale = B[:, MKD] >= 2 if MKD is not None else np.zeros(len(B), bool)
    return dict(single_field_error_pct=round(100 * tv, 2), pair_link_error=round(dv.mean(), 3), worst_pair_link_error=round(dv.max(), 3),
                lad_div_link_V=round(v[(min(LAD, DIV), max(LAD, DIV))], 3),
                **({} if MKD is None else dict(sale_hunters_online_only_pct=round(100 * sale[B[:, ONL] == 3].mean(), 1),
                                              sale_hunters_store_only_pct=round(100 * sale[B[:, ONL] == 0].mean(), 1))),
                impossible_pct=round(100 * bad.mean(), 2), ladies100_with_divided_pct=round(100 * over.mean(), 2))


def best_jaccard(truth, pred, k):
    return np.array([max(np.sum((truth == g) & (pred == h)) / np.sum((truth == g) | (pred == h)) for h in range(k))
                     for g in range(k)])


def segment(df, rng):
    X = scale(df)
    km = KMeans(K, n_init=50, random_state=int(rng.integers(1e9))).fit(X)
    sil = np.mean([silhouette_score(X, km.labels_, sample_size=10_000, random_state=int(rng.integers(1e9))) for _ in range(3)])
    return km, X, sil


REAL_C = pd.read_csv(OUT / "kmeans_centres.csv").query("k == @K").sort_values("group")[COLS6].to_numpy()


def vs_real(km):
    on_real = km.predict(REAL_X)
    jac = best_jaccard(REAL_LAB - 1, on_real, K)
    d = np.linalg.norm(REAL_C[:, None] - km.cluster_centers_[None], axis=2)
    r, c = linear_sum_assignment(d)
    return dict(ari_on_real=round(adjusted_rand_score(REAL_LAB, on_real), 3),
                target_groups_1to3_jaccard=round(jac[:3].mean(), 3), worst_group_jaccard=round(jac.min(), 3),
                real_groups_found=int((jac >= .75).sum()), centre_distance=round(d[r, c].mean(), 3)), jac


fid_rows, seg_rows, grp_rows, plant_rows, pm_rows = [], [], [], [], []
fid_rows.append(dict(method="Real: held-out 20%", seed=0, **fidelity(HOB)))
fid_rows.append(dict(method="Real: training 80% (target)", seed=0, **fidelity(TRB)))
METHODS = [("1. One field at a time", m_independent), ("2. Cross-tabs", m_xtab), ("3. CART", m_cart), ("4. TVAE", m_tvae)]
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    # references: the real training customers, as they are and with each value redrawn inside its band
    for name, df in [("Real training customers", pd.DataFrame(TRV, columns=ORDER)), ("Real, values redrawn in bands", unband(TRB, rng))]:
        km, X, sil = segment(df, rng)
        res, jac = vs_real(km)
        seg_rows.append(dict(method=name, seed=seed, silhouette=round(sil, 3), **res))
        grp_rows += [dict(method=name, seed=seed, group=g + 1, best_jaccard=round(jac[g], 3)) for g in range(K)]
    for name, fn in METHODS:
        B = fn(n_tr, rng)
        fid_rows.append(dict(method=name, seed=seed, **fidelity(B)))
        km, X, sil = segment(unband(B, rng), rng)
        res, jac = vs_real(km)
        seg_rows.append(dict(method=name, seed=seed, silhouette=round(sil, 3), **res))
        grp_rows += [dict(method=name, seed=seed, group=g + 1, best_jaccard=round(jac[g], 3)) for g in range(K)]
        log(f"seed {seed} {name}: impossible {fid_rows[-1]['impossible_pct']}%, ARI on real {res['ari_on_real']}, silhouette {sil:.3f}")
    for name, fn, bayes in [("Group first, fields independent within group", m_planted_independent, bayes_independent),
                            ("Group first, then CART (may ask about the group)", m_planted_cart, bayes_cart)]:
        B, g = fn(n_tr, rng)
        best = bayes(B)
        km, X, sil = segment(unband(B, rng), rng)
        jac = best_jaccard(g, km.labels_, K)
        plant_rows.append(dict(generator=name, seed=seed, silhouette=round(sil, 3),
                               ari_vs_true_group=round(adjusted_rand_score(g, km.labels_), 3),
                               ceiling_ari_knowing_recipe=round(adjusted_rand_score(g, best), 3),
                               ceiling_correct_pct=round(100 * (best == g).mean(), 1),
                               ceiling_groups_found=int((best_jaccard(g, best, K) >= .75).sum()),
                               ari_kmeans_vs_ceiling=round(adjusted_rand_score(best, km.labels_), 3),
                               target_groups_1to3_jaccard=round(jac[:3].mean(), 3), worst_group_jaccard=round(jac.min(), 3),
                               true_groups_found=int((jac >= .75).sum()), impossible_pct=fidelity(B)["impossible_pct"]))
        gm = GaussianMixture(K, covariance_type="diag", means_init=km.cluster_centers_, random_state=1).fit(X).predict(X)
        for mname, lab in [("k-means (today)", km.labels_), ("Gaussian mixture, started from k-means", gm),
                           ("latent class analysis, started from k-means", lca_from(B, km.labels_))]:
            mj = best_jaccard(g, lab, K)
            pm_rows.append(dict(generator=name, seed=seed, method=mname, ari_vs_true_group=round(adjusted_rand_score(g, lab), 3),
                                ceiling_ari_knowing_recipe=round(adjusted_rand_score(g, best), 3),
                                true_groups_found=int((mj >= .75).sum()), worst_group_jaccard=round(mj.min(), 3)))
        pj = best_jaccard(g, km.labels_, K)
        grp_rows += [dict(method="planted: " + name, seed=seed, group=gg + 1, best_jaccard=round(pj[gg], 3)) for gg in range(K)]
        log(f"seed {seed} {name}: ARI vs true group {plant_rows[-1]['ari_vs_true_group']} (ceiling {plant_rows[-1]['ceiling_ari_knowing_recipe']}), found {plant_rows[-1]['true_groups_found']}/9")

# C. the better generators; own random numbers, so the results above do not move
NEW = [("5. CART, finer bands", m_cart_fine), ("6. TVAE tuned, finer bands", m_tvae_fine),
       ("7. Sequential CART, synthpop style", m_seqcart)]
for seed in SEEDS:
    rng = np.random.default_rng(seed + 1000)
    for name, fn in NEW:
        df = fn(n_tr, rng)
        fid_rows.append(dict(method=name, seed=seed, **fidelity(to_bands(df))))   # judged on the same 4 bands as the rest
        km, X, sil = segment(df, rng)
        res, jac = vs_real(km)
        seg_rows.append(dict(method=name, seed=seed, silhouette=round(sil, 3), **res))
        grp_rows += [dict(method=name, seed=seed, group=g + 1, best_jaccard=round(jac[g], 3)) for g in range(K)]
        log(f"seed {seed} {name}: ARI on real {res['ari_on_real']}, weakest group {res['worst_group_jaccard']}")

# copy check: are synthetic customers copies of training customers?
HOV = F.to_numpy()[HO]
TR_SET = set(map(tuple, np.round(TRV, 9)))
NN = NearestNeighbors(n_neighbors=1).fit(scale(pd.DataFrame(TRV, columns=ORDER)))
copy_rows = []
rng = np.random.default_rng(2024)
for name, A in [("Real held-out customers (never seen)", pd.DataFrame(HOV, columns=ORDER)),
                ("3. CART (4 bands)", unband(m_cart(len(HOV), rng), rng)),
                ("7. Sequential CART, min leaf 20 (used)", m_seqcart(len(HOV), rng)),
                ("7. Sequential CART, min leaf 5 (not used)", make_seqcart(5)(len(HOV), rng))]:
    a = A.to_numpy()
    copy_rows.append(dict(data=name, exact_copy_of_training_pct=round(100 * np.mean([tuple(r) in TR_SET for r in np.round(a, 9)]), 1),
                          median_distance_to_closest=round(float(np.median(NN.kneighbors(scale(A))[0])), 4)))
pd.DataFrame(copy_rows).to_csv(OUT / "synth_copies.csv", index=False)
pd.DataFrame(pm_rows).to_csv(OUT / "synth_planted_methods.csv", index=False)
print(pd.DataFrame(copy_rows).to_string(index=False))
d = pd.DataFrame(pm_rows)
print(d.drop(columns="seed").groupby(["generator", "method"], sort=False).mean().round(3).to_string())

pd.DataFrame(fid_rows).to_csv(OUT / "synth_fidelity.csv", index=False)
pd.DataFrame(seg_rows).to_csv(OUT / "synth_segmentation.csv", index=False)
pd.DataFrame(grp_rows).to_csv(OUT / "synth_groups.csv", index=False)
pd.DataFrame(plant_rows).to_csv(OUT / "synth_planted.csv", index=False)
for nm, rows in [("fidelity", fid_rows), ("segmentation", seg_rows), ("planted", plant_rows)]:
    d = pd.DataFrame(rows)
    print(f"\n== {nm} (mean over seeds) ==")
    print(d.drop(columns="seed").groupby(d.columns[0], sort=False).mean().round(3).to_string())
