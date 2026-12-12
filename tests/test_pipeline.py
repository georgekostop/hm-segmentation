"""Unit tests for the idea-6 (manual) pipeline. Run:  python tests/test_pipeline.py
They check that each step's code does what the report says it does. They do not check whether the groups are
"true" - that is what check_synthetic.py (simulation) is for.
"""
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
F = pd.read_parquet(OUT / "features_form.parquet")
X = pd.read_parquet(OUT / "features_prepared.parquet")
L = pd.read_parquet(OUT / "kmeans_labels.parquet")
K = int((OUT / "k_chosen.txt").read_text().strip())


def best_jaccard(orig, new, k):
    """The Step 8 formula: for each original group, overlap with its best-matching new group."""
    return np.array([max(np.sum((orig == g) & (new == h)) / np.sum((orig == g) | (new == h)) for h in np.unique(new))
                     for g in range(1, k + 1)])


# ---------------------------------------------------------------- Steps 2-4: the forming columns
def test_columns_clean():
    assert len(F) == 79_889 and F.index.is_unique
    assert not F.isna().any().any()
    for c in ["markdown_share", "online_share", "ladieswear_share", "divided_share"]:
        assert F[c].between(0, 1).all(), c
    assert (F["items"] >= 1).all() and (F["days_before"] >= 1).all()
    assert (F["avg_item_price"] > 0).all()


def test_category_shares_never_exceed_100pct():
    assert (F.ladieswear_share + F.divided_share <= 1 + 1e-9).all()


def test_rule5_enough_customers_per_column():
    assert len(F) / F.shape[1] >= 100


# ---------------------------------------------------------------- Step 5: preparation
def test_prepared_is_0_to_1():
    assert np.allclose(X.min(), 0) and np.allclose(X.max(), 1)


def test_prepare_reproducible():
    x = F.copy()
    x[["items", "days_before"]] = np.log1p(x[["items", "days_before"]])
    x["avg_item_price"] = np.log(x["avg_item_price"])
    z = (x - x.min()) / (x.max() - x.min())
    assert np.allclose(z[X.columns].to_numpy(), X.to_numpy())


# ---------------------------------------------------------------- Step 6: k-means output
def test_groups_numbered_by_size():
    for k in range(2, 11):
        sizes = np.bincount(L[f"k{k}"])[1:]
        assert len(sizes) == k and (np.diff(sizes) <= 0).all(), k


def test_labels_are_nearest_centre():
    c = pd.read_csv(OUT / "kmeans_centres.csv").query("k == @K").sort_values("group")[X.columns].to_numpy()
    near = np.argmin(((X.to_numpy()[:, None] - c[None]) ** 2).sum(2), 1) + 1
    assert (near == L.loc[X.index, f"k{K}"].to_numpy()).mean() > .999


# ---------------------------------------------------------------- Step 8: the Jaccard formula
def test_jaccard_identical_and_relabelled():
    a = np.array([1, 1, 2, 2, 3, 3])
    assert np.allclose(best_jaccard(a, a, 3), 1)
    assert np.allclose(best_jaccard(a, np.array([7, 7, 5, 5, 6, 6]), 3), 1)  # names of new groups don't matter


def test_jaccard_partial():
    a = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    b = np.array([0, 0, 0, 1, 1, 1, 1, 1])  # one customer of group 1 moved
    assert np.allclose(best_jaccard(a, b, 2), [3 / 4, 4 / 5])


def test_kmeans_finds_clear_groups():
    """Method check with a known answer: 3 well-separated clouds must come back exactly."""
    rng = np.random.default_rng(0)
    truth = np.repeat([0, 1, 2], 300)
    pts = rng.normal(0, .05, (900, 2)) + np.array([[0, 0], [1, 0], [0, 1]])[truth]
    lab = KMeans(3, n_init=50, random_state=42).fit_predict(pts)
    assert adjusted_rand_score(truth, lab) == 1
    assert silhouette_score(pts, lab) > .7


def test_silhouette_low_on_smooth_spread():
    """Uniform noise has no groups: silhouette must fall below 0.25 ("no real structure"), like the real data's 0.24."""
    pts = np.random.default_rng(1).random((2000, 8))
    lab = KMeans(9, n_init=10, random_state=42).fit_predict(pts)
    assert silhouette_score(pts, lab) < .25


def test_stability_file_consistent():
    s = pd.read_csv(OUT / "stability_groups.csv").query("k == @K")
    assert len(s) == K and s.mean_jaccard.between(0, 1).all()
    assert (s["size"].to_numpy() == np.bincount(L[f"k{K}"])[1:]).all()


# ---------------------------------------------------------------- Step 10: targets and test design
CAMP = pd.read_csv(OUT / "campaign_list.csv").set_index("customer_id")


def test_campaign_filters_hold():
    d = F.loc[CAMP.index]
    assert CAMP.index.is_unique
    assert (d.weeks_since_last <= 26).all()
    assert (d.markdown_share < .5).all()
    online = CAMP.channel == "online"
    assert (d.online_share[online] >= .5).all() and (d.online_share[~online] < .5).all()


def test_campaign_only_kept_groups_and_right_labels():
    keep = pd.read_csv(OUT / "decisions.csv").query("decision == 'keep'").group.tolist()
    assert set(CAMP.group) <= set(keep)
    assert (L.loc[CAMP.index, f"k{K}"].to_numpy() == CAMP.group.to_numpy()).all()


def test_control_is_20pct_per_group():
    for g, d in CAMP.groupby("group"):
        share = (d.arm == "control").mean()
        assert abs(share - .2) < .005, (g, share)


def test_detectable_lift_formula():
    for r in pd.read_csv(OUT / "detectable_lift.csv").itertuples():
        p = r.baseline
        mde = (r.z_alpha + .8416) * np.sqrt(p * (1 - p) * (1 / r.n + 1 / r.control)) * 100
        assert abs(mde - r.detectable_pp) < .01, r


def test_filter_counts_never_grow():
    t = pd.read_csv(OUT / "target_filters.csv")
    for g, d in t.groupby("group"):
        assert (np.diff(d.customers.to_numpy()) <= 0).all(), g
    assert t.groupby("group").customers.last().sum() == len(CAMP)


# ---------------------------------------------------------------- simulation output (if it was run)
def test_synthetic_results_sane():
    p = OUT / "synth_segmentation.csv"
    if not p.exists():
        return
    s = pd.read_csv(p).groupby("method").ari_on_real.mean()
    assert s["Real training customers"] > .95              # the method repeats itself on the same kind of data
    assert s["3. CART"] > s["1. One field at a time"] + .1  # links between columns matter
    assert s["7. Sequential CART, synthpop style"] >= s["3. CART"] - .01   # real values keep more detail than 4 bands


def test_backtest_groups_match_later_buying():
    p = OUT / "backtest_outcome.csv"
    if not p.exists():
        return
    b = pd.read_csv(p)
    g = b[b.kind == "group"].set_index(b[b.kind == "group"].label.str.split(".").str[0].astype(int))
    targets = g[g.decision == "keep"].bought_again_pct
    lapsing = g.loc[[4, 5]].bought_again_pct            # the two lapsing groups
    assert targets.min() > lapsing.max()                # members being lost really bought less by themselves
    lists = b[b.kind == "list"].set_index("label").bought_again_pct
    assert lists["Campaign list (kept groups + filters)"] > lists["Knocked-out groups"]
    assert (b[b.kind.isin(["group", "list"])].ci_low <= b[b.kind.isin(["group", "list"])].bought_again_pct).all()


def test_backtest_decisions_follow_the_rule():
    p = OUT / "backtest_decisions.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    assert (d.rule_on_today == d.today_decision).all()          # the written rule gives today's decisions
    keep = (d.cutoff_warm_pct >= 50) & (d.cutoff_sale_pct < 50)
    assert ((d.cutoff_decision == "keep") == keep).all()


def test_what_they_buy_shares():
    w = pd.read_csv(OUT / "what_they_buy.csv")
    assert (w.share_pct >= 2).all() and (w.x_pool > 0).all()
    assert np.allclose(w.x_pool, w.share_pct / w.pool_share_pct, rtol=.1)       # shares are rounded to 0.1
    s = pd.read_csv(OUT / "what_they_buy_season.csv").groupby("group").share_pct.sum()
    assert ((s - 100).abs() < .5).all()                         # each group's seasons add up to 100%


def test_two_arms_sharing_a_control_use_bonferroni():
    m = pd.read_csv(OUT / "detectable_lift.csv")
    m = m[m.group != "all"]
    arms = m.groupby("group").arm.transform("size")
    assert np.allclose(m.z_alpha[arms > 1], 2.2414, atol=1e-3)
    assert np.allclose(m.z_alpha[arms == 1], 1.96, atol=1e-3)


def test_steps_default_to_the_real_reference_date():
    import os
    assert "HM_END" not in os.environ        # the backtest sets it only for its own runs
    src = (OUT.parents[1] / "src" / "step01_decide.py").read_text(encoding="utf-8")
    assert 'os.environ.get("HM_END", "2020-09-22")' in src


def test_synthetic_not_copies():
    p = OUT / "synth_copies.csv"
    if not p.exists():
        return
    c = pd.read_csv(p).set_index("data").exact_copy_of_training_pct
    real = c["Real held-out customers (never seen)"]
    assert c["7. Sequential CART, min leaf 20 (used)"] <= real + 5   # no more copies than new real customers would give


# ---------------------------------------------------------------- descriptive statistics and the Step 8 check
def test_describe_columns():
    d = pd.read_csv(OUT / "describe_columns.csv").set_index("column")
    assert len(d) == 13
    assert (d["min"] <= d["median"]).all() and (d["median"] <= d["max"]).all()
    assert abs(d.loc["items", "mean"] - F["items"].mean()) < 1e-9


def test_alternatives_cover_every_combination():
    a = pd.read_csv(OUT / "alternatives_columns.csv")
    assert len(a) == 2 ** F.shape[1] - 1                       # 255 non-empty combinations of 8 columns
    today = a[a.n_columns == F.shape[1]].iloc[0]
    assert today.passes_all and today.kept_groups == 3        # the chosen columns pass every check


def test_alternatives_dr_has_today_and_methods():
    d = pd.read_csv(OUT / "alternatives_dr.csv")
    assert d.method.str.startswith("none").sum() == 1
    for m in ["PCA", "UMAP", "t-SNE"]:
        assert d.method.str.startswith(m).any(), m


def test_indices_and_bayes_mixture():
    ix = pd.read_csv(OUT / "indices.csv")
    assert list(ix.groups) == list(range(2, 11)) and ix.elbow.sum() == 1
    assert (pd.read_csv(OUT / "bayes_mixture.csv").groups_kept.between(1, 10)).all()


def test_preparation_checks():
    sc = pd.read_csv(OUT / "check_scaling.csv")
    assert sc.iloc[0].variant.startswith("today") and sc.iloc[0].kept_groups == 3
    oc = pd.read_csv(OUT / "check_outliers.csv")
    assert (oc.customers.iloc[1:] < len(F)).all()               # the outliers were really left out


def test_bayes_test_false_alarm_rate():
    bt = pd.read_csv(OUT / "bayes_test.csv")
    zero = bt[bt.true_lift_pp == 0].says_works_pct
    assert (zero < 12).all()                                    # about 5% expected with 400 simulations
    assert (bt[bt.true_lift_pp == 5].says_works_pct > 90).all()


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS  {n}")
        except Exception:
            failed += 1
            print(f"FAIL  {n}\n{traceback.format_exc()}")
    print(f"\n{len(tests) - failed} of {len(tests)} passed")
    sys.exit(1 if failed else 0)
