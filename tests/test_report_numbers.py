"""Numbers written in the report's prose must match the results they come from.

Tables in the report are filled from outputs/*.csv by build_report.py, so they cannot drift. Sentences are written by
hand, so a later rerun could leave them behind. Each check below recomputes a number from the CSVs, formats it the way
the sentence writes it, and asserts that exact text is in segmentation_report.html (or extra_checks.html).
Run after build_report.py:  python tests/test_report_numbers.py
"""
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
D, D1 = ROOT / "outputs" / "steps4-10", ROOT / "outputs" / "steps1-3"


def text(name):
    s = (ROOT / name).read_text(encoding="utf-8")
    s = re.sub(r"data:image[^\"]+", "", s)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).replace("&amp;", "&")


R, X = text("segmentation_report.html"), text("extra_checks.html")
K = int((D / "k_chosen.txt").read_text())
prof = pd.read_csv(D / "group_profiles.csv", index_col=0)
dec = pd.read_csv(D / "decisions.csv").set_index("group")
bo = pd.read_csv(D / "backtest_outcome.csv")


def has(s, where=R):
    assert s in where, f"not in report: {s!r}"


def n(x):
    return f"{int(round(x)):,}"


def test_pool_and_campaign_sizes():
    has(n(len(pd.read_parquet(D / "features_form.parquet"))))                     # 79,889
    rv = pd.read_csv(D / "rules_vs_groups.csv").set_index("what").customers
    camp, rules = rv.iloc[1], rv.iloc[0]
    has(f"{n(camp)} customers"); has(n(rules)); has(f"{n(rules - camp)} more")
    pool = len(pd.read_parquet(D / "features_form.parquet"))
    has(f"{100 * camp / pool:.0f}% of the pool")


def test_k_and_stability():
    has(f"{K} stable groups")
    st = pd.read_csv(D / "stability_groups.csv").query("k == @K")
    has(f"{st.mean_jaccard.min():.2f} or more")
    op = pd.read_csv(D / "options.csv").set_index("groups")
    has(f"silhouette {op.silhouette[K]:.2f}")
    has(f"({100 * op.smallest_group[8] / pool_size():.2f}%)")                  # 8 groups: just under 5%


def pool_size():
    return len(pd.read_parquet(D / "features_form.parquet"))


def test_lapsing_share_over_36_weeks():
    v = prof.loc["last bought > 36 weeks ago, % cust"].astype(float)
    lap = [g for g in dec.index if "36 weeks" in dec.reason[g]]
    has(f"({round(v[str(lap[0])]):.0f}% and {round(v[str(lap[1])]):.0f}% of members)")


def test_test_baselines_and_detectable_lift():
    cg = bo[bo.kind == "campaign_group"].bought_again_pct.tolist()
    has(f"{cg[0]:.1f}%, {cg[1]:.1f}% and {cg[2]:.1f}%")
    m = pd.read_csv(D / "detectable_lift.csv")
    g = m[m.group != "all"].detectable_pp
    has(f"{g.min():.1f}–{g.max():.1f} percentage points")
    has(f"detect {m[m.group == 'all'].detectable_pp.iloc[0]:.1f} points")
    z = 1.959964 + 0.841621
    has(f"about {100 * z * np.sqrt(.25 * .75 * (1 / 3200 + 1 / 800)):.1f} points at a 25% baseline")


def test_backtest_numbers():
    g = bo[bo.kind == "group"].set_index(bo[bo.kind == "group"].label.str.split(".").str[0].astype(int))
    lap = [i for i in dec.index if "36 weeks" in dec.reason[i]]
    a, b = g.bought_again_pct[lap].min(), g.bought_again_pct[lap].max()
    has(f"{a:.1f}% and {b:.1f}%")
    L = bo[bo.kind == "list"].set_index("label").bought_again_pct
    has(f"{L['Campaign list (kept groups + filters)']:.1f}% against {L['Knocked-out groups']:.1f}%")
    auc = bo[bo.kind == "auc"].set_index("label").bought_again_pct
    has(f"AUC {auc['groups']:.2f}")
    days = bo[bo.kind == "campaign_group"].mean_days                       # the target groups' campaign customers
    has(f"{days.min():.2f}–{days.max():.2f} days per campaign customer")
    ari = pd.read_csv(D / "backtest_stability.csv").query("group == 0").jaccard_refit_vs_today.iloc[0]
    has(f"adjusted Rand {ari:.2f}")


def test_rules_only_breakdown():
    camp = pd.read_csv(D / "campaign_list.csv")
    seg = pd.read_csv(D / "segments.csv", index_col=0)
    f = pd.read_parquet(D1 / "candidates.parquet").join(seg)
    rule = (f.weeks_since_last <= 26) & (f.markdown_share < .5) & ~f.index.isin(camp.customer_id)
    by = f[rule].group.value_counts()
    div = [g for g in dec.index if "Divided" in str(pd.read_csv(D / "names.csv").set_index("group").name[g])]
    for g in div:
        has(n(by[g]))
    has(f"Of the other {n(rule.sum() - by[div].sum())}")


def test_weeks_sensitivity():
    w = pd.read_csv(D / "sensitivity_weeks.csv").set_index("weeks")
    assert w.campaign[26] == pd.read_csv(D / "campaign_list.csv").shape[0]
    assert w.groups_kept[20] == w.groups_kept[26] == "1 2 3"


def test_recency_is_needed_as_a_forming_column():
    a = pd.read_csv(D / "alternatives_columns.csv")
    no_rec = a[(a.n_columns == 7) & ~a["columns"].str.contains("weeks_since_last")].iloc[0]
    full = a[a.n_columns == 8].iloc[0]
    has(f"keep only {int(no_rec.kept_groups)} target groups, with {no_rec.mixing_pct:.1f}%")
    has(f"({full.mixing_pct:.1f}% with it)")


def test_what_they_buy_claims():
    w = pd.read_csv(D / "what_they_buy.csv")
    sw = w[(w.group == 1) & w.product_type.isin(["Bikini top", "Swimwear bottom"])].x_pool
    assert len(sw) == 2 and abs(sw.mean() - 2.4) < .1                         # "about 2.4 times"
    has("about 2.4 times")
    dress = w[(w.group == 1) & (w.product_type == "Dress")].x_pool.iloc[0]
    assert 1 < dress < 1.5                                                   # "dresses a little above it"
    g2 = w[w.group == 2].set_index("product_type").x_pool
    assert (g2[["Shorts", "T-shirt", "Vest top"]] > 1.3).all()               # casual basics above the pool
    s = pd.read_csv(D / "what_they_buy_season.csv").set_index(["group", "season"]).share_pct
    assert s[3, "summer"] > 50 and s[1, "spring"] + s[1, "summer"] > 70


def test_timing_adds_little_to_recency():
    t = pd.read_csv(D / "backtest_timing.csv").query("kind == 'auc'").set_index("label").bought_again_pct
    a, b = t["cross-validated: recency alone"], t["cross-validated: recency + timing habits"]
    assert b - a < .03                                                       # "barely improves"
    has(f"AUC {a:.2f} → {b:.2f}")


def test_excluded_by_the_26_week_line():
    w = pd.read_csv(D / "sensitivity_weeks.csv").set_index("weeks")
    has(f"{n(w.rare_shoppers_beyond[26])} of the {n(pool_size())} last bought more than 26 weeks ago")


def test_mixed_wardrobe_menswear_kids():
    g = prof.loc[["[describe] Menswear, % items", "[describe] Kids, % items"]].astype(float)
    has(f"(on average {g['2'].iloc[0]:.0f}% and {g['2'].iloc[1]:.0f}% of each member's pieces, against {g['all'].iloc[0]:.0f}% and {g['all'].iloc[1]:.0f}% in the pool)")


def test_store_ties_go_online():
    camp = pd.read_csv(D / "campaign_list.csv")
    seg = pd.read_csv(D / "segments.csv", index_col=0)
    f = pd.read_parquet(D1 / "candidates.parquet").join(seg)
    r = f[(f.weeks_since_last <= 26) & (f.markdown_share < .5) & ~f.index.isin(camp.customer_id) & (f.group == 3)]
    assert (r.online_share >= .5).all() and (r.online_share == .5).mean() > .9     # "exactly half online", ties
    has(f"most ({n(len(r))}) are store Ladieswear shoppers; {n((r.online_share == .5).sum())} of them bought exactly half their pieces online")


def test_sale_shoppers_2019_baseline():
    b = pd.read_csv(D / "baseline_2019.csv")
    q = lambda price: b[(b.channel == "online") & b.warm.str.startswith("warm") & (b.price == price)].bought_8w.iloc[0]
    has(f"({100 * q('mostly sale'):.1f}% against {100 * q('usual price'):.1f}% online)")


def test_whole_group_rates_next_to_test_baselines():
    g = bo[bo.kind == "group"].set_index(bo[bo.kind == "group"].label.str.split(".").str[0].astype(int)).bought_again_pct
    keep = dec[dec.decision == "keep"].index
    has(f"against {g[keep[0]]:.1f}%, {g[keep[1]]:.1f}% and {g[keep[2]]:.1f}% for the whole groups")


def test_step8_option_descriptions():
    """The hand-written description of each option in Step 8: every "N weeks (count)" pair must be one group's
    centre (weeks rounded) and size, and every bracketed count must be a group size of some option."""
    c = pd.read_csv(D / "centres_original_units.csv")
    raw = (ROOT / "segmentation_report.html").read_text(encoding="utf-8")
    raw = raw[raw.index('<h2 id="s8">'):raw.index('<h2 id="s9">')]
    sec = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw))
    pairs = re.findall(r"(\d+) weeks \((\d{1,3}(?:,\d{3})+)\)", sec)
    assert len(pairs) >= 6, pairs
    known = {(int(round(w)), int(n)) for w, n in zip(c.weeks_since_last, c.customers)}
    for w, n in pairs:
        assert (int(w), int(n.replace(",", ""))) in known, (w, n)
    sizes = set(c.customers.astype(int))
    for n in re.findall(r"\((\d{1,3}(?:,\d{3})+)\)", sec):
        assert int(n.replace(",", "")) in sizes, n


def test_divided_groups_weeks():
    v = prof.loc["weeks since last (median)"].astype(float)
    div = [g for g in dec.index if "Divided" in str(pd.read_csv(D / "names.csv").set_index("group").name[g])]
    lo, hi = sorted(round(v[str(g)]) for g in div)
    has(f"(typical member {lo}–{hi} weeks)")


def test_k_by_one_rule():
    r = pd.read_csv(D / "rule_by_option.csv").set_index("groups")
    assert r.mixed_in_pct[K] < r.mixed_in_pct[[7, 8]].min()                 # 9 halves the mix of 7 and 8
    has(f"({r.over_36_weeks_pct[7]:.1f}–{r.over_36_weeks_pct[8]:.1f}% not bought for over 36 weeks)")
    has(f"lapsing members fall to {r.over_36_weeks_pct[K]:.1f}%")


def test_timing_sentence():
    t = pd.read_csv(D / "timing_profile.csv").set_index("group")
    has(f"{t.sale_months_share_pct[3]:.0f}% of its shopping in sale months")
    on = t.bought_in_closure_pct[[1, 2]]
    has(f"({on.min():.0f}–{on.max():.0f}%)")



def test_beyond_the_line_and_new_checks():
    L = bo.set_index("label").bought_again_pct
    beyond, camp = L["Beyond the 26-week line (all groups)"], L["Campaign list (kept groups + filters)"]
    nb = int(bo.set_index("label").customers["Beyond the 26-week line (all groups)"])
    has(f"in the backtest, {beyond:.1f}% of the comparable {n(nb)} colder members on 28 July came back within 8 weeks without any campaign, against {camp:.1f}% of the campaign list")
    assert beyond < camp                                                   # "they come back less often"
    sp = pd.read_csv(D / "sale_proxy.csv")
    o = sp[~sp.definition.str.contains("today")]
    has(f"lists overlap by {100 * o.same_people_jaccard.min():.0f}–{100 * o.same_people_jaccard.max():.0f}% (Jaccard")
    assert o.groups_kept.str.startswith("1 2 3").all()                    # "the same three targets are always kept"
    assert (o.campaign_from_today_lapsing_4_5_pct < 1).all()               # "no lapsing group gets in"
    assert (o.groups_kept.str.contains("7")).sum() == 2                    # "under two of the three other definitions"
    t = pd.read_csv(D1 / "tenure_check.csv").set_index("who")
    rm, kp = t.iloc[0], t.iloc[1]
    assert "removed" in t.index[0] and "kept" in t.index[1]
    assert rm.two_days_pct < kp.two_days_pct and rm.median_weeks_since_last < kp.median_weeks_since_last
    assert rm.online_only_pct > kp.online_only_pct and rm.median_age < kp.median_age
    assert 28 <= rm.first_seen_in_last_13_weeks_pct <= 34                  # "almost a third"
    bg = pd.read_csv(D / "backtest_bgnbd.csv").set_index("what").value
    assert float(bg["AUC BG/NBD expected purchase days"]) > float(bg["AUC weeks since last purchase (today's rule)"])   # "a little better"
    assert float(bg["AUC BG/NBD probability still active"]) < float(bg["AUC weeks since last purchase (today's rule)"])
    assert float(bg["AUC overdue against own rhythm (lower = more likely)"]) < float(bg["AUC weeks since last purchase (today's rule)"])
    assert float(bg["list: same size, highest BG/NBD among usual price: bought again %"]) > float(bg["list: plain rules (warm, usual price): bought again %"])
    dx = pd.read_csv(D / "detectable_extra.csv")
    assert dx.detectable_pp.iloc[0] > 2                                    # "a club offer will probably add less than that"


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for k, v in tests:
        try:
            v()
            print(f"PASS  {k}")
        except Exception:
            failed += 1
            print(f"FAIL  {k}\n{traceback.format_exc()}")
    print(f"\n{len(tests) - failed} of {len(tests)} report-number checks passed")
    sys.exit(1 if failed else 0)
