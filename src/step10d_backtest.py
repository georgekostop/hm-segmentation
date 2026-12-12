"""Step 10 check - a backtest: did the groups really buy differently afterwards?

The real reference date (2020-09-22) is the last day of the data, so what customers did next is unknown. So we
go back 8 weeks and pretend "today" is 2020-07-28:
  1. the data is cut at 2020-07-28 (nothing after it is visible);
  2. Steps 1, 3, 4, 5 and 6 run unchanged on the cut data (same rules, same cleaning, same columns);
  3. k-means (K groups, 50 starts) is fitted ONLY on those customers, as Step 6 does. Each of its groups is matched
     one-to-one to today's group with the nearest centre, which only lends it a name. Its Step 10 decision is made
     again from its OWN members with the written rule (keep if at least half bought within 26 weeks and the members'
     average sale share is under one half; channel = the one most members use); the rule gives today's decisions on today's
     groups. The Step 10 filters are applied, which gives the campaign list as it would have looked that day.
     Nothing fitted or decided after 2020-07-28 decides who is in which group or which groups are kept;
  4. the hidden 8 weeks (2020-07-29 .. 2020-09-22) are opened: who really bought again, and on how many days, by group?
No campaign ran in those weeks, so this measures what customers did BY THEMSELVES (the baseline), not the effect
of a campaign; only the test in Step 10 can measure that.
Also: today's model placed on the same customers, compared with the refit (do the same groups come back?), and the
timing of purchases (season, weekends, spring 2020 closures, gap between the two days).
And a buying-rhythm model (BG/NBD, Fader, Hardie & Lee 2005) fitted only on purchases up to 2020-07-28: does a
member's own rhythm say who buys again better than weeks since the last purchase?

Output: outputs/steps4-10/backtest_outcome.csv, backtest_stability.csv, backtest_decisions.csv, backtest_timing.csv,
        timing_profile.csv, backtest_bgnbd.csv
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, roc_auc_score

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs" / "steps4-10"
MERGED = (ROOT / "data" / "merged.parquet").as_posix()
REF, HORIZON, END = pd.Timestamp("2020-07-28"), pd.Timestamp("2020-09-22"), pd.Timestamp("2020-09-22")
K = int((D / "k_chosen.txt").read_text())
names = pd.read_csv(D / "names.csv").set_index("group").name
dec = pd.read_csv(D / "decisions.csv").set_index("group")
WARM, SALE = 26, 0.5                                   # the Step 10 customer filters

# ---------------------------------------------------------------- 1-2. Steps 1-6 on data cut at the backtest date
tmp = Path(tempfile.mkdtemp(prefix="hm_backtest_"))
try:
    cut = (tmp / "merged_cut.parquet").as_posix()
    duckdb.sql(f"COPY (SELECT * FROM '{MERGED}' WHERE t_dat <= TIMESTAMP '{REF}') TO '{cut}' (FORMAT parquet)")
    for sub in ("steps1-3", "steps4-10"):
        (tmp / "outputs" / sub).mkdir(parents=True)
    env = dict(os.environ, HM_END=str(REF.date()), HM_MERGED=cut, HM_OUTPUTS=str(tmp / "outputs"), PYTHONIOENCODING="utf-8")
    for s in ["step01_decide", "step03_clean", "step04a_build_columns", "step04c_choose_columns", "step05_prepare", "step06_kmeans"]:
        r = subprocess.run([sys.executable, str(ROOT / "src" / f"{s}.py")], env=env, capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            sys.exit(f"{s} failed on the backtest data:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        print(f"backtest {s}: done")
    BD = tmp / "outputs" / "steps4-10"
    f_bt = pd.read_parquet(BD / "features_form.parquet")
    lab_bt = pd.read_parquet(BD / "kmeans_labels.parquet").loc[f_bt.index, f"k{K}"].to_numpy()
    cent_bt = pd.read_csv(BD / "kmeans_centres.csv").query("k == @K").sort_values("group")
    pool_funnel = pd.read_csv(tmp / "outputs" / "steps1-3" / "funnel.csv")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print(pool_funnel.to_string(index=False))

# ---------------------------------------------------------------- 3. today's model applied to the backtest customers
f_now = pd.read_parquet(D / "features_form.parquet")
cols = pd.read_parquet(D / "features_prepared.parquet").columns.tolist()


def logs(x):
    x = x[cols].copy()
    x[["items", "days_before"]] = np.log1p(x[["items", "days_before"]])
    x["avg_item_price"] = np.log(x["avg_item_price"])
    return x


L_now, L_bt = logs(f_now), logs(f_bt)
mn, mx = L_now.min(), L_now.max()
Z = ((L_bt - mn) / (mx - mn)).clip(0, 1).to_numpy()
C = pd.read_csv(D / "kmeans_centres.csv").query("k == @K").sort_values("group")[cols].to_numpy()
group = np.argmin(((Z[:, None] - C[None]) ** 2).sum(2), 1) + 1

# do the same groups come back? backtest centres moved to today's scale, matched one-to-one
Cb = ((cent_bt[cols].to_numpy() * (L_bt.max() - L_bt.min()).to_numpy() + L_bt.min().to_numpy()) - mn.to_numpy()) / (mx - mn).to_numpy()
dist = np.linalg.norm(C[:, None] - Cb[None], axis=2)
r_, c_ = linear_sum_assignment(dist)
jac = [((group == i + 1) & (lab_bt == j + 1)).sum() / ((group == i + 1) | (lab_bt == j + 1)).sum() for i, j in zip(r_, c_)]
ari = adjusted_rand_score(group, lab_bt)
both = len(f_bt.index.intersection(f_now.index))
group_bt = np.zeros(len(lab_bt), int)              # the cutoff-only groups, named after today's matched group
for i, j in zip(r_, c_):
    group_bt[lab_bt == j + 1] = i + 1
stab = pd.DataFrame(dict(group=np.arange(1, K + 1), name=names.values, jaccard_refit_vs_today=np.round(jac, 3)))
stab.attrs = {}
pd.concat([stab, pd.DataFrame([dict(group=0, name=f"ARI refit vs today's model; customers {len(f_bt)}; also in today's pool {both}",
                                    jaccard_refit_vs_today=round(ari, 3))])]).to_csv(D / "backtest_stability.csv", index=False)
print(f"\nbacktest customers {len(f_bt):,} (today {len(f_now):,}, in both {both:,}); refit vs today's model ARI {ari:.3f}; "
      f"matched-group Jaccard {min(jac):.2f}-{max(jac):.2f}")

# ---------------------------------------------------------------- 3b. Step 10 group decisions, by a written rule
def decide(x, lab):
    """keep a group if at least half its members bought within WARM weeks and its average sale share is under SALE"""
    g = x.assign(g=lab).groupby("g")
    d = pd.DataFrame(dict(warm_share=g.weeks_since_last.apply(lambda w: (w <= WARM).mean()),
                          sale_share=g.markdown_share.mean(), online=g.online_share.mean()))
    d["decision"] = np.where((d.warm_share >= .5) & (d.sale_share < SALE), "keep", "knock out")
    d["channel"] = np.where(d.online >= .5, "online", "store")
    return d


lab_now = pd.read_parquet(D / "kmeans_labels.parquet").loc[f_now.index, f"k{K}"].to_numpy()
rule_now = decide(f_now, lab_now)
same = (rule_now.decision == dec.decision.reindex(rule_now.index)).all() and (rule_now.channel == dec.channel.reindex(rule_now.index)).all()
dec_bt = decide(f_bt, group_bt)
dd = pd.DataFrame(dict(group=dec_bt.index, name=names.reindex(dec_bt.index).values,
                       today_decision=dec.decision.reindex(dec_bt.index).values, today_channel=dec.channel.reindex(dec_bt.index).values,
                       rule_on_today=rule_now.decision.reindex(dec_bt.index).values,
                       cutoff_warm_pct=(100 * dec_bt.warm_share).round(1).values, cutoff_sale_pct=(100 * dec_bt.sale_share).round(1).values,
                       cutoff_decision=dec_bt.decision.values, cutoff_channel=dec_bt.channel.values))
dd.to_csv(D / "backtest_decisions.csv", index=False)
print(f"\nrule reproduces today's decisions on today's groups: {same}")
print(dd.to_string(index=False))

# ---------------------------------------------------------------- 4. the hidden 8 weeks
con = duckdb.connect()
con.register("ids", pd.DataFrame({"customer_id": f_bt.index}))
o = con.execute(f"""SELECT customer_id, count(DISTINCT t_dat) days8 FROM '{MERGED}' JOIN ids USING (customer_id)
                    WHERE t_dat > TIMESTAMP '{REF}' AND t_dat <= TIMESTAMP '{HORIZON}' GROUP BY 1""").df().set_index("customer_id")
df = f_bt.assign(group=group_bt, days8=o.days8.reindex(f_bt.index).fillna(0).to_numpy())
df["bought"] = (df.days8 > 0).astype(int)
online = dec_bt.loc[df.group, "channel"].to_numpy() == "online"
df["kept_group"] = dec_bt.loc[df.group, "decision"].eq("keep").to_numpy()
df["rules"] = (df.weeks_since_last <= WARM) & (df.markdown_share < SALE)
df["campaign"] = df.kept_group & df.rules & np.where(online, df.online_share >= .5, df.online_share < .5)


def wilson(k, n, z=1.96):
    p, den = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def row(label, x, kind, decision=""):
    lo, hi = wilson(x.bought.sum(), len(x))
    return dict(kind=kind, label=label, decision=decision, customers=len(x), bought_again_pct=round(100 * x.bought.mean(), 1),
                ci_low=round(lo, 1), ci_high=round(hi, 1), two_plus_days_pct=round(100 * (x.days8 >= 2).mean(), 1),
                mean_days=round(x.days8.mean(), 3))


rows = [row(f"{g}. {names[g]}", x, "group", dec_bt.loc[g, "decision"]) for g, x in df.groupby("group")]
rows += [row("Campaign list (kept groups + filters)", df[df.campaign], "list"),
         row("Plain rules (warm and usual price)", df[df.rules], "list"),
         *[row(f"{g}. {names[g]}: campaign customers", x, "campaign_group") for g, x in df[df.campaign].groupby("group")],
         row("Knocked-out groups", df[~df.kept_group], "list"),
         row(f"Beyond the {WARM}-week line (all groups)", df[df.weeks_since_last > WARM], "beyond"),
         row(f"Beyond the line: {WARM}-36 weeks", df[(df.weeks_since_last > WARM) & (df.weeks_since_last <= 36)], "beyond"),
         row("Beyond the line: over 36 weeks", df[df.weeks_since_last > 36], "beyond"),
         row("All backtest customers", df, "list")]
out = pd.DataFrame(rows)
rate = df.groupby("group").bought.transform("mean")
auc = dict(groups=roc_auc_score(df.bought, rate), weeks_since_last=roc_auc_score(df.bought, -df.weeks_since_last))
out = pd.concat([out, pd.DataFrame([dict(kind="auc", label=k, bought_again_pct=round(v, 3)) for k, v in auc.items()])])
out.to_csv(D / "backtest_outcome.csv", index=False)
print("\nBought again within 8 weeks after 2020-07-28:")
print(out.to_string(index=False))


# ---------------------------------------------------------------- 5. buying rhythm: BG/NBD
# Each member buys at their own rate while "alive" and may drop out after any purchase (Fader, Hardie & Lee 2005).
# Inputs per member, from the first purchase in the data (2018-09-20) up to 2020-07-28 only, in weeks:
#   x = purchase days after the first one, t_x = weeks from first to last purchase day, T = weeks from first day to 2020-07-28
# The four parameters are fitted by maximum likelihood on these customers; the outcome is never used in the fit.
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1

h = con.execute(f"""SELECT customer_id, count(DISTINCT t_dat) - 1 x, date_diff('day', min(t_dat), max(t_dat)) / 7.0 tx,
                           date_diff('day', min(t_dat), TIMESTAMP '{REF}') / 7.0 T
                    FROM '{MERGED}' JOIN ids USING (customer_id) WHERE t_dat <= TIMESTAMP '{REF}' GROUP BY 1""").df()
h = h.set_index("customer_id").reindex(df.index)
x, tx, T = h.x.to_numpy(float), h.tx.to_numpy(float), h["T"].to_numpy(float)


def nll(lp):
    r, al, a, b = np.exp(lp)
    A1 = gammaln(r + x) - gammaln(r) + r * np.log(al)
    A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    A3 = -(r + x) * np.log(al + T)
    A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(al + tx), -np.inf)
    return -(A1 + A2 + np.logaddexp(A3, A4)).sum()


fit = minimize(nll, np.log([1, 10, 1, 1]), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-6))
r, al, a, b = np.exp(fit.x)
odds = np.where(x > 0, a / (b + x - 1) * ((al + T) / (al + tx)) ** (r + x), 0)
p_alive = 1 / (1 + odds)
w = 8.0                                                    # the hidden 8 weeks
expected = ((a + b + x - 1) / (a - 1) * (1 - ((al + T) / (al + T + w)) ** (r + x) * hyp2f1(r + x, b + x, a + b + x - 1, w / (al + T + w)))
            / (1 + odds))
overdue = df.weeks_since_last.to_numpy() / np.where(x > 0, tx / np.maximum(x, 1), np.nan)   # weeks since last / own usual gap
bg = [dict(what="fitted parameters r, alpha, a, b", value=f"{r:.3f}, {al:.2f}, {a:.3f}, {b:.3f}"),
      dict(what="converged", value=bool(fit.success)),
      dict(what="predicted purchase days per customer in the 8 weeks", value=round(float(expected.mean()), 3)),
      dict(what="actual purchase days per customer in the 8 weeks", value=round(float(df.days8.mean()), 3)),
      dict(what="AUC weeks since last purchase (today's rule)", value=round(roc_auc_score(df.bought, -df.weeks_since_last), 3)),
      dict(what="AUC BG/NBD expected purchase days", value=round(roc_auc_score(df.bought, expected), 3)),
      dict(what="AUC BG/NBD probability still active", value=round(roc_auc_score(df.bought, p_alive), 3)),
      dict(what="AUC overdue against own rhythm (lower = more likely)", value=round(roc_auc_score(df.bought, -np.nan_to_num(overdue, nan=np.nanmedian(overdue))), 3))]
# same-size lists: the plain rules (warm, usual price) against the members BG/NBD ranks highest among the usual-price ones
usual = (df.markdown_share < SALE).to_numpy()
n = int(df.rules.sum())
top = np.zeros(len(df), bool)
top[np.flatnonzero(usual)[np.argsort(-expected[usual])[:n]]] = True
beyond = (df.weeks_since_last > WARM).to_numpy()
for lab, m in [("list: plain rules (warm, usual price)", df.rules.to_numpy()), ("list: same size, highest BG/NBD among usual price", top),
               ("BG/NBD list members beyond the 26-week line", top & beyond), ("plain-rule members the BG/NBD list leaves out", df.rules.to_numpy() & ~top)]:
    bg.append(dict(what=f"{lab}: customers", value=int(m.sum())))
    bg.append(dict(what=f"{lab}: bought again %", value=round(100 * df.bought.to_numpy()[m].mean(), 1)))
bg = pd.DataFrame(bg)
bg.to_csv(D / "backtest_bgnbd.csv", index=False)
print("\nBG/NBD buying rhythm:")
print(bg.to_string(index=False))


# ---------------------------------------------------------------- timing of purchases
def timing(ref, ids):
    c = duckdb.connect()
    c.register("ids", pd.DataFrame({"customer_id": ids}))
    t = c.execute(f"""SELECT DISTINCT customer_id, t_dat FROM '{MERGED}' JOIN ids USING (customer_id)
                      WHERE t_dat > TIMESTAMP '{ref - pd.Timedelta(weeks=52)}' AND t_dat <= TIMESTAMP '{ref}'""").df()
    t["t_dat"] = pd.to_datetime(t.t_dat)
    m = t.t_dat.dt.month
    t["weekend"] = t.t_dat.dt.dayofweek >= 5
    t["sale_months"] = m.isin([1, 6, 7]) | ((m == 12) & (t.t_dat.dt.day >= 26))     # winter and summer sales
    t["same_season_last_year"] = (t.t_dat > ref - pd.Timedelta(weeks=52)) & (t.t_dat <= ref - pd.Timedelta(weeks=44))
    t["closure"] = (t.t_dat >= "2020-03-16") & (t.t_dat <= "2020-05-31")             # spring 2020 store closures
    a = t.groupby("customer_id").agg(weekend_share=("weekend", "mean"), sale_months_share=("sale_months", "mean"),
                                     same_season_last_year=("same_season_last_year", "max"), closure=("closure", "max"),
                                     first=("t_dat", "min"), last=("t_dat", "max"), n=("t_dat", "size"))
    a["gap_weeks"] = np.where(a.n == 2, (a["last"] - a["first"]).dt.days / 7, np.nan)
    a["last_month"] = a["last"].dt.month
    return a.reindex(ids)


tb = df.join(timing(REF, f_bt.index))
trows = []
for col, lab in [("same_season_last_year", "bought in the same 8 weeks a year earlier"), ("closure", "bought during the spring 2020 closures")]:
    for v, x in tb.groupby(col):
        trows.append(row(f"{lab}: {'yes' if v else 'no'}", x, col))
for col, bins, lab in [("sale_months_share", [-.01, 0, .5, 1], "purchase days in sale months"),
                       ("weekend_share", [-.01, 0, .5, 1], "purchase days at weekends"),
                       ("gap_weeks", [-1, 4, 13, 26, 53], "weeks between the two days")]:
    for iv, x in tb.groupby(pd.cut(tb[col], bins), observed=True):
        trows.append(row(f"{lab}: {iv}", x, col))
tt = pd.DataFrame(trows)
tt = pd.concat([tt, pd.DataFrame([dict(kind="auc", label="same season last year",
                                       bought_again_pct=round(roc_auc_score(tb.bought, tb.same_season_last_year.astype(int)), 3))])])
# do timing habits add anything once recency is known? 5-fold cross-validated AUC of a logistic regression on
# recency alone against recency + the timing habits (same customers, same folds)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
habits = ["sale_months_share", "weekend_share", "same_season_last_year", "closure", "two_days", "gap_weeks"]
M = tb.assign(two_days=(tb.n == 2).astype(int), gap_weeks=tb.gap_weeks.fillna(0),
              same_season_last_year=tb.same_season_last_year.astype(int), closure=tb.closure.astype(int))
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for lab, cols in [("cross-validated: recency alone", ["weeks_since_last"]),
                  ("cross-validated: recency + timing habits", ["weeks_since_last"] + habits)]:
    pr = cross_val_predict(LogisticRegression(max_iter=1000), M[cols].astype(float), M.bought, cv=cv, method="predict_proba")[:, 1]
    tt = pd.concat([tt, pd.DataFrame([dict(kind="auc", label=lab, bought_again_pct=round(roc_auc_score(M.bought, pr), 3))])])
tt.to_csv(D / "backtest_timing.csv", index=False)
print("\nTiming habits vs buying again:")
print(tt.to_string(index=False))

# timing profile of today's groups (for the message: when they last came)
tn = timing(END, f_now.index).join(pd.read_parquet(D / "kmeans_labels.parquet")[f"k{K}"].rename("group"))
prof = tn.groupby("group").agg(customers=("n", "size"), same_season_last_year_pct=("same_season_last_year", "mean"),
                               sale_months_share_pct=("sale_months_share", "mean"), weekend_share_pct=("weekend_share", "mean"),
                               bought_in_closure_pct=("closure", "mean"), median_gap_weeks=("gap_weeks", "median"),
                               usual_last_month=("last_month", lambda s: s.mode().iloc[0]))
for c in ["same_season_last_year_pct", "sale_months_share_pct", "weekend_share_pct", "bought_in_closure_pct"]:
    prof[c] = (100 * prof[c].astype(float)).round(1)
prof["median_gap_weeks"] = prof.median_gap_weeks.round(1)
prof.insert(0, "name", names)
prof.to_csv(D / "timing_profile.csv")
print("\nTiming profile of today's groups:")
print(prof.to_string())
