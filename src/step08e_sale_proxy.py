"""Extra check A8 - does the result rest on how "bought on sale" is measured?

markdown_share (Step 4) counts a piece as bought on sale when its price is under 0.8 x the article's median price
over the two years. That is a proxy: the data has no "sale" flag. Two weak points: an article sold mostly on sale has
a low median, and a lasting price change counts as a sale. So the column is rebuilt four ways and everything after
it is run again unchanged (Step 5 preparation, k-means with K groups and 50 starts, the Step 10 group rule and
customer filters):
  0.7 x median   stricter (30% off)
  0.8 x median   today's definition
  0.9 x median   looser (10% off)
  0.8 x usual    usual price = the article's 75th-percentile price, a "full price" less pulled down by sales
Compared with today: are the customers in the same groups (ARI), are the same groups kept, how many customers are on
the campaign list and how many of them are the same people.
Output: outputs/steps4-10/sale_proxy.csv
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
D, S13 = ROOT / "outputs" / "steps4-10", ROOT / "outputs" / "steps1-3"
MERGED = (ROOT / "data" / "merged.parquet").as_posix()
END = pd.Timestamp("2020-09-22")
START = END - pd.Timedelta(weeks=52)
K = int((D / "k_chosen.txt").read_text())
WARM, SALE = 26, 0.5
f0 = pd.read_parquet(D / "features_form.parquet")
lab0 = pd.read_parquet(D / "kmeans_labels.parquet").loc[f0.index, f"k{K}"].to_numpy()
camp0 = set(pd.read_csv(D / "campaign_list.csv").customer_id)
dec0 = pd.read_csv(D / "decisions.csv").set_index("group")

con = duckdb.connect()
con.execute("PRAGMA threads=8")
con.execute(f"CREATE TABLE pool AS SELECT customer_id FROM read_csv('{(S13 / 'pool_clean.csv').as_posix()}')")
con.execute(f"""CREATE TABLE p AS SELECT article_id, median(price) med, quantile_cont(price, 0.75) usual
                FROM '{MERGED}' GROUP BY 1""")
VARIANTS = [("0.7 x median", "0.7 * p.med"), ("0.8 x median (today)", "0.8 * p.med"),
            ("0.9 x median", "0.9 * p.med"), ("0.8 x usual price", "0.8 * p.usual")]
sel = ", ".join(f"sum(t.quantity * ((t.price_flag = 'low' OR t.price < {e})::INT)) / sum(t.quantity) AS v{i}"
                for i, (_, e) in enumerate(VARIANTS))
md = con.execute(f"""SELECT t.customer_id, {sel}
                     FROM '{(S13 / 'transactions_clean.parquet').as_posix()}' t JOIN pool USING (customer_id)
                     JOIN p USING (article_id) WHERE t.t_dat > TIMESTAMP '{START}' GROUP BY 1""").df().set_index("customer_id")
md = md.reindex(f0.index)


def prepare(x):
    x = x.copy()
    x[["items", "days_before"]] = np.log1p(x[["items", "days_before"]])
    x["avg_item_price"] = np.log(x["avg_item_price"])
    return (x - x.min()) / (x.max() - x.min())


def decide(x, lab):
    g = x.assign(g=lab).groupby("g")
    d = pd.DataFrame(dict(warm=g.weeks_since_last.apply(lambda w: (w <= WARM).mean()), sale=g.markdown_share.mean(),
                          online=g.online_share.mean()))
    d["keep"] = (d.warm >= .5) & (d.sale < SALE)
    d["channel"] = np.where(d.online >= .5, "online", "store")
    return d


C0 = prepare(f0).groupby(lab0).mean().sort_index().to_numpy()       # today's centres, for naming the new groups
rows = []
for i, (name, _) in enumerate(VARIANTS):
    f = f0.assign(markdown_share=md[f"v{i}"].to_numpy())
    Z = prepare(f)
    lab = KMeans(K, n_init=50, random_state=42).fit(Z.values).labels_ + 1
    C = Z.groupby(lab).mean().sort_index().to_numpy()
    r_, c_ = linear_sum_assignment(np.linalg.norm(C0[:, None] - C[None], axis=2))
    named = np.zeros_like(lab)
    for a, b in zip(r_, c_):
        named[lab == b + 1] = a + 1                                     # each new group gets the nearest old group's number
    d = decide(f, named)
    kept = d.index[d.keep]
    on = d.loc[named, "channel"].to_numpy() == "online"
    m = (np.isin(named, kept) & (f.weeks_since_last <= WARM).to_numpy() & (f.markdown_share < SALE).to_numpy()
         & np.where(on, f.online_share >= .5, f.online_share < .5))
    camp = set(f.index[m])
    rows.append(dict(definition=name, mean_sale_share=round(f.markdown_share.mean(), 3),
                     nothing_on_sale_pct=round(100 * (f.markdown_share == 0).mean(), 1),
                     ari_vs_today=round(adjusted_rand_score(lab0, named), 3), groups_kept=" ".join(map(str, kept)),
                     same_groups_kept=list(kept) == list(dec0.index[dec0.decision == "keep"]), campaign=len(camp),
                     same_people_jaccard=round(len(camp & camp0) / len(camp | camp0), 3),
                     **{f"campaign_from_today_{k}_pct": round(100 * np.isin(lab0[m], v).mean(), 1)
                        for k, v in [("targets_1_3", [1, 2, 3]), ("divided_6_7", [6, 7]), ("lapsing_4_5", [4, 5]),
                                     ("sale_hunters_8_9", [8, 9])]}))
    for g in kept:                                                       # what each kept group looks like
        x = f[named == g]
        print(f"   kept {g}: n={len(x):,} online {x.online_share.mean():.2f} ladies {x.ladieswear_share.mean():.2f} "
              f"divided {x.divided_share.mean():.2f} sale {x.markdown_share.mean():.2f} median weeks {x.weeks_since_last.median():.0f}")
    print(rows[-1])
out = pd.DataFrame(rows)
out.to_csv(D / "sale_proxy.csv", index=False)
print(out.to_string(index=False))
