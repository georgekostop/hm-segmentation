"""Idea 6 (manual) - Step 9: Describe the groups.
Profile per group: size, medians for amounts (the manual: medians, a few big buyers pull averages up), shares
of customers for yes/no facts, the describe-only columns from Step 4, and the Step 8 overlap. Names are plain
descriptions of what members do (NAMES below, written after reading the printed profile).
Output: outputs/steps4-10/group_profiles.csv, group_top_products.csv, segments.csv
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "outputs" / "steps1-3", ROOT / "outputs" / "steps4-10"
K = int((OUT / "k_chosen.txt").read_text())
NAMES = {}
if (OUT / "names.csv").exists():
    NAMES = pd.read_csv(OUT / "names.csv", index_col=0).name.to_dict()

f = pd.read_parquet(SRC / "candidates.parquet")
g = pd.read_parquet(OUT / "kmeans_labels.parquet")[f"k{K}"].rename("group")
f = f.join(g)
jac = pd.read_csv(OUT / "stability_groups.csv").query("k == @K").set_index("group").mean_jaccard


def profile(m):
    return {
        "customers": len(m), "share_pct": 100 * len(m) / len(f),
        "items (median)": m["items"].median(),
        "avg item price x pool median": m.avg_item_price.median() / f.avg_item_price.median(),
        "bought on markdown, % items": 100 * m.markdown_share.mean(),
        "buys only on markdown, % cust": 100 * (m.markdown_share >= .99).mean(),
        "online, % items": 100 * m.online_share.mean(),
        "online only, % cust": 100 * (m.online_share == 1).mean(),
        "store only, % cust": 100 * (m.online_share == 0).mean(),
        "Ladieswear, % items": 100 * m.ladieswear_share.mean(),
        "Divided, % items": 100 * m.divided_share.mean(),
        "weeks since last (median)": m.weeks_since_last.median(),
        "last bought within 26 weeks, % cust": 100 * (m.weeks_since_last <= 26).mean(),
        "last bought > 36 weeks ago, % cust": 100 * (m.weeks_since_last > 36).mean(),
        "purchase days year before (median)": m.days_before.median(),
        "[describe] 2 purchase days, % cust": 100 * (m.purchase_days == 2).mean(),
        "[describe] age (median)": m.age.median(),
        "[describe] Menswear, % items": 100 * m.menswear_share.mean(),
        "[describe] Kids, % items": 100 * m.children_share.mean(),
        "[describe] product groups (median)": m.n_product_groups.median(),
    }


rows = {k: profile(m) for k, m in f.groupby("group")}
rows["all"] = profile(f)
p = pd.DataFrame(rows)
p.loc["overlap (Step 8)"] = [jac.get(k, float("nan")) for k in p.columns]
p.loc["name"] = [NAMES.get(k, "all customers" if k == "all" else f"group {k}") for k in p.columns]
p.to_csv(OUT / "group_profiles.csv")
pd.set_option("display.width", 300, "display.max_columns", 20)
print(p.T.drop(columns="name").round(1).to_string())

con = duckdb.connect()
con.register("g", g.reset_index())
top = con.execute(f"""
    WITH t AS (SELECT t.quantity, g."group", a.product_type_name
               FROM '{(SRC / 'transactions_clean.parquet').as_posix()}' t JOIN g USING (customer_id)
               JOIN (SELECT DISTINCT article_id, product_type_name FROM '{(ROOT / 'data' / 'merged.parquet').as_posix()}') a
               USING (article_id) WHERE t.t_dat > TIMESTAMP '2019-09-24')
    SELECT "group", product_type_name, sum(quantity) / sum(sum(quantity)) OVER (PARTITION BY "group") AS share,
           row_number() OVER (PARTITION BY "group" ORDER BY sum(quantity) DESC) AS rnk
    FROM t GROUP BY 1, 2 QUALIFY rnk <= 4 ORDER BY 1, rnk""").df()
top.to_csv(OUT / "group_top_products.csv", index=False)
for k, t in top.groupby("group"):
    print(f"  group {k}: " + ", ".join(f"{r.product_type_name} {r.share:.0%}" for r in t.itertuples()))
seg = pd.DataFrame({"group": g, "name": g.map(lambda k: NAMES.get(k, f"group {k}"))})
seg.to_csv(OUT / "segments.csv")
