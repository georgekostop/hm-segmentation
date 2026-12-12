"""Step 9: what does each group buy? (the evidence behind the Step 10 messages)

For every group: the product types its members bought in the 12 months before the reference date, as a share of
the group's pieces, against the same share over the whole pool ("x pool"), and the season of those pieces.
Only product types that make up at least 2% of a group's pieces are kept, so the ratios rest on enough pieces.
Output: outputs/steps4-10/what_they_buy.csv (group, product_type, pieces, share_pct, pool_share_pct, x_pool),
        outputs/steps4-10/what_they_buy_season.csv (group, season, share_pct)
"""
import os
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs" / "steps4-10"
MERGED = os.environ.get("HM_MERGED", (ROOT / "data" / "merged.parquet").as_posix())
END = pd.Timestamp(os.environ.get("HM_END", "2020-09-22"))
K = int((D / "k_chosen.txt").read_text())
lab = pd.read_parquet(D / "kmeans_labels.parquet")[[f"k{K}"]].rename(columns={f"k{K}": "grp"}).reset_index()
lab.columns = ["customer_id", "grp"]

con = duckdb.connect()
con.register("lab", lab)
t = con.execute(f"""SELECT grp, product_type_name AS product_type, month(t_dat) AS m, count(*) AS pieces
                    FROM '{MERGED}' JOIN lab USING (customer_id)
                    WHERE t_dat > TIMESTAMP '{END - pd.Timedelta(weeks=52)}' AND t_dat <= TIMESTAMP '{END}'
                    GROUP BY 1, 2, 3""").df()

by = t.groupby(["grp", "product_type"]).pieces.sum().reset_index()
by["share_pct"] = 100 * by.pieces / by.groupby("grp").pieces.transform("sum")
pool = t.groupby("product_type").pieces.sum()
pool = (100 * pool / pool.sum()).rename("pool_share_pct")
by = by.join(pool, on="product_type")
by["x_pool"] = by.share_pct / by.pool_share_pct
by = by[by.share_pct >= 2].sort_values(["grp", "share_pct"], ascending=[True, False])
by = by.rename(columns={"grp": "group"}).round({"share_pct": 1, "pool_share_pct": 1, "x_pool": 2})
by.to_csv(D / "what_they_buy.csv", index=False)

season = t.assign(season=pd.cut(t.m, [0, 2, 5, 8, 11, 12], labels=["winter", "spring", "summer", "autumn", "winter2"],
                                 ordered=False).astype(str).replace("winter2", "winter"))
s = season.groupby(["grp", "season"]).pieces.sum()
s = (100 * s / s.groupby(level=0).transform("sum")).round(1).rename("share_pct").reset_index().rename(columns={"grp": "group"})
s.to_csv(D / "what_they_buy_season.csv", index=False)

pd.set_option("display.width", 200)
names = pd.read_csv(D / "names.csv").set_index("group").name
for g in sorted(by.group.unique()):
    print(f"\n{g}. {names[g]}")
    print(by[by.group == g].head(8).to_string(index=False))
    print(s[s.group == g].to_string(index=False))
