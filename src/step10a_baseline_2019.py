"""Step 10 input - what rare shoppers did by themselves one year earlier (the baseline for the test).

Reference date 2019-09-24 (same season as 2020-09-22). ACTIVE, reachable members with 1-2 purchase days in the
52 weeks before -> share who bought again within the next 8 weeks, split by the Step 1 target conditions:
channel (>= half the pieces online), still warm (last purchase <= 26 weeks before), usual price (< half the pieces
on markdown). ("Customer > 12 months" cannot be checked: the data starts 2018-09-20.)

Cleaning in the spirit of Step 3, over ALL customers, but simpler (it is a baseline, not the analysed pool):
the tenure condition cannot be applied, and bulk buyers are removed by a per-day rule, not Step 3's 12-month rule:
  * empty FN / Active = 0 (not subscribed); reachable = ACTIVE club member, FN = 1, Active = 1
  * contradictory newsletter/club fields are removed (FN = 1 but frequency NONE, or the reverse; LEFT CLUB but subscribed)
  * bulk buyers are removed (> 10 units of one article in a day, or > 50 items in a day)
  * identical transaction rows are units of the same purchase -> collapsed into a quantity
  * markdown = price < 80% of the article's median price
Reads:  data/merged.parquet, data/customers.csv
Output: outputs/steps4-10/baseline_2019.csv
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
MERGED = (ROOT / "data" / "merged.parquet").as_posix()
R = pd.Timestamp("2019-09-24")
START, END = R - pd.Timedelta(weeks=52), R + pd.Timedelta(weeks=8)

# ---- customers: reachable and not contradictory
c = pd.read_csv(ROOT / "data" / "customers.csv", usecols=["customer_id", "FN", "Active", "club_member_status", "fashion_news_frequency"])
c["FN"] = c.FN.fillna(0)
c["Active"] = c.Active.fillna(0)
c["club_member_status"] = c.club_member_status.fillna("UNKNOWN")
contradiction = (((c.FN == 1) & (c.fashion_news_frequency == "NONE"))
                 | ((c.FN == 0) & c.fashion_news_frequency.isin(["Regularly", "Monthly"]))
                 | ((c.club_member_status == "LEFT CLUB") & ((c.FN == 1) | (c.Active == 1))))
reach = set(c.customer_id[(c.club_member_status == "ACTIVE") & (c.FN == 1) & (c.Active == 1) & ~contradiction])

# ---- transactions: collapse duplicates, flag bulk buyers (over the whole 2 years), keep the window
con = duckdb.connect()
con.execute(f"""CREATE TABLE t AS SELECT t_dat, customer_id, article_id, price, sales_channel_id, count(*) AS quantity
                FROM '{MERGED}' GROUP BY ALL""")
bulk = set(con.execute("""
    SELECT customer_id FROM (SELECT customer_id, t_dat, article_id, sum(quantity) q FROM t GROUP BY ALL) WHERE q > 10
    UNION SELECT customer_id FROM (SELECT customer_id, t_dat, sum(quantity) q FROM t GROUP BY ALL) WHERE q > 50""").df().customer_id)
w = con.execute(f"""
    WITH med AS (SELECT article_id, median(price) AS med FROM t GROUP BY 1)
    SELECT t.t_dat, t.customer_id, t.price, t.sales_channel_id, t.quantity, med.med
    FROM t JOIN med USING (article_id)
    WHERE t.t_dat > DATE '{START.date()}' AND t.t_dat <= DATE '{END.date()}'""").df()
w["t_dat"] = pd.to_datetime(w.t_dat)
before = w[w.t_dat <= R]
days = before.groupby("customer_id").t_dat.nunique()
ids = set(days.index[days.between(1, 2)]) & (reach - bulk)
before = before[before.customer_id.isin(ids)]
q, g = before.quantity, before.customer_id
b = pd.DataFrame({"online": ((before.sales_channel_id == 2) * q).groupby(g).sum() / q.groupby(g).sum(),
                  "markdown": ((before.price < 0.8 * before.med) * q).groupby(g).sum() / q.groupby(g).sum(),
                  "weeks_since_last": (R - before.groupby(g).t_dat.max()).dt.days / 7})
after = w[(w.t_dat > R) & w.customer_id.isin(ids)].groupby("customer_id").t_dat.nunique()
b["bought_8w"] = after.reindex(b.index).fillna(0) > 0
b["channel"] = np.where(b.online >= .5, "online", "store")
b["warm"] = np.where(b.weeks_since_last <= 26, "warm (<= 26 wk)", "cold (> 26 wk)")
b["price"] = np.where(b.markdown < .5, "usual price", "mostly sale")
rows = []
for keys, d in [(("all", "all", "all"), b)] + list(b.groupby(["channel", "warm", "price"])):
    rows.append(dict(channel=keys[0], warm=keys[1], price=keys[2], customers=len(d), bought_8w=d.bought_8w.mean()))
out = pd.DataFrame(rows)
out.to_csv(ROOT / "outputs" / "steps4-10" / "baseline_2019.csv", index=False)
print(out.round(3).to_string(index=False))
