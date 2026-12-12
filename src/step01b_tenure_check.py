"""Step 1 check - who does the last rule ("bought at least once in the year before", i.e. a customer for over 12
months) take out, and are they different from the members it keeps?

The data starts on 2018-09-20, so "a customer for over 12 months" can only mean "bought at least once between
2018-09-20 and 2019-09-24". The members it removes first appear in the data in the last 12 months: mostly new
customers, but also older members who bought nothing in 2018-19 (the data cannot tell these two apart).
Compared on the same 12 months (2019-09-25 .. 2020-09-22): purchase days, weeks since the last purchase, channel,
department, age, and when they first appeared.
Output: outputs/steps1-3/tenure_check.csv
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "steps1-3"
MERGED = (ROOT / "data" / "merged.parquet").as_posix()
CUST = (ROOT / "data" / "customers.csv").as_posix()
END = pd.Timestamp("2020-09-22")
START = END - pd.Timedelta(weeks=52)

con = duckdb.connect()
con.execute("PRAGMA threads=8")
con.execute(f"""CREATE TABLE c AS SELECT customer_id, age FROM read_csv('{CUST}')
                WHERE club_member_status = 'ACTIVE' AND FN = 1 AND Active = 1""")
con.execute(f"""CREATE TABLE b AS SELECT customer_id, min(t_dat) first_purchase,
                       count(DISTINCT t_dat) FILTER (WHERE t_dat > TIMESTAMP '{START}') days12
                FROM '{MERGED}' GROUP BY 1""")
con.execute(f"""CREATE TABLE r AS SELECT c.customer_id, c.age, b.first_purchase, b.days12,
                       b.first_purchase <= TIMESTAMP '{START}' AS kept
                FROM c JOIN b USING (customer_id) WHERE b.days12 BETWEEN 1 AND 2""")
w = con.execute(f"""
    SELECT r.customer_id, any_value(r.kept) kept, any_value(r.age) age, any_value(r.days12) days12,
           any_value(r.first_purchase) first_purchase,
           date_diff('day', max(m.t_dat), TIMESTAMP '{END}') / 7.0 weeks_since_last,
           avg((m.sales_channel_id = 2)::INT) online_share,
           avg((m.index_group_name = 'Ladieswear')::INT) ladies, avg((m.index_group_name = 'Divided')::INT) divided
    FROM r JOIN '{MERGED}' m USING (customer_id) WHERE m.t_dat > TIMESTAMP '{START}' GROUP BY 1""").df()
w["first_purchase"] = pd.to_datetime(w.first_purchase)
rows = []
for kept, x in w.groupby("kept"):
    q = (x.first_purchase - START).dt.days / 7
    rows.append(dict(who="kept (bought in the year before)" if kept else "removed (first seen in the last 12 months)",
                     customers=len(x), two_days_pct=round(100 * (x.days12 == 2).mean(), 1),
                     median_weeks_since_last=round(x.weeks_since_last.median(), 1),
                     over_26_weeks_pct=round(100 * (x.weeks_since_last > 26).mean(), 1),
                     online_only_pct=round(100 * (x.online_share == 1).mean(), 1),
                     ladieswear_pct=round(100 * x.ladies.mean(), 1), divided_pct=round(100 * x.divided.mean(), 1),
                     median_age=round(x.age.median(), 1),
                     first_seen_in_last_13_weeks_pct=round(100 * (q > 39).mean(), 1) if not kept else None))
out = pd.DataFrame(rows)
out.to_csv(OUT / "tenure_check.csv", index=False)
print(out.T.to_string())
