"""Idea 6 - Step 1: Decide what you want.

H&M wants a short list of customer types among active club members who rarely shop, a plain description
of each type, and one idea for how to get each type to buy more often.

Decision
  Find groups. Don't predict anything.
  Why: offers and campaigns are sent to groups of people, so H&M needs groups.
  A different task would be prediction, e.g. guessing whether a customer buys next month. That is not the ask.

Who is in scope (reference date 2020-09-22, last 12 months = 2019-09-24 (excl.) .. 2020-09-22):
  club_member_status == "ACTIVE"                 active club member
  1 or 2 purchase days in the last 12 months     "rarely shops" (distinct t_dat, not rows)
  FN == 1 and Active == 1                        reachable: newsletter + active account
  first purchase on or before 2019-09-24         a customer for > 12 months, so "rarely" is a habit, not newness

Evidence (printed and saved):
  E1  no column says what group a customer is in, or what the right answer is -> nothing to predict against
  E2  how many people are in scope -> too many for one-by-one, too many for one message
  E3  the people in scope are not all alike (channel, department, age, how long since last visit)
      -> one message for all would miss most of them; groups are needed

Reads:  customers.csv (all customers), data/merged.parquet (transactions joined to customers and articles)
Output: outputs/steps1-3/pool.csv, outputs/steps1-3/funnel.csv, outputs/steps1-3/evidence.csv
"""
import os
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("HM_OUTPUTS", ROOT / "outputs")) / "steps1-3"
OUT.mkdir(parents=True, exist_ok=True)
END = pd.Timestamp(os.environ.get("HM_END", "2020-09-22"))   # reference date; step10d_backtest.py sets an earlier one
START = END - pd.Timedelta(weeks=52)          # 2019-09-24, window is (START, END]
MERGED = os.environ.get("HM_MERGED", (ROOT / "data" / "merged.parquet").as_posix())
CUST = (ROOT / "data" / "customers.csv").as_posix()

con = duckdb.connect()
con.execute("PRAGMA threads=8")
evidence = []


def ev(code, what, value):
    evidence.append(dict(evidence=code, what=what, value=value))
    print(f"  {code}  {what:<62s} {value}")


# ---- E1: is there anything to predict? -------------------------------------------------------------
cols_c = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv('{CUST}')").fetchall()]
cols_m = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{MERGED}'").fetchall()]
print("E1  columns in the data")
print("    customers   :", ", ".join(cols_c))
print("    transactions:", ", ".join(cols_m[:5]))
print("    articles    :", ", ".join(cols_m[11:]))
label_like = [c for c in set(cols_c + cols_m) if any(k in c.lower() for k in ("segment", "cluster", "group_id", "label", "target", "score"))]
ev("E1", "columns that already give a customer's group or a target", label_like or "none")

# ---- the pool ----------------------------------------------------------------------------------------
con.execute(f"""CREATE TABLE c AS SELECT customer_id, club_member_status, FN, Active, age
                FROM read_csv('{CUST}')""")
con.execute(f"""CREATE TABLE b AS
    SELECT customer_id,
           count(DISTINCT t_dat) FILTER (WHERE t_dat > TIMESTAMP '{START}') AS days12,
           min(t_dat) AS first_purchase, max(t_dat) AS last_purchase
    FROM '{MERGED}' GROUP BY 1""")
con.execute("CREATE TABLE cb AS SELECT c.*, coalesce(b.days12, 0) days12, b.first_purchase, b.last_purchase FROM c LEFT JOIN b USING (customer_id)")

steps = [("All customers", "TRUE"),
         ("club_member_status == ACTIVE", "club_member_status = 'ACTIVE'"),
         ("1-2 purchase days in last 12 months", "days12 BETWEEN 1 AND 2"),
         ("reachable: FN == 1 and Active == 1", "FN = 1 AND Active = 1"),
         ("customer for > 12 months", f"first_purchase <= TIMESTAMP '{START}'")]
print("\nFunnel")
rows, cond = [], []
for name, w in steps:
    cond.append(w)
    n = con.execute(f"SELECT count(*) FROM cb WHERE {' AND '.join(cond)}").fetchone()[0]
    rows.append(dict(step=name, customers=n))
    print(f"  {name:45s} {n:>10,}")
pd.DataFrame(rows).to_csv(OUT / "funnel.csv", index=False)
con.execute(f"CREATE TABLE pool AS SELECT customer_id, days12, first_purchase, last_purchase FROM cb WHERE {' AND '.join(cond)}")
pool = con.execute("SELECT * FROM pool ORDER BY customer_id").df().set_index("customer_id")
pool.to_csv(OUT / "pool.csv")

# ---- E2: size ----------------------------------------------------------------------------------------
print("\nEvidence")
n_active = rows[1]["customers"]
ev("E2", "customers in scope", f"{len(pool):,}")
ev("E2", "share of active club members", f"{len(pool) / n_active:.1%}")
ev("E2", "active members with only 1-2 purchase days (before reach/tenure rules)",
   f"{rows[2]['customers']:,} ({rows[2]['customers'] / n_active:.0%})")

# ---- E3: are they all alike? -------------------------------------------------------------------------
con.execute(f"""CREATE TABLE w AS
    SELECT m.customer_id, m.sales_channel_id, m.index_group_name, m.age, m.t_dat
    FROM '{MERGED}' m JOIN pool USING (customer_id) WHERE m.t_dat > TIMESTAMP '{START}'""")
p = con.execute(f"""
    SELECT customer_id,
           avg((sales_channel_id = 2)::INT)                   AS online_share,
           mode(index_group_name)                             AS main_index_group,
           any_value(age)                                     AS age,
           date_diff('day', max(t_dat), TIMESTAMP '{END}') / 7.0 AS weeks_since_last
    FROM w GROUP BY 1""").df()
ch = pd.cut(p.online_share, [-0.01, 0.0, 0.99, 1.0], labels=["store only", "both", "online only"]).value_counts(normalize=True)
for k, v in ch.items():
    ev("E3", f"channel: {k}", f"{v:.0%}")
for k, v in p.main_index_group.value_counts(normalize=True).items():
    ev("E3", f"main department: {k}", f"{v:.0%}")
q = p.age.quantile([0.1, 0.5, 0.9])
ev("E3", "age 10% / median / 90%", f"{q.iloc[0]:.0f} / {q.iloc[1]:.0f} / {q.iloc[2]:.0f}  (missing {p.age.isna().mean():.1%})")
q = p.weeks_since_last.quantile([0.1, 0.5, 0.9])
ev("E3", "weeks since last purchase 10% / median / 90%", f"{q.iloc[0]:.0f} / {q.iloc[1]:.0f} / {q.iloc[2]:.0f}")

pd.DataFrame(evidence).to_csv(OUT / "evidence.csv", index=False)
print("\nDecision: find groups, don't predict. Why: offers and campaigns are aimed at groups of people.")
