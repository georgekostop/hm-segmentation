"""Idea 6 - Step 5a: Choose which columns form the groups - Question 1: does the column matter for the purpose?

Purpose: get active club members who rarely shop to buy more often. A column is a candidate if knowing it
would change WHAT we offer, HOW we reach the person, or WHEN.

Window: last 12 months = 2019-09-24 (excl.) .. 2020-09-22.  "Before" = the 12 months before that.

Reads:  outputs/steps1-3/pool_clean.csv, outputs/steps1-3/transactions_clean.parquet, data/merged.parquet, customers.csv
Output: outputs/steps1-3/candidates.parquet        one row per customer, raw candidate columns
        outputs/steps1-3/column_roles.csv          every column considered: candidate or not, and why
"""
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("HM_OUTPUTS", ROOT / "outputs")) / "steps1-3"
MERGED = os.environ.get("HM_MERGED", (ROOT / "data" / "merged.parquet").as_posix())
END = pd.Timestamp(os.environ.get("HM_END", "2020-09-22"))   # reference date; step10d_backtest.py sets an earlier one
START = END - pd.Timedelta(weeks=52)

# ---- Question 1: the reasoning, one row per column --------------------------------------------------
ROLES = [
    # column, candidate?, why
    ("age", True, "life stage: what to show (young fashion vs. classic), which tone"),
    ("purchase_days", True, "1 vs 2 visits: how far each person is from 'often'"),
    ("items", True, "basket size: a person who buys many pieces per visit needs a different nudge than one who buys one"),
    ("avg_item_price", True, "price level: premium pieces vs. cheap basics, size of an offer"),
    ("markdown_share", True, "share of items bought below the usual price: sale hunters respond to discounts, others don't"),
    ("online_share", True, "channel: email/app push vs. in-store reason to come"),
    ("ladieswear_share", True, "department taste: which products the message shows"),
    ("divided_share", True, "department taste (Divided = young, low-price line)"),
    ("menswear_share", True, "department taste"),
    ("children_share", True, "buys for children -> family/kids offers, back-to-school timing"),
    ("n_product_groups", True, "breadth: one kind of product (e.g. only swimwear) vs. a wide wardrobe"),
    ("weeks_since_last", True, "timing: last bought last month vs. almost a year ago"),
    ("days_before", True, "purchase days in the year before: always rare vs. used to come more (lapsing)"),
    ("sport_share", False, "the five department shares add up to 1: one must go; Sport is the smallest (4%)"),
    ("spend", False, "= items x avg_item_price: repeats two candidates"),
    ("club_member_status", False, "the same for everyone in the pool (Step 1)"),
    ("FN", False, "the same for everyone in the pool (Step 1)"),
    ("Active", False, "the same for everyone in the pool (Step 1)"),
    ("fashion_news_frequency", False, "'Regularly' for 99.7% after Step 3"),
    ("postal_code", False, "hashed, almost one value per person, one placeholder value (Step 3)"),
    ("tenure", False, "data starts 2018-09-20 and Step 1 kept only customers from before 2019-09-24: little left to tell apart"),
]
roles = pd.DataFrame(ROLES, columns=["column", "candidate", "why"])
roles.to_csv(OUT / "column_roles.csv", index=False)
CANDS = roles.loc[roles.candidate, "column"].tolist()
print("Question 1 - does the column matter for the purpose?")
for r in roles.itertuples():
    print(f"  {'YES' if r.candidate else 'no ':<4} {r.column:<24s} {r.why}")

# ---- build the candidate columns ---------------------------------------------------------------------
con = duckdb.connect()
con.execute("PRAGMA threads=8")
con.execute(f"CREATE TABLE pool AS SELECT customer_id FROM read_csv('{(OUT / 'pool_clean.csv').as_posix()}')")
con.execute(f"""CREATE TABLE art AS SELECT DISTINCT article_id, index_group_name, product_group_name
                FROM '{MERGED}'""")
con.execute(f"""CREATE TABLE t AS SELECT t.*, a.index_group_name ig, a.product_group_name pg,
                       (t.price_flag = 'low' OR t.price < 0.8 * m.mp) AS markdown
                FROM '{(OUT / 'transactions_clean.parquet').as_posix()}' t
                JOIN pool USING (customer_id) JOIN art a USING (article_id)
                JOIN (SELECT article_id, median(price) mp FROM '{MERGED}' GROUP BY 1) m
                USING (article_id)""")
share = lambda cond: f"sum(quantity * ({cond})::INT) / sum(quantity)"
f = con.execute(f"""
    SELECT customer_id,
           count(DISTINCT t_dat)                               AS purchase_days,
           sum(quantity)                                       AS items,
           sum(price * quantity) / sum(quantity)               AS avg_item_price,
           {share('markdown')}                                 AS markdown_share,
           {share('sales_channel_id = 2')}                     AS online_share,
           {share("ig = 'Ladieswear'")}                        AS ladieswear_share,
           {share("ig = 'Divided'")}                           AS divided_share,
           {share("ig = 'Menswear'")}                          AS menswear_share,
           {share("ig = 'Baby/Children'")}                     AS children_share,
           count(DISTINCT pg)                                  AS n_product_groups,
           date_diff('day', max(t_dat), TIMESTAMP '{END}') / 7.0 AS weeks_since_last
    FROM t WHERE t_dat > TIMESTAMP '{START}' GROUP BY 1""").df().set_index("customer_id")
before = con.execute(f"SELECT customer_id, count(DISTINCT t_dat) days_before FROM t WHERE t_dat <= TIMESTAMP '{START}' GROUP BY 1").df()
age = con.execute(f"SELECT customer_id, age FROM read_csv('{(ROOT / 'data' / 'customers.csv').as_posix()}') JOIN pool USING (customer_id)").df()
f = f.join(before.set_index("customer_id")).join(age.set_index("customer_id"))
f["days_before"] = f.days_before.fillna(0)
f = f[CANDS]
f = f.sort_index()  # fixed row order: k-means and the bootstrap depend on it
f.to_parquet(OUT / "candidates.parquet")
print(f"\n{len(f):,} customers x {len(CANDS)} candidate columns")
print(f.describe().T[["mean", "min", "50%", "max"]].round(3).to_string())
