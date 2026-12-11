"""Idea 6 - Step 3: Check the table for problems, before grouping anyone.

Every check prints how many rows / customers it touches and the decision taken.
Three kinds of decision:
  fix     change the data so it says what really happened   (e.g. identical rows -> quantity)
  drop    remove customers who would distort the groups or cannot be reached
  keep    note the problem, leave the data as it is (too small to matter, or handled in Step 5)

Reads:  outputs/steps1-3/pool.csv, customers.csv, data/merged.parquet
Output: outputs/steps1-3/pool_clean.csv               customers kept, with flags
        outputs/steps1-3/transactions_clean.parquet   pool transactions, identical rows collapsed into quantity
        outputs/steps1-3/cleaning_log.csv             one row per check
"""
import os
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("HM_OUTPUTS", ROOT / "outputs")) / "steps1-3"
MERGED = os.environ.get("HM_MERGED", (ROOT / "data" / "merged.parquet").as_posix())
CUST = (ROOT / "data" / "customers.csv").as_posix()
END = pd.Timestamp(os.environ.get("HM_END", "2020-09-22"))   # reference date; step10d_backtest.py sets an earlier one
START = END - pd.Timedelta(weeks=52)
MAX_ITEMS_12M = 50          # bulk buyers: above the 99.9th percentile of items in 12 months (44)
LOW_PRICE, HIGH_PRICE = 0.2, 3.0   # price vs the article's usual (median) price, whole data

con = duckdb.connect()
con.execute("PRAGMA threads=8")
con.execute(f"CREATE TABLE pool AS SELECT * FROM read_csv('{(OUT / 'pool.csv').as_posix()}')")
con.execute(f"CREATE TABLE cu AS SELECT c.* FROM read_csv('{CUST}') c JOIN pool USING (customer_id)")
con.execute(f"""CREATE TABLE tr AS SELECT m.t_dat, m.customer_id, m.article_id, m.price, m.sales_channel_id
                FROM '{MERGED}' m JOIN pool USING (customer_id)""")
N_CUST = con.execute("SELECT count(*) FROM cu").fetchone()[0]
N_ROWS = con.execute("SELECT count(*) FROM tr").fetchone()[0]
log = []
drop = {}                   # reason -> set of customer_id


def check(table, problem, n, base, decision, why):
    log.append(dict(table=table, problem=problem, affected=n, pct=round(100 * n / base, 2), decision=decision, why=why))
    print(f"\n[{table}] {problem}\n    affected: {n:,} of {base:,} ({n / base:.2%})\n    decision: {decision.upper()} - {why}")


one = lambda sql: con.execute(sql).fetchone()[0]
ids = lambda sql: set(con.execute(sql).df().iloc[:, 0])

# ---------------------------------------------------------------- customers
check("customers", "same customer_id twice", N_CUST - one("SELECT count(DISTINCT customer_id) FROM cu"), N_CUST,
      "keep", "key is unique, nothing to fix")

s = ids("SELECT customer_id FROM cu WHERE fashion_news_frequency = 'NONE'")
check("customers", "FN = 1 (gets Fashion News) but fashion_news_frequency = NONE", len(s), N_CUST,
      "drop", "the two columns disagree, so it is not certain the newsletter reaches them; Step 1 needs reachable people")
drop["contradiction_news"] = s

check("customers", "age missing", one("SELECT count(*) FROM cu WHERE age IS NULL"), N_CUST,
      "keep", "too few to matter; if age is used as a column, Step 5 fills it with the median and says so")

n = one("SELECT count(*) FROM cu WHERE age < 16 OR age > 90")
check("customers", "age outside 16-90", n, N_CUST,
      "keep", f"{n} people (ages 95 and 98) are possible; Step 5 handles extreme values for every column the same way")

top_pc, n_pc = con.execute("SELECT postal_code, count(*) n FROM cu GROUP BY 1 ORDER BY n DESC LIMIT 1").fetchone()
nxt = one("SELECT n FROM (SELECT count(*) n FROM cu GROUP BY postal_code ORDER BY n DESC LIMIT 1 OFFSET 1)")
check("customers", f"one postal_code shared by {n_pc:,} people (next largest: {nxt})", n_pc, N_CUST,
      "keep", "looks like a placeholder value, not a real place; postal_code is hashed and not used as a column anyway")

# ---------------------------------------------------------------- transactions
extra = one("SELECT sum(n - 1) FROM (SELECT count(*) n FROM tr GROUP BY t_dat, customer_id, article_id, price, sales_channel_id)")
check("transactions", "identical rows (same day, customer, article, price, channel)", extra, N_ROWS,
      "fix", "they are several pieces of the same item - there is no quantity column; collapse them into quantity, do not delete")

n = one("SELECT count(*) FROM tr WHERE price <= 0")
check("transactions", "price zero or negative", n, N_ROWS, "keep", "none found")

con.execute(f"CREATE TABLE med AS SELECT article_id, median(price) mp FROM '{MERGED}' GROUP BY 1")
lo = one(f"SELECT count(*) FROM tr JOIN med USING (article_id) WHERE price < {LOW_PRICE} * mp")
hi = one(f"SELECT count(*) FROM tr JOIN med USING (article_id) WHERE price > {HIGH_PRICE} * mp")
check("transactions", f"price below {LOW_PRICE:.0%} of the article's usual price", lo, N_ROWS,
      "keep", "can be real (deep sale, staff price); too few to move a customer's totals; flagged in price_flag")
check("transactions", f"price above {HIGH_PRICE:.0f}x the article's usual price", hi, N_ROWS,
      "keep", "same reason; flagged in price_flag")

n = one("SELECT count(*) FROM tr WHERE t_dat < DATE '2018-09-20' OR t_dat > DATE '2020-09-22'")
check("transactions", "date outside 2018-09-20 .. 2020-09-22", n, N_ROWS, "keep", "none found")

n = one("SELECT count(*) FROM (SELECT customer_id, t_dat FROM tr GROUP BY 1, 2 HAVING count(DISTINCT sales_channel_id) > 1)")
base = one("SELECT count(*) FROM (SELECT DISTINCT customer_id, t_dat FROM tr)")
check("transactions", "store and online on the same day", n, base,
      "keep", "a normal thing to do; still one purchase day, channel share is counted per item")

q = con.execute(f"""SELECT quantile_cont(n, [0.5, 0.99, 0.999]), max(n) FROM
                    (SELECT customer_id, count(*) n FROM tr WHERE t_dat > TIMESTAMP '{START}' GROUP BY 1)""").fetchone()
s = ids(f"""SELECT customer_id FROM tr WHERE t_dat > TIMESTAMP '{START}' GROUP BY 1 HAVING count(*) > {MAX_ITEMS_12M}""")
check("transactions", f"more than {MAX_ITEMS_12M} items in the last 12 months "
      f"(median {q[0][0]:.0f}, 99% {q[0][1]:.0f}, 99.9% {q[0][2]:.0f}, max {q[1]})", len(s), N_CUST,
      "drop", "1-2 visits with this many items looks like buying for a shop or a group, not one person; "
              "they would pull the group centres")
drop["bulk_buyer"] = s

n = one("SELECT count(*) FROM tr t ANTI JOIN cu USING (customer_id)") + \
    one(f"SELECT count(*) FROM tr t ANTI JOIN (SELECT DISTINCT article_id FROM '{MERGED}' WHERE prod_name IS NOT NULL) USING (article_id)")
check("transactions", "customer_id or article_id with no match", n, N_ROWS, "keep", "none found; all keys match")

# ---------------------------------------------------------------- apply
all_drop = set().union(*drop.values())
print(f"\n{'=' * 90}\ncustomers dropped: {len(all_drop):,}   kept: {N_CUST - len(all_drop):,}")
for k, v in drop.items():
    print(f"  {k:<20s} {len(v):>5,}")

pool = con.execute("SELECT p.*, c.age FROM pool p JOIN cu c USING (customer_id) ORDER BY customer_id").df().set_index("customer_id")
pool["age_missing"] = pool.age.isna()
pool["placeholder_postal"] = pool.index.isin(ids(f"SELECT customer_id FROM cu WHERE postal_code = '{top_pc}'"))
pool = pool.drop(columns="age").loc[~pool.index.isin(all_drop)]
pool.to_csv(OUT / "pool_clean.csv")

con.register("keep_ids", pd.DataFrame({"customer_id": pool.index}))
con.execute(f"""COPY (
    SELECT t.t_dat, t.customer_id, t.article_id, t.price, t.sales_channel_id, count(*) AS quantity,
           CASE WHEN t.price < {LOW_PRICE} * m.mp THEN 'low' WHEN t.price > {HIGH_PRICE} * m.mp THEN 'high' ELSE 'ok' END AS price_flag
    FROM tr t JOIN keep_ids USING (customer_id) JOIN med m USING (article_id)
    GROUP BY ALL ORDER BY customer_id, t_dat
) TO '{(OUT / "transactions_clean.parquet").as_posix()}' (FORMAT PARQUET)""")
r = con.execute(f"SELECT count(*), sum(quantity) FROM '{(OUT / 'transactions_clean.parquet').as_posix()}'").fetchone()
print(f"transactions_clean: {r[0]:,} rows, {r[1]:,} items (quantity column added)")

log.append(dict(table="result", problem="customers kept", affected=len(pool), pct=round(100 * len(pool) / N_CUST, 2),
                decision="", why=f"dropped {len(all_drop)}"))
pd.DataFrame(log).to_csv(OUT / "cleaning_log.csv", index=False)
