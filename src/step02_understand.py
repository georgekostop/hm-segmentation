"""Idea 6 - Step 2: Get to know the data.

In the mall example the data is one table, one row per customer. H&M is three tables:
  customers     one row per customer        (customer_id is the key)
  transactions  one row per item bought     (customer_id -> customers, article_id -> articles)
  articles      one row per article         (article_id is the key; product_code = style, many colours)
Only customers is one row per customer. Facts like "how often", "how much", "online or store", "which
department" are not columns yet: they have to be built from transactions (Step 4).

Everything here is limited to the Step 1 pool (80,013 customers) and their transactions.

Reads:  outputs/steps1-3/pool.csv, customers.csv, data/merged.parquet
Output: outputs/steps1-3/head_customers.csv, head_transactions.csv, head_articles.csv  (first six rows)
        outputs/steps1-3/data_dictionary.csv  (every column: table, meaning, type, missing, distinct, examples)
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 40)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "steps1-3"
MERGED = (ROOT / "data" / "merged.parquet").as_posix()
CUST = (ROOT / "data" / "customers.csv").as_posix()
POOL = (OUT / "pool.csv").as_posix()

MEANING = {
    "customer_id": "customer key (hashed)",
    "FN": "1 = gets Fashion News, else missing",
    "Active": "1 = account active for communication, else missing",
    "club_member_status": "ACTIVE / PRE-CREATE / LEFT CLUB",
    "fashion_news_frequency": "how often Fashion News is sent: NONE / Regularly / Monthly",
    "age": "age in years",
    "postal_code": "postal code (hashed)",
    "t_dat": "purchase date",
    "article_id": "article key: one style in one colour/pattern",
    "price": "price paid, scaled (not in currency)",
    "sales_channel_id": "1 = store, 2 = online",
    "product_code": "style key: one product in all its colours",
    "prod_name": "product name",
    "product_type_name": "e.g. Trousers, Sweater, Bra",
    "product_group_name": "e.g. Garment Upper body, Underwear, Shoes",
    "graphical_appearance_name": "e.g. Solid, Stripe, All over pattern",
    "colour_group_name": "colour, e.g. Black, Light Pink",
    "perceived_colour_value_name": "Dark / Light / Medium Dusty ...",
    "perceived_colour_master_name": "main colour family",
    "department_name": "buying department",
    "index_name": "e.g. Ladieswear, Divided, Lingeries/Tights",
    "index_group_name": "top level: Ladieswear, Divided, Menswear, Sport, Baby/Children",
    "section_name": "store section",
    "garment_group_name": "e.g. Jersey Basic, Knitwear, Trousers Denim",
    "detail_desc": "free-text product description",
}

con = duckdb.connect()
con.execute("PRAGMA threads=8")
con.execute(f"CREATE TABLE pool AS SELECT customer_id FROM read_csv('{POOL}')")
con.execute(f"CREATE TABLE cu AS SELECT c.* FROM read_csv('{CUST}') c JOIN pool USING (customer_id)")
con.execute(f"""CREATE TABLE tr AS SELECT m.t_dat, m.customer_id, m.article_id, m.price, m.sales_channel_id
                FROM '{MERGED}' m JOIN pool USING (customer_id)""")
con.execute(f"""CREATE TABLE ar AS SELECT * EXCLUDE (t_dat, customer_id, price, sales_channel_id,
                FN, Active, club_member_status, fashion_news_frequency, age, postal_code)
                FROM (SELECT DISTINCT ON (article_id) * FROM '{MERGED}' m JOIN pool USING (customer_id))""")


def short(df):
    """Hashes are 64 characters: show the first 10 so the rows fit on screen."""
    d = df.copy()
    for col in ("customer_id", "postal_code"):
        if col in d:
            d[col] = d[col].str[:10] + "..."
    if "detail_desc" in d:
        d["detail_desc"] = d.detail_desc.str[:40]
    return d


tables = {
    "customers": ("SELECT * FROM cu ORDER BY customer_id", "one row per customer"),
    "transactions": ("SELECT * FROM tr ORDER BY customer_id, t_dat, article_id", "one row per item bought"),
    "articles": ("SELECT * FROM ar ORDER BY article_id", "one row per article"),
}
dictionary = []
for name, (sql, grain) in tables.items():
    n_rows = con.execute(f"SELECT count(*) FROM ({sql})").fetchone()[0]
    head = con.execute(sql + " LIMIT 6").df()
    head.to_csv(OUT / f"head_{name}.csv", index=False)
    print(f"\n{'=' * 100}\n{name.upper()}: {grain}  |  {n_rows:,} rows in the pool  |  first six rows\n{'=' * 100}")
    shown = short(head)
    if name == "articles":     # 24 columns: show the ones a person reads first
        shown = shown[["article_id", "product_code", "prod_name", "product_type_name", "colour_group_name",
                       "index_group_name", "garment_group_name", "detail_desc"]]
    print(shown.to_string(index=False))

    tbl = sql.split("FROM ")[1].split()[0]
    for col, typ, *_ in con.execute(f"DESCRIBE {tbl}").fetchall():
        if col.endswith(("_no", "_id", "_code")) and col not in MEANING:
            continue           # numeric twins of a *_name column (e.g. index_group_no) - same fact
        miss, distinct = con.execute(f'SELECT avg(("{col}" IS NULL)::INT), count(DISTINCT "{col}") FROM {tbl}').fetchone()
        top = con.execute(f'SELECT "{col}", count(*) n FROM {tbl} WHERE "{col}" IS NOT NULL GROUP BY 1 ORDER BY n DESC LIMIT 3').fetchall()
        ex = "" if distinct > 1000 else " | ".join(f"{v} ({n / n_rows:.0%})" for v, n in top)
        dictionary.append(dict(table=name, column=col, meaning=MEANING.get(col, ""), type=typ,
                               missing_pct=round(100 * miss, 1), distinct=distinct, most_common=ex))

dd = pd.DataFrame(dictionary)
dd.to_csv(OUT / "data_dictionary.csv", index=False)
print(f"\n{'=' * 100}\nDATA DICTIONARY (pool only)\n{'=' * 100}")
print(dd.drop(columns="type").to_string(index=False))

# numbers worth knowing before choosing columns
print(f"\n{'=' * 100}\nNUMERIC COLUMNS\n{'=' * 100}")
print(con.execute("""SELECT 'age' col, min(age) mn, quantile_cont(age,.25) q1, median(age) med, quantile_cont(age,.75) q3, max(age) mx FROM cu
                     UNION ALL
                     SELECT 'price', min(price), quantile_cont(price,.25), median(price), quantile_cont(price,.75), max(price) FROM tr""").df().round(4).to_string(index=False))
k = con.execute("""SELECT count(*) items, count(DISTINCT customer_id) customers,
                   count(*) / count(DISTINCT customer_id) items_per_customer,
                   min(t_dat) first_day, max(t_dat) last_day FROM tr""").df()
print("\n" + k.to_string(index=False))
