"""Step 0 - Join transactions + customers + articles into one file: data/merged.parquet.

Keys:
  transactions.customer_id -> customers.customer_id  (PK, μοναδικό)
  transactions.article_id  -> articles.article_id    (PK, μοναδικό)

article_id is read as text so the leading 0 is kept (e.g. 0108775015).
"""
from pathlib import Path

import duckdb

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = (DATA / "merged.parquet").as_posix()

con = duckdb.connect()
con.execute("PRAGMA threads=8")

con.execute(f"""
COPY (
    SELECT
        t.t_dat,
        t.customer_id,
        t.article_id,
        t.price,
        t.sales_channel_id,
        cu.* EXCLUDE (customer_id),
        a.*  EXCLUDE (article_id)
    FROM read_csv('{(DATA / "transactions_train.csv").as_posix()}', types={{'article_id':'VARCHAR'}}) t
    LEFT JOIN read_csv('{(DATA / "customers.csv").as_posix()}') cu
           ON t.customer_id = cu.customer_id
    LEFT JOIN read_csv('{(DATA / "articles.csv").as_posix()}',
                       types={{'article_id':'VARCHAR','product_code':'VARCHAR'}}) a
           ON t.article_id = a.article_id
    ORDER BY t.t_dat
) TO '{OUT}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000)
""")

n, cols = con.execute(f"SELECT count(*) FROM '{OUT}'").fetchone()[0], \
          con.execute(f"DESCRIBE SELECT * FROM '{OUT}'").fetchall()
miss = con.execute(f"""SELECT count(*) FILTER (WHERE club_member_status IS NULL AND age IS NULL AND postal_code IS NULL),
                              count(*) FILTER (WHERE prod_name IS NULL) FROM '{OUT}'""").fetchone()
print(f"rows: {n:,} | columns: {len(cols)}")
print(f"rows without a customer match: {miss[0]:,} | without an article match: {miss[1]:,}")
for c in cols:
    print(f"  {c[0]:<32} {c[1]}")
