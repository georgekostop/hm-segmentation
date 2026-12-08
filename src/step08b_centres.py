"""Idea 6 (manual) - centres of every option in original units (undo Step 5 scaling and logs)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
f = pd.read_parquet(OUT / "features_form.parquet")
x = f.copy()
x[["items", "days_before"]] = np.log1p(x[["items", "days_before"]])
x["avg_item_price"] = np.log(x.avg_item_price)
mn, mx = x.min(), x.max()
c = pd.read_csv(OUT / "kmeans_centres.csv")
b = c[f.columns] * (mx - mn) + mn
b[["items", "days_before"]] = np.expm1(b[["items", "days_before"]])
b["avg_item_price"] = np.exp(b.avg_item_price)
out = pd.concat([c[["k", "group", "customers"]], b], axis=1)
out["price_x_median"] = (out.avg_item_price / f.avg_item_price.median()).round(2)
for col in ["markdown_share", "online_share", "ladieswear_share", "divided_share"]:
    out[col] = (100 * out[col]).round(0)
out = out.round({"items": 1, "weeks_since_last": 1, "days_before": 1, "avg_item_price": 4})
out.to_csv(OUT / "centres_original_units.csv", index=False)
pd.set_option("display.width", 250)
print(out.drop(columns="avg_item_price").to_string(index=False))
print("pool medians:", f.median().round(4).to_dict())
