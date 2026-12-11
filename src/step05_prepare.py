"""Idea 6 (manual) - Step 5: Prepare the columns.
 a. per month: not needed - every column covers the same 12 months for every customer (days_before: the 12 before)
 b. logarithm for the skewed amounts: items, days_before -> log(1 + x); avg_item_price -> log(x) (never 0;
    log(1 + x) would do nothing on prices of 0.001-0.4)
 c. 0-to-1 scale (min-max) for every forming column (Milligan & Cooper 1988)
Output: outputs/steps4-10/features_prepared.parquet, prepare_report.csv
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT = Path(os.environ.get("HM_OUTPUTS", Path(__file__).resolve().parents[1] / "outputs")) / "steps4-10"
f = pd.read_parquet(OUT / "features_form.parquet")
LOG1P, LOG = ["items", "days_before"], ["avg_item_price"]
x = f.copy()
x[LOG1P] = np.log1p(x[LOG1P])
x[LOG] = np.log(x[LOG])
mn, mx = x.min(), x.max()
z = (x - mn) / (mx - mn)
z.to_parquet(OUT / "features_prepared.parquet")
rep = pd.DataFrame({"transform": ["log(1+x)" if c in LOG1P else "log(x)" if c in LOG else "none" for c in f.columns],
                    "raw_median": f.median(), "raw_p99": f.quantile(.99), "raw_max": f.max(),
                    "min_after_log": mn, "max_after_log": mx, "scaled_median": z.median(), "scaled_mean": z.mean()})
rep.index.name = "column"
rep.to_csv(OUT / "prepare_report.csv")
print(rep.round(4).to_string())
