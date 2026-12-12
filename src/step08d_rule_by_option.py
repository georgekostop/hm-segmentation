"""Step 8: the Step 10 group rule applied to every option, so k is chosen by one criterion.

For each option (2 to 10 groups), every group is judged with the written rule of Step 10: keep it if at least half
its members bought within 26 weeks and under half its pieces (on average) were on sale. Then, inside the kept
groups: how many members are sale hunters or no longer warm (would be mixed into the targets), and how many have
not bought for over 36 weeks (members being lost).
Output: outputs/steps4-10/rule_by_option.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs" / "steps4-10"
WARM, SALE = 26, 0.5
f = pd.read_parquet(ROOT / "outputs" / "steps1-3" / "candidates.parquet").join(pd.read_parquet(D / "kmeans_labels.parquet"))
rows = []
for k in range(2, 11):
    g = f.groupby(f"k{k}")
    warm = g.weeks_since_last.apply(lambda w: (w <= WARM).mean())
    sale = g.markdown_share.mean()
    keep = warm[(warm >= .5) & (sale < SALE)].index
    m = f[f[f"k{k}"].isin(keep)]
    rows.append(dict(groups=k, kept_groups=len(keep), customers_in_kept=len(m),
                     mixed_in_pct=round(100 * ((m.weeks_since_last > WARM) | (m.markdown_share >= SALE)).mean(), 1),
                     over_36_weeks_pct=round(100 * (m.weeks_since_last > 36).mean(), 1),
                     smallest_group_pct=round(100 * g.size().min() / len(f), 2)))
out = pd.DataFrame(rows)
out.to_csv(D / "rule_by_option.csv", index=False)
print(out.to_string(index=False))
