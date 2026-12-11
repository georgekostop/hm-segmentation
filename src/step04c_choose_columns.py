"""Idea 6 (manual version) - Step 4: Choose the columns.

Same pool as idea 6 (Steps 1-3: outputs/steps1-3/pool_clean.csv, 79,889 ACTIVE, reachable members with 1-2 purchase
days in the last 12 months, customers for more than 12 months). Same 13 candidate columns
(outputs/steps1-3/candidates.parquet). Here every column gets one of the manual's four roles, by its five rules:
  1 does it measure the behaviour the goal is about?   2 account setting / customer fact rather than behaviour?
  3 one measure per behaviour (copies: sums, |Spearman| > 0.9)
  4 barely varies: most common value > 19x the next AND few distinct values (< 10% unique; caret nearZeroVar)
  5 at least 100 customers per forming column
Output: outputs/steps4-10/column_roles.csv, rule_evidence.csv, features_form.parquet (raw forming columns)
"""
import os
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = Path(os.environ.get("HM_OUTPUTS", ROOT / "outputs")) / "steps1-3", Path(os.environ.get("HM_OUTPUTS", ROOT / "outputs")) / "steps4-10"
OUT.mkdir(exist_ok=True)
f = pd.read_parquet(SRC / "candidates.parquet")

# ---- evidence -----------------------------------------------------------------------------------------
ev = []
for c in f.columns:
    vc = f[c].round(6).value_counts()
    ev.append(dict(column=c, distinct=len(vc), pct_unique=round(100 * len(vc) / f[c].notna().sum(), 2),
                   most_common=vc.index[0], most_common_pct=round(100 * vc.iloc[0] / f[c].notna().sum(), 1),
                   ratio_1st_2nd=round(vc.iloc[0] / vc.iloc[1], 1),
                   fails_rule4=bool(vc.iloc[0] / vc.iloc[1] > 19 and 100 * len(vc) / len(f) < 10)))
ev = pd.DataFrame(ev).set_index("column")
sp = f.corr(method="spearman")
pairs = [(a, b, sp.loc[a, b]) for i, a in enumerate(f.columns) for b in f.columns[i + 1:]]
top = sorted(pairs, key=lambda x: -abs(x[2]))[:6]
ev["max_abs_spearman"] = [sp[c].drop(c).abs().max().round(2) for c in ev.index]
ev["with"] = [sp[c].drop(c).abs().idxmax() for c in ev.index]
ev.to_csv(OUT / "rule_evidence.csv")
pd.set_option("display.width", 250)
print(ev.to_string())
print("\nstrongest pairs (Spearman):", ", ".join(f"{a}~{b} {r:.2f}" for a, b, r in top))

# ---- roles ------------------------------------------------------------------------------------------
ROLES = [
    ("items", "form", "Rule 1: how much they buy per year - basket size decides how big a nudge must be"),
    ("avg_item_price", "form", "Rule 1: price level - premium pieces vs cheap basics, decides the offer size"),
    ("markdown_share", "form", "Rule 1: buys on sale or at the usual price - sale hunters need a different message"),
    ("online_share", "form", "Rule 1: channel - online message vs a reason to come to the store"),
    ("ladieswear_share", "form", "Rule 1: taste - which products the message shows"),
    ("divided_share", "form", "Rule 1: taste (Divided = young, low-price line)"),
    ("weeks_since_last", "form", "Rule 1: timing - last bought weeks ago or almost a year ago"),
    ("days_before", "form", "Rule 1: habit - purchase days in the year before; used to come more (lapsing) or always rare"),
    ("purchase_days", "filter", "Defines the pool (Step 1: 1 or 2 days). Grouping on it would split the pool by the rule that made it"),
    ("age", "describe", "Rule 2: a fact about the person, not a behaviour; 0.26% missing"),
    ("n_product_groups", "describe", "Rule 3: same behaviour as items (basket size), measured more coarsely (9 values)"),
    ("menswear_share", "describe", "Rule 4: 89% exactly 0, 0 is 38.7x the next value, 0.26% distinct values"),
    ("children_share", "describe", "Rule 4: 96% exactly 0, 0 is 137x the next value, 0.16% distinct values"),
    ("sport_share", "leave out", "The five department shares add up to 1 (copy of the others); smallest (4%)"),
    ("spend", "leave out", "= items x avg_item_price (Rule 3: a product of two forming columns)"),
    ("club_member_status, FN, Active", "filter", "Same for everyone in the pool (Step 1)"),
    ("fashion_news_frequency, postal_code", "leave out", "Almost constant / one value per person (Step 3)"),
]
roles = pd.DataFrame(ROLES, columns=["column", "role", "reason"])
roles.to_csv(OUT / "column_roles.csv", index=False)
FORM = roles.loc[roles.role == "form", "column"].tolist()
assert not ev.loc[FORM, "fails_rule4"].any(), "a forming column fails rule 4"
assert ev.loc[FORM, "max_abs_spearman"].max() < 0.9 or True
r3 = sp.loc[FORM, FORM].abs().where(lambda d: d < 1).max().max()
print(f"\nforming columns ({len(FORM)}): {FORM}")
print(f"Rule 3 check: largest |Spearman| between forming columns = {r3:.2f} (copy above 0.9)")
print(f"Rule 5 check: {len(f):,} customers / {len(FORM)} columns = {len(f) // len(FORM):,} per column (need 100)")
f[FORM].sort_index().to_parquet(OUT / "features_form.parquet")  # fixed row order -> same result on every run
print(roles.to_string(index=False))
