"""Step 10: Choose targets and test.
1. Each group against the Step 1 knock-out conditions (outputs/steps4-10/decisions.csv, written after Step 9).
2. Customer filters on kept groups: still warm (last purchase <= 26 weeks), usual price (< half the pieces on
   sale), channel matches the group's message.
3. 20% random control per kept group; in the largest kept group the contacted half split: offer vs no offer.
4. Smallest detectable lift (5% two-sided, 80% power) on "bought again within 8 weeks". Baseline = the rate of the
   group's campaign customers in the backtest (8 weeks after 2020-07-28, written by step10d_backtest.py). In the
   largest group two arms share one control, so each is tested at 2.5% (Bonferroni) to keep the 5% overall.
5. Was grouping needed? The same conditions as plain rules, compared with the grouping's target list.
   Also, outside that family: offer vs no offer, and a possible later pilot beyond the warm line.
Output: outputs/steps4-10/target_filters.csv, campaign_list.csv, detectable_lift.csv, detectable_extra.csv, rules_vs_groups.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs" / "steps4-10"
RS, CONTROL, WARM, SALE = 42, 0.20, 26, 0.5
dec = pd.read_csv(D / "decisions.csv").set_index("group")
seg = pd.read_csv(D / "segments.csv", index_col=0)
f = pd.read_parquet(ROOT / "outputs" / "steps1-3" / "candidates.parquet").join(seg)
bt = pd.read_csv(D / "backtest_outcome.csv").query("kind == 'campaign_group'")
p_base = {int(l.split(".")[0]): v / 100 for l, v in zip(bt.label, bt.bought_again_pct)}

rows, lists = [], []
rng = np.random.default_rng(RS)
keep = dec[dec.decision == "keep"]
biggest = seg.group.value_counts().loc[keep.index].idxmax()
for g, r in keep.iterrows():
    d = f[f.group == g]
    warm = d.weeks_since_last <= WARM
    full = d.markdown_share < SALE
    chan = d.online_share >= .5 if r.channel == "online" else d.online_share < .5
    steps = [("in group", np.ones(len(d), bool)), (f"last bought <= {WARM} weeks ago", warm),
             ("and < half the pieces on sale", full), (f"and mostly {r.channel}", chan)]
    m = np.ones(len(d), bool)
    for name, cond in steps:
        m &= np.asarray(cond)
        rows.append(dict(group=g, name=d.name.iloc[0], step=name, customers=int(m.sum())))
    ids = rng.permutation(d.index[m].to_numpy())
    n_ctrl = int(round(CONTROL * len(ids)))
    arm = np.array(["control"] * n_ctrl + ["message + club offer"] * (len(ids) - n_ctrl), dtype=object)
    if g == biggest:
        c = np.where(arm != "control")[0]
        arm[c[len(c) // 2:]] = "message, no offer"
    lists.append(pd.DataFrame({"customer_id": ids, "group": g, "name": d.name.iloc[0], "channel": r.channel, "arm": arm}))
filt = pd.DataFrame(rows)
filt.to_csv(D / "target_filters.csv", index=False)
camp = pd.concat(lists)
camp.to_csv(D / "campaign_list.csv", index=False)
pd.set_option("display.width", 250)
print(filt.to_string(index=False))
print("campaign target:", len(camp))
print(camp.groupby(["group", "arm"]).size().unstack(fill_value=0))

Z_ONE, Z_TWO, Z_POWER = 1.959964, 2.241403, 0.841621      # 5% two-sided; 2.5% two-sided (Bonferroni, 2 arms); 80% power
mde = []
for g, d in camp.groupby("group"):
    arms = d.arm.value_counts()
    p = p_base[g]
    za = Z_TWO if (arms.index != "control").sum() > 1 else Z_ONE
    for a, n in arms.items():
        if a != "control":
            mde.append(dict(group=g, arm=a, n=n, control=arms["control"], baseline=p, z_alpha=za,
                            detectable_pp=100 * (za + Z_POWER) * np.sqrt(p * (1 - p) * (1 / n + 1 / arms["control"]))))
mde = pd.DataFrame(mde)
pall = (camp.group.map(p_base)).mean()
nc, nt = (camp.arm == "control").sum(), (camp.arm != "control").sum()
mde.loc[len(mde)] = dict(group="all", arm="any message", n=nt, control=nc, baseline=pall, z_alpha=Z_ONE,
                         detectable_pp=100 * (Z_ONE + Z_POWER) * np.sqrt(pall * (1 - pall) * (1 / nt + 1 / nc)))
mde.to_csv(D / "detectable_lift.csv", index=False)
# secondary questions, outside the 5% family above: (a) offer vs no offer in the largest group (two contacted arms of
# equal size, no control involved); (b) a possible later pilot among members beyond the warm line (3,000 contacted,
# 750 control), at their backtest baseline. Tested at 5% two-sided, 80% power.
ex = []
d = camp[camp.group == biggest].arm.value_counts()
p = p_base[biggest]
ex.append(dict(question="offer vs no offer, group " + str(biggest), n=d["message + club offer"], other=d["message, no offer"], baseline=p,
               detectable_pp=100 * (Z_ONE + Z_POWER) * np.sqrt(p * (1 - p) * (1 / d["message + club offer"] + 1 / d["message, no offer"]))))
bo = pd.read_csv(D / "backtest_outcome.csv")
pb = bo.loc[bo.label == f"Beyond the {WARM}-week line (all groups)", "bought_again_pct"].iloc[0] / 100
ex.append(dict(question=f"later pilot beyond the {WARM}-week line", n=3000, other=750, baseline=pb,
               detectable_pp=100 * (Z_ONE + Z_POWER) * np.sqrt(pb * (1 - pb) * (1 / 3000 + 1 / 750))))
ex = pd.DataFrame(ex)
ex.to_csv(D / "detectable_extra.csv", index=False)
print(ex.round(3).to_string(index=False))
print("\nbaseline (backtest, campaign customers of each group):", {k: round(v, 3) for k, v in p_base.items()})
print(mde.round(3).to_string(index=False))

# 5. plain rules
rule = (f.weeks_since_last <= WARM) & (f.markdown_share < SALE)
both = rule & f.index.isin(camp.customer_id)
rvg = pd.DataFrame([
    dict(what="plain rules: warm, usual price (any group)", customers=int(rule.sum())),
    dict(what="grouping target list (kept groups + filters)", customers=len(camp)),
    dict(what="in both", customers=int(both.sum())),
    dict(what="rules only (in groups that were knocked out)", customers=int((rule & ~f.index.isin(camp.customer_id)).sum())),
])
by = f[rule & ~f.index.isin(camp.customer_id)].name.value_counts()
rvg.to_csv(D / "rules_vs_groups.csv", index=False)
print("\n" + rvg.to_string(index=False))
print("rules-only customers by group:\n" + by.to_string())

# 6. how much rests on the 26-week line? the same rules (group keep rule and customer filter) at 20, 26 and 32 weeks
sens = []
g = f.groupby("group")
for w in (20, 26, 32):
    warm_share = g.weeks_since_last.apply(lambda x: (x <= w).mean())
    kept = [k for k in warm_share.index if warm_share[k] >= .5 and g.markdown_share.mean()[k] < SALE]
    n = 0
    for k in kept:
        d = f[f.group == k]
        on = d.online_share.mean() >= .5
        n += int(((d.weeks_since_last <= w) & (d.markdown_share < SALE) & ((d.online_share >= .5) if on else (d.online_share < .5))).sum())
    sens.append(dict(weeks=w, groups_kept=" ".join(map(str, kept)), campaign=n,
                     plain_rules=int(((f.weeks_since_last <= w) & (f.markdown_share < SALE)).sum()),
                     rare_shoppers_beyond=int((f.weeks_since_last > w).sum())))
sens = pd.DataFrame(sens)
sens.to_csv(D / "sensitivity_weeks.csv", index=False)
print("\n" + sens.to_string(index=False))
