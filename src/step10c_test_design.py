"""Step 10 (test design) - How big a lift can the test see, and how would a Bayesian reading of it look?

1. Test size: the smallest lift the test can detect (5% two-sided, 80% power) against the number of customers in a
   group, for the 80% contacted / 20% control split of Step 10, at the 2019 baseline rates. The three target groups
   are marked.
2. Bayesian A/B: after the test, each arm's chance of buying again is given a Beta distribution. The prior is centred on
   the group's 2019 baseline rate and is worth 100 customers (weak: the test's thousands of customers dominate it).
   The result is read as "probability that the arm beats control" and a 95% credible interval of the lift, instead of
   only "significant or not". Before the test, we simulate it at the planned sizes: for a true lift of 0 to 5 points,
   how often would the posterior say "works" (probability above 95%)? At a true lift of 0 that rate is the false
   alarm rate.
Reads:  outputs/steps4-10/detectable_lift.csv
Output: outputs/steps4-10/bayes_test.csv, fig_power.png, fig_bayes.png
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOTS = ["#257de0", "#f47230", "#00b894"]
PRIOR_N, SIMS, DRAWS, LIFTS = 100, 400, 4000, [0, .01, .02, .03, .04, .05]
mde = pd.read_csv(OUT / "detectable_lift.csv")
arms = mde[mde.group.astype(str) != "all"].reset_index(drop=True)
rng = np.random.default_rng(42)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(color=GRID, lw=.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ 1. detectable lift vs test size
z = 1.96 + 0.84
n = np.linspace(1000, 40000, 300)
fig, ax = plt.subplots(figsize=(9, 3.8))
style(ax)
for p0, ls in [(.20, "-"), (.23, "--")]:
    ax.plot(n, 100 * z * np.sqrt(p0 * (1 - p0) * (1 / (.8 * n) + 1 / (.2 * n))), color=TEXT2, lw=1.5, ls=ls,
            label=f"baseline {100 * p0:.0f}%")
groups = mde[mde.group.astype(str) != "all"].groupby("group").agg(n=("n", "sum"), control=("control", "first"),
                                                                 lift=("detectable_pp", "first"))
offsets = [((10, 10), "left"), ((14, -34), "left"), ((10, 12), "left")]   # keep labels of similar groups apart
for col, off, (g, r) in zip(SLOTS, offsets, groups.iterrows()):
    tot = r.n + r.control
    ax.scatter([tot], [r.lift], s=80, color=col, edgecolor="white", zorder=4)
    ax.annotate(f"group {g}: {tot:,.0f} customers, {r.lift:.1f} points", (tot, r.lift), xytext=off[0], ha=off[1],
                textcoords="offset points", fontsize=8, color=TEXT)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_xlabel("customers in the group (80% contacted, 20% control)", color=TEXT)
ax.set_ylabel("smallest detectable lift\n(percentage points)", color=TEXT)
ax.set_title("Smaller groups can only detect larger lifts", loc="left", fontsize=11, fontweight="bold", color=TEXT)
ax.legend(frameon=False, fontsize=8)
ax.set_ylim(0, 10)
fig.tight_layout()
fig.savefig(OUT / "fig_power.png", dpi=120, facecolor="white")
plt.close(fig)


# ------------------------------------------------------------------ 2. Bayesian A/B, simulated at the planned sizes
def posterior_prob(y_t, n_t, y_c, n_c, p0):
    """P(treated rate > control rate) and the 95% interval of the lift, for arrays of simulated outcomes."""
    a0, b0 = PRIOR_N * p0, PRIOR_N * (1 - p0)
    pt = rng.beta(a0 + y_t[:, None], b0 + n_t - y_t[:, None], (len(y_t), DRAWS))
    pc = rng.beta(a0 + y_c[:, None], b0 + n_c - y_c[:, None], (len(y_c), DRAWS))
    diff = pt - pc
    return (diff > 0).mean(1), np.quantile(diff, .025, axis=1), np.quantile(diff, .975, axis=1)


rows = []
for r in arms.itertuples():
    for lift in LIFTS:
        y_c = rng.binomial(r.control, r.baseline, SIMS)
        y_t = rng.binomial(r.n, r.baseline + lift, SIMS)
        prob, lo, hi = posterior_prob(y_t, r.n, y_c, r.control, r.baseline)
        rows.append(dict(group=r.group, arm=r.arm, contacted=r.n, control=r.control, baseline=round(r.baseline, 3),
                         true_lift_pp=100 * lift, says_works_pct=round(100 * (prob > .95).mean(), 1),
                         median_prob=round(np.median(prob), 3), interval_width_pp=round(100 * np.median(hi - lo), 2)))
bt = pd.DataFrame(rows)
bt.to_csv(OUT / "bayes_test.csv", index=False)
print(bt.to_string(index=False))

# figure: one example posterior (group 1, club offer, true lift +3) and the "says works" rate vs true lift
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 4.3))
for ax in (a1, a2):
    style(ax)
r = arms.iloc[0]
y_c, y_t = rng.binomial(r.control, r.baseline), rng.binomial(r.n, r.baseline + .03)
a0, b0 = PRIOR_N * r.baseline, PRIOR_N * (1 - r.baseline)
d = 100 * (rng.beta(a0 + y_t, b0 + r.n - y_t, 200_000) - rng.beta(a0 + y_c, b0 + r.control - y_c, 200_000))
lo, hi, p = np.quantile(d, .025), np.quantile(d, .975), (d > 0).mean()
a1.hist(d, bins=80, color=SLOTS[0], alpha=.85, density=True)
a1.axvline(0, color=TEXT, lw=1)
a1.axvspan(lo, hi, color=SLOTS[0], alpha=.12)
a1.set_title(f"One simulated result: group {r.group}, {r.arm}", loc="left", fontsize=10, fontweight="bold", color=TEXT)
a1.text(.02, .95, f"P(lift > 0) = {100 * p:.1f}%\n95% interval: {lo:+.1f} to {hi:+.1f} points\n(true lift: +3 points)",
        transform=a1.transAxes, va="top", fontsize=8.5, color=TEXT)
a1.set_xlabel("lift in the chance of buying again (points)", color=TEXT)
a1.set_yticks([])
gcol = {g: c for g, c in zip(arms.group.unique(), SLOTS)}      # one colour per group; dashed = the arm with no offer
for key, d_ in bt.groupby(["group", "arm"], sort=False):
    a2.plot(d_.true_lift_pp, d_.says_works_pct, marker="o", ms=5, lw=2, color=gcol[key[0]],
            ls="--" if "no offer" in key[1] else "-", label=f"group {key[0]}: {key[1]}")
a2.axhline(80, color=AXIS, lw=1, ls="--")
a2.set_xlabel("true lift (points)", color=TEXT)
a2.set_ylabel("% of simulated tests saying\n\"works\" (P > 95%)", color=TEXT)
a2.set_title("How often the test would say \"works\"", loc="left", fontsize=10, fontweight="bold", color=TEXT)
a2.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig_bayes.png", dpi=120, facecolor="white")
print("figures written")
