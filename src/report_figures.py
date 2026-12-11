"""Figures for the report: the funnel from data to campaign, options (silhouette + smallest group), stability per group,
and the column-combination check of Step 8."""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parents[1] / "outputs" / "steps4-10"
TEXT, TEXT2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
K = int((OUT / "k_chosen.txt").read_text())


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.grid(axis="y", color=GRID, lw=0.6)


o = pd.read_csv(OUT / "options.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
for ax in (a1, a2):
    style(ax)
a1.axhspan(0, .25, color="#f5f7fa", zorder=0)
a1.plot(o.groups, o.silhouette, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2, zorder=3)
a1.text(2, .252, "below 0.25: no real structure", fontsize=8, color=TEXT2, va="bottom")
a1.set_ylim(.2, .33)
a1.set_title("Average silhouette", loc="left", color=TEXT, fontsize=11, fontweight="bold")
a1.set_xlabel("number of groups", color=TEXT)
cols = [BLUE if k else "#c9d6e8" for k in o.kept]
a2.bar(o.groups, o.smallest_group_pct, color=cols, width=.6)
a2.axhline(5, color=ORANGE, lw=1.5, ls="--")
a2.text(10.4, 5.3, "5% rule", color=TEXT2, fontsize=8, ha="right")
a2.set_title("Smallest group, % of pool (light = crossed off)", loc="left", color=TEXT, fontsize=11, fontweight="bold")
a2.set_xlabel("number of groups", color=TEXT)
for ax in (a1, a2):
    ax.set_xticks(o.groups)
fig.tight_layout()
fig.savefig(OUT / "fig_options.png", dpi=120, facecolor="white")
plt.close(fig)

s = pd.read_csv(OUT / "stability_groups.csv")
fig, ax = plt.subplots(figsize=(10, 3.8))
style(ax)
ax.axhspan(.75, 1.02, color="#ecfdf5", zorder=0)
ax.axhspan(.6, .75, color="#fffbeb", zorder=0)
ax.axhspan(0, .6, color="#fef2f2", zorder=0)
for k, d in s.groupby("k"):
    ax.scatter([k] * len(d), d.mean_jaccard, s=55, color=BLUE if k != K else ORANGE, edgecolor="white", lw=1.5, zorder=3)
ax.set_ylim(max(0, s.mean_jaccard.min() - .08), 1.02)
ax.set_xticks(sorted(s.k.unique()))
ax.set_xlabel("number of groups (one dot per group)", color=TEXT)
ax.set_ylabel("average Jaccard overlap", color=TEXT)
ax.set_title(f"Do the groups come back in 100 bootstrap samples? (chosen: {K} groups, orange)", loc="left",
             color=TEXT, fontsize=11, fontweight="bold")
fig.text(0.01, 0.01, "Green band: 0.75 or more = stable (Hennig 2007). Every group of every option is in it.", fontsize=8, color=TEXT2)
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig(OUT / "fig_stability.png", dpi=120, facecolor="white")
plt.close(fig)
# ---------------------------------------------------------------- funnel: from all customers to the campaign
import numpy as np  # noqa: E402

ROOT = OUT.parents[1]
f1 = pd.read_csv(ROOT / "outputs" / "steps1-3" / "funnel.csv")
pool = len(pd.read_parquet(OUT / "features_form.parquet"))
seg = pd.read_csv(OUT / "segments.csv", index_col=0)
keep = pd.read_csv(OUT / "decisions.csv").query("decision == 'keep'").group.tolist()
camp = pd.read_csv(OUT / "campaign_list.csv")
labels = ["All customers", "ACTIVE club members", "1–2 purchase days in the last 12 months", "Reachable (newsletter, active account)",
          "Customer for more than 12 months", "After cleaning", f"In the {len(keep)} target groups", "After the customer filters",
          "Receive the message (control group left out)"]
steps = ["Step 1", "Step 1", "Step 1", "Step 1", "Step 1", "Step 3", "Steps 8–10", "Step 10", "Step 10"]
values = list(f1.customers) + [pool, int(seg.group.isin(keep).sum()), len(camp), int((camp.arm != "control").sum())]
ramp = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96"]
fig, ax = plt.subplots(figsize=(10, 4.6))
y = np.arange(len(values))[::-1]
ax.barh(y, values, color=ramp, height=.7)
for yy, v, lab, st in zip(y, values, labels, steps):
    ax.text(v + max(values) * .01, yy, f"{v:,}", va="center", fontsize=9, color=TEXT)
ax.set_yticks(y, [f"{st}  ·  {lab}" for st, lab in zip(steps, labels)], fontsize=9, color=TEXT)
ax.set_xlim(0, max(values) * 1.12)
for s_ in ("top", "right", "bottom"):
    ax.spines[s_].set_visible(False)
ax.spines["left"].set_color("#c2c2c2")
ax.set_xticks([])
ax.tick_params(axis="y", length=0)
ax.set_title("From 1.4 million customers to the campaign", loc="left", fontsize=11, fontweight="bold", color=TEXT)
fig.tight_layout()
fig.savefig(OUT / "fig_funnel.png", dpi=120, facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- Step 8 check: every combination of columns
alt = OUT / "alternatives_columns.csv"
if alt.exists():
    a = pd.read_csv(alt)
    serves = (a.kept_groups >= 3) & (a.smallest_pct >= 5)
    today = a.n_columns == a.n_columns.max()
    cat = np.where(today, "today", np.where(a.passes_all, "pass", np.where(serves, "unstable", "fail")))
    style_map = {"fail": ("#cfcfcf", 18, "does not give the targets groups of their own"),
                 "unstable": ("#00b894", 30, "gives them groups, but a group is unstable (< 0.75)"),
                 "pass": ("#257de0", 30, "passes every check"),
                 "today": ("#f47230", 110, "today's 8 columns")}
    jit = np.random.default_rng(0).uniform(-.18, .18, len(a))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 4.9))
    for ax in (a1, a2):
        style(ax)
    for c_ in ["fail", "unstable", "pass", "today"]:
        m = cat == c_
        col, size, lab = style_map[c_]
        a1.scatter(a.n_columns[m] + jit[m], a.silhouette[m], s=size, color=col, edgecolor="white", lw=.6, zorder=3, label=lab)
        mm = m & serves.to_numpy()
        a2.scatter(a.silhouette[mm], a.mixing_pct[mm], s=size, color=col, edgecolor="white", lw=.6, zorder=3)
    a1.set_xticks(range(1, int(a.n_columns.max()) + 1))
    a1.set_xlabel("columns that form the groups", color=TEXT)
    a1.set_title("Silhouette rises as columns are dropped …", loc="left", fontsize=11, fontweight="bold", color=TEXT)
    a2.set_xlabel("silhouette", color=TEXT)
    a2.set_ylabel("% of target-group members who are\nsale hunters or lapsing (lower is better)", color=TEXT)
    a2.set_title("… but the targets get mixed or unstable", loc="left", fontsize=11, fontweight="bold", color=TEXT)
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.text(.5, .13, f"{len(a)} combinations of the 8 columns, {K} groups each. Right: only the combinations that keep the "
                      "target groups (≥ 3 groups kept, smallest ≥ 5%).", ha="center", fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=[0, .17, 1, 1])
    fig.savefig(OUT / "fig_combinations.png", dpi=120, facecolor="white")
    plt.close(fig)
print("figures written")

# ---------------------------------------------------------------- Step 9: profile heatmap of the groups
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

prof = pd.read_csv(OUT / "group_profiles.csv", index_col=0)
SHOW = [("items (median)", "Pieces", "{:.0f}"), ("avg item price x pool median", "Price\n× median", "{:.2f}"),
        ("bought on markdown, % items", "On sale\n%", "{:.0f}"), ("online, % items", "Online\n%", "{:.0f}"),
        ("Ladieswear, % items", "Ladieswear\n%", "{:.0f}"), ("Divided, % items", "Divided\n%", "{:.0f}"),
        ("weeks since last (median)", "Weeks\nsince last", "{:.0f}"), ("last bought within 26 weeks, % cust", "Warm\n(≤ 26 wk) %", "{:.0f}"),
        ("purchase days year before (median)", "Days in the\nyear before", "{:.0f}"), ("[describe] age (median)", "Age", "{:.0f}"),
        ("[describe] Menswear, % items", "Menswear\n%", "{:.0f}")]
groups = [c for c in prof.columns if c != "all"]
vals = prof.loc[[r for r, _, _ in SHOW], groups].astype(float).T
z = (vals - vals.mean()) / vals.std().replace(0, 1)          # how far each group is from the others, per column
cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#b8282a"])
fig, ax = plt.subplots(figsize=(10.5, 5.4))
ax.imshow(z.to_numpy(), cmap=cmap, vmin=-2.2, vmax=2.2, aspect="auto")
for i in range(len(groups)):
    for j, (_, _, f_) in enumerate(SHOW):
        ax.text(j, i, f_.format(vals.iat[i, j]), ha="center", va="center", fontsize=8,
                color="white" if abs(z.iat[i, j]) > 1.4 else TEXT)
names = prof.loc["name", groups]
ax.set_yticks(range(len(groups)), [f"{'★ ' if int(g) in keep else ''}{g}. {names[g]}" for g in groups], fontsize=8.5)
for lab, g in zip(ax.get_yticklabels(), groups):
    lab.set_color(TEXT if int(g) in keep else TEXT2)
    lab.set_fontweight("bold" if int(g) in keep else "normal")
ax.set_xticks(range(len(SHOW)), [t for _, t, _ in SHOW], fontsize=8.5, color=TEXT)
ax.xaxis.tick_top()
ax.tick_params(length=0)
for s_ in ax.spines.values():
    s_.set_visible(False)
fig.text(.01, .02, "Each cell: the group's median or share. Colour: how far the group is from the other groups in that column "
                   "(red = higher, blue = lower). ★ = target group (Step 10).", fontsize=8, color=TEXT2)
fig.tight_layout(rect=[0, .04, 1, 1])
fig.savefig(OUT / "fig_profiles.png", dpi=120, facecolor="white")
plt.close(fig)
print("profile heatmap written")
