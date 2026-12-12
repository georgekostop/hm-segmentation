"""Build segmentation_report.html (Deliverable 1) from src/report/template.html + src/report/steps8_10.html.
Style = the <style> of the course's ten-step guide, saved as src/report/guide_style.css.
Tables for Steps 4-7 are filled from outputs/steps4-10/*.csv; figures are embedded as base64."""
import base64
import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs" / "steps4-10"
OUT = ROOT / "segmentation_report.html"
OUT_EXTRA = ROOT / "extra_checks.html"
tpl = (ROOT / "src" / "report" / "template.html").read_text(encoding="utf-8")
style = (ROOT / "src" / "report" / "guide_style.css").read_text(encoding="utf-8").rstrip()  # the course guide's look
tpl = tpl.replace("{{STYLE}}", style)
tpl = tpl.replace("{{STEP8_10}}", (ROOT / "src" / "report" / "steps8_10.html").read_text(encoding="utf-8"))
SPLIT = "\n<!--EXTRA-CHECKS-PAGE-->\n"     # both pages are filled together, then split
extra = (ROOT / "src" / "report" / "extra_template.html").read_text(encoding="utf-8")
tpl = tpl + SPLIT + extra.replace("{{STYLE}}", style).replace("{{APPENDIX}}", (ROOT / "src" / "report" / "appendix.html").read_text(encoding="utf-8"))
e = html.escape
K_CHOSEN = int((D / "k_chosen.txt").read_text())
N_POOL = len(pd.read_parquet(D / "features_form.parquet"))   # Step 7's 5% line is a share of this pool
ROLECLS = {"form": ("r-form", "Form groups"), "describe": ("r-desc", "Describe"), "filter": ("r-filter", "Filter"),
           "leave out": ("r-out", "Leave out")}

r = pd.read_csv(D / "column_roles.csv")
order = {"form": 0, "filter": 1, "describe": 2, "leave out": 3}
r = r.sort_values("role", key=lambda s: s.map(order), kind="stable")
rows = "\n".join(f'<tr><td><code>{e(x.column)}</code></td><td><span class="role {ROLECLS[x.role][0]}">{ROLECLS[x.role][1]}</span></td>'
                 f"<td>{e(x.reason)}</td></tr>" for x in r.itertuples())
tpl = tpl.replace("{{ROLES}}", rows)

ev = pd.read_csv(D / "rule_evidence.csv")
def mc(v):
    return f"{v:g}" if abs(v) >= 0.01 or v == 0 else f"{v:.4f}"
rows = "\n".join(f'<tr{" class=\"pick\"" if x.fails_rule4 else ""}><td><code>{x.column}</code></td><td class="num">{mc(x.most_common)}</td>'
                 f'<td class="num">{x.most_common_pct:.1f}%</td><td class="num">{x.ratio_1st_2nd:.1f}×</td>'
                 f'<td class="num">{x.distinct:,}</td><td class="num">{x.max_abs_spearman:.2f} ({x._9})</td></tr>'
                 for x in ev.itertuples())
tpl = tpl.replace("{{EVIDENCE}}", rows)

p = pd.read_csv(D / "prepare_report.csv")
rows = "\n".join(f"<tr><td><code>{x.column}</code></td><td>{x.transform}</td><td class=\"num\">{x.raw_median:.4g}</td>"
                 f"<td class=\"num\">{x.raw_p99:.4g}</td><td class=\"num\">{x.raw_max:.4g}</td><td class=\"num\">{x.scaled_median:.2f}</td></tr>"
                 for x in p.itertuples())
tpl = tpl.replace("{{PREPARE}}", rows)

k = pd.read_csv(D / "kmeans_runs.csv")
tpl = tpl.replace("{{SIZES}}", "\n".join(f'<tr><td class="num">{x.k}</td><td>{x.group_sizes}</td></tr>' for x in k.itertuples()))

o = pd.read_csv(D / "options.csv")
rows = "\n".join(f'<tr><td class="num">{x.groups}</td><td class="num">{x.silhouette:.2f}</td><td>{x.band}</td>'
                 f'<td class="num">{x.negative_silhouette_pct:.1f}%</td><td class="num">{x.smallest_group:,} ({100 * x.smallest_group / N_POOL:.2f}%)</td>'
                 f'<td>{"Yes" if x.kept else "No: under 5%"}</td></tr>' for x in o.itertuples())
tpl = tpl.replace("{{OPTIONS}}", rows)
off = o.loc[~o.kept, "groups"].tolist()
tpl = tpl.replace("{{CROSSED}}", f"Crossed off: {' and '.join(map(str, off))} groups." if off else "None is crossed off.")

st = pd.read_csv(D / "stability_options.csv")
tpl = tpl.replace("{{STAB}}", "\n".join(f'<tr><td class="num">{x.groups}</td><td class="num">{x.weakest_group_jaccard:.2f}</td><td>{x.all_groups}</td><td>{"Yes" if x.stable else "No"}</td></tr>' for x in st.itertuples()))

pr = pd.read_csv(D / "group_profiles.csv", index_col=0)
dec = pd.read_csv(D / "decisions.csv").set_index("group")
COLS = ["items (median)", "avg item price x pool median", "bought on markdown, % items", "online, % items", "Ladieswear, % items",
        "Divided, % items", "weeks since last (median)", "last bought within 26 weeks, % cust", "purchase days year before (median)",
        "[describe] age (median)", "[describe] Menswear, % items", "[describe] Kids, % items", "[describe] 2 purchase days, % cust"]
rows = []
for g in pr.columns:
    c = pr[g]
    keep = g != "all" and dec.loc[int(g), "decision"] == "keep"
    tag = "th" if g == "all" else "td"
    cells = [f"{float(c[k]):.2f}" if "price" in k else f"{float(c[k]):.0f}" + ("%" if "%" in k else "") for k in COLS]
    ov = "" if g == "all" else f"{float(c['overlap (Step 8)']):.2f}"
    nm = c["name"] if g == "all" else f"{g}. {c['name']}"
    rows.append(f'<tr{" class=\"target\"" if keep else ""}><{tag}>{e(nm)}</{tag}><{tag} class="num">{int(float(c["customers"])):,} ({float(c["share_pct"]):.0f}%)</{tag}>'
                + "".join(f'<{tag} class="num">{v}</{tag}>' for v in cells) + f'<{tag} class="num">{ov}</{tag}></tr>')
tpl = tpl.replace("{{PROFILE}}", "\n".join(rows))

names = pd.read_csv(D / "names.csv", index_col=0).name
tpl = tpl.replace("{{DECISIONS}}", "\n".join(
    f'<tr{" class=\"target\"" if r.decision == "keep" else ""}><td>{g}. {e(names[g])}</td><td>{"Keep" if r.decision == "keep" else "Knock out"}</td><td>{e(r.reason)}</td></tr>'
    for g, r in dec.iterrows()))

fl = pd.read_csv(D / "target_filters.csv")
fl["step"] = fl.step.str.replace(r"mostly (online|store)", "mostly in the message's channel", regex=True)
piv = fl.pivot_table(index="step", columns="group", values="customers", sort=False)
tpl = tpl.replace("{{FILTERS}}", "\n".join(f'<tr><td>{e(s)}</td>' + "".join(f'<td class="num">{int(v):,}</td>' for v in r) + "</tr>"
                                            for s, r in piv.iterrows()))

# ---- Steps 1-3 tables, from outputs/steps1-3
D1 = ROOT / "outputs" / "steps1-3"
FUN = {"All customers": "All customers", "club_member_status == ACTIVE": "<code>club_member_status</code> = ACTIVE",
       "1-2 purchase days in last 12 months": "1–2 purchase days, 25 Sep 2019 – 22 Sep 2020",
       "reachable: FN == 1 and Active == 1": "Reachable: FN = 1 and Active = 1",
       "customer for > 12 months": "Bought in the year before (first purchase on or before 24 Sep 2019)"}
fu = pd.read_csv(D1 / "funnel.csv")
tpl = tpl.replace("{{FUNNEL}}", "\n".join(
    f'<tr{" class=\"pick\"" if i == len(fu) - 1 else ""}><td>{FUN.get(x.step, e(x.step))}</td><td class="num">{x.customers:,}</td></tr>'
    for i, x in enumerate(fu.itertuples())))
cl = pd.read_csv(D1 / "cleaning_log.csv")
tpl = tpl.replace("{{CLEANING}}", "\n".join(
    (f'<tr><th colspan="2">Customers left</th><th class="num">{x.affected:,}</th><th>{x.pct:.2f}% kept</th><th>{e(str(x.why))}</th></tr>' if x.table == "result" else
     f'<tr><td>{e(x.table)}</td><td>{e(x.problem)}</td><td class="num">{x.affected:,}</td><td>{e(x.decision)}</td><td>{e(str(x.why))}</td></tr>')
    for x in cl.itertuples()))
dd = pd.read_csv(D1 / "data_dictionary.csv")
KIND = {"customers": "Account / person", "transactions": "Behaviour", "articles": "What was bought"}
tpl = tpl.replace("{{DICT}}", "\n".join(
    f'<tr><td>{e(x.table)}</td><td><code>{e(x.column)}</code></td><td>{e(str(x.meaning))}</td><td>{KIND.get(x.table, "")}</td>'
    f'<td class="num">{x.missing_pct:.1f}%</td><td class="num">{int(x.distinct):,}</td></tr>' for x in dd.itertuples()))

b = pd.read_csv(D / "baseline_2019.csv")
tpl = tpl.replace("{{BASELINE}}", "\n".join(
    f'<tr{" class=\"pick\"" if (x.warm.startswith("warm") and x.price == "usual price") else ""}><td>{"All" if x.channel == "all" else e(f"{x.channel}, {x.warm}, {x.price}")}</td><td class="num">{x.customers:,}</td><td class="num">{100 * x.bought_8w:.1f}%</td></tr>'
    for x in b.itertuples()))

m = pd.read_csv(D / "detectable_lift.csv")
tpl = tpl.replace("{{MDE}}", "\n".join(
    f'<tr><td>{x.group}</td><td>{e(x.arm)}</td><td class="num">{int(x.n):,}</td><td class="num">{int(x.control):,}</td><td class="num">{100 * x.baseline:.1f}%</td><td class="num">+{x.detectable_pp:.1f} pp</td></tr>'
    for x in m.itertuples()))


# ---- check with synthetic data (check_synthetic.py) and unit tests (tests/test_pipeline.py)
import subprocess
ut = subprocess.run([sys.executable, str(ROOT / "tests" / "test_pipeline.py")], capture_output=True, text=True, encoding="utf-8")
tpl = tpl.replace("{{UNIT}}", e(ut.stdout.strip().splitlines()[-1]))
fd = pd.read_csv(D / "synth_fidelity.csv").drop(columns="seed").groupby("method", sort=False).mean()
tpl = tpl.replace("{{SYN_FID}}", "\n".join(
    f'<tr><td>{e(i)}</td><td class="num">{x.single_field_error_pct:.1f}%</td><td class="num">{x.pair_link_error:.3f}</td>'
    f'<td class="num">{x.lad_div_link_V:.2f}</td><td class="num">{x.impossible_pct:.1f}%</td></tr>' for i, x in fd.iterrows()))
sg = pd.read_csv(D / "synth_segmentation.csv").drop(columns="seed").groupby("method", sort=False).mean()
tpl = tpl.replace("{{SYN_SEG}}", "\n".join(
    f'<tr{" class=\"pick\"" if i.startswith("1.") else ""}><td>{e(i)}</td><td class="num">{x.ari_on_real:.2f}</td><td class="num">{x.real_groups_found:.1f}</td>'
    f'<td class="num">{x.target_groups_1to3_jaccard:.2f}</td><td class="num">{x.silhouette:.3f}</td></tr>' for i, x in sg.iterrows()))
gr = pd.read_csv(D / "synth_groups.csv")
gr = gr[~gr.method.str.startswith("planted")].groupby(["method", "group"], sort=False).best_jaccard.mean().unstack()
tpl = tpl.replace("{{SYN_GH}}", "".join(f'<th class="num">{g}</th>' for g in gr.columns))
tpl = tpl.replace("{{SYN_GROUPS}}", "\n".join(
    f'<tr><td>{e(i)}</td>' + "".join(f'<td class="num"{" style=\"color:#b91c1c;font-weight:600\"" if v < .75 else ""}>{v:.2f}</td>' for v in r) + "</tr>"
    for i, r in gr.iterrows()))
pl = pd.read_csv(D / "synth_planted.csv").drop(columns="seed").groupby("generator", sort=False).mean()
tpl = tpl.replace("{{SYN_PLANT}}", "\n".join(
    f'<tr><td>{e(i)}</td><td class="num">{x.ari_vs_true_group:.2f}</td><td class="num">{x.ceiling_ari_knowing_recipe:.2f}</td>'
    f'<td class="num">{x.ceiling_correct_pct:.0f}%</td><td class="num">{x.true_groups_found:.1f} / {x.ceiling_groups_found:.0f}</td></tr>' for i, x in pl.iterrows()))


cp = pd.read_csv(D / "synth_copies.csv")
tpl = tpl.replace("{{SYN_COPIES}}", "\n".join(
    f'<tr><td>{e(x.data)}</td><td class="num">{x.exact_copy_of_training_pct:.1f}%</td><td class="num">{x.median_distance_to_closest:.3f}</td></tr>'
    for x in cp.itertuples()))
pm = pd.read_csv(D / "synth_planted_methods.csv").drop(columns="seed").groupby(["generator", "method"], sort=False).mean().reset_index()
tpl = tpl.replace("{{SYN_PLANT_METHODS}}", "\n".join(
    f'<tr{" class=\"pick\"" if x.method.startswith("k-means") else ""}><td>{e(x.generator)}</td><td>{e(x.method)}</td>'
    f'<td class="num">{x.ari_vs_true_group:.2f}</td><td class="num">{x.ceiling_ari_knowing_recipe:.2f}</td><td class="num">{x.true_groups_found:.1f}</td></tr>'
    for x in pm.itertuples()))


wb = pd.read_csv(D / "what_they_buy.csv")
seas = pd.read_csv(D / "what_they_buy_season.csv").query("season == 'summer'").set_index("group").share_pct
gp = pd.read_csv(D / "group_profiles.csv", index_col=0)
nm = pd.read_csv(D / "names.csv").set_index("group").name
kept_g = pd.read_csv(D / "decisions.csv").query("decision == 'keep'").group
rows = []
for g in kept_g:
    top = wb[wb.group == g].nlargest(3, "x_pool")
    men, kid = float(gp.loc["[describe] Menswear, % items", str(g)]), float(gp.loc["[describe] Kids, % items", str(g)])
    rows.append(f'<tr><td>{g}. {e(nm[g])}</td><td>' + ", ".join(f"{e(x.product_type)} ×{x.x_pool:.1f} ({x.share_pct:.0f}%)" for x in top.itertuples())
                + f'</td><td class="num">{seas[g]:.0f}%</td><td class="num">{men:.0f}% / {kid:.0f}%</td></tr>')
tpl = tpl.replace("{{BUY}}", "\n".join(rows))

ro = pd.read_csv(D / "rule_by_option.csv")
tpl = tpl.replace("{{RULE_BY_OPTION}}", "\n".join(
    f'<tr{" class=\"pick\"" if x.groups == K_CHOSEN else ""}><td class="num">{x.groups}</td><td class="num">{x.kept_groups}</td><td class="num">{x.customers_in_kept:,}</td>'
    f'<td class="num">{x.mixed_in_pct:.1f}%</td><td class="num">{x.over_36_weeks_pct:.1f}%</td><td class="num">{x.smallest_group_pct:.2f}%</td></tr>'
    for x in ro.itertuples()))

ws = pd.read_csv(D / "sensitivity_weeks.csv")
# ---- Step 1: who the "bought in the year before" rule removes (step01b_tenure_check.py)
tc = pd.read_csv(ROOT / "outputs" / "steps1-3" / "tenure_check.csv")
tpl = tpl.replace("{{TENURE}}", "\n".join(
    f'<tr><td>{e(x.who)}</td><td class="num">{x.customers:,}</td><td class="num">{x.two_days_pct:.0f}%</td>'
    f'<td class="num">{x.median_weeks_since_last:.0f}</td><td class="num">{x.online_only_pct:.0f}%</td><td class="num">{x.median_age:.0f}</td>'
    f'<td class="num">{"" if pd.isna(x.first_seen_in_last_13_weeks_pct) else f"{x.first_seen_in_last_13_weeks_pct:.0f}%"}</td></tr>'
    for x in tc.itertuples()))

# ---- Step 10: offer vs no offer, later pilot (step10b), beyond the line and BG/NBD (step10d)
dx = pd.read_csv(D / "detectable_extra.csv").set_index("question")
off, pil = dx.iloc[0], dx.iloc[1]
tpl = tpl.replace("{{OFFER_N}}", f"{int(off.n):,}").replace("{{OFFER_PP}}", f"{off.detectable_pp:.1f}").replace("{{PILOT_PP}}", f"{pil.detectable_pp:.1f}")
bo_ = pd.read_csv(D / "backtest_outcome.csv").set_index("label").bought_again_pct
tpl = (tpl.replace("{{BEYOND_ALL}}", f"{bo_['Beyond the 26-week line (all groups)']:.1f}")
          .replace("{{BEYOND_MID}}", f"{bo_['Beyond the line: 26-36 weeks']:.1f}")
          .replace("{{BEYOND_OLD}}", f"{bo_['Beyond the line: over 36 weeks']:.1f}"))
bg = pd.read_csv(D / "backtest_bgnbd.csv").set_index("what").value
bgv = lambda k: bg[k]
L1, L2 = "list: plain rules (warm, usual price)", "list: same size, highest BG/NBD among usual price"
L3, L4 = "BG/NBD list members beyond the 26-week line", "plain-rule members the BG/NBD list leaves out"
for k, v in {"{{BG_PRED}}": bgv("predicted purchase days per customer in the 8 weeks"),
             "{{BG_ACT}}": bgv("actual purchase days per customer in the 8 weeks"),
             "{{BG_AUC}}": f'{float(bgv("AUC BG/NBD expected purchase days")):.2f}',
             "{{BG_REC}}": f'{float(bgv("AUC weeks since last purchase (today\'s rule)")):.2f}',
             "{{BG_N}}": f'{int(bgv(L1 + ": customers")):,}', "{{BG_RULES}}": bgv(L1 + ": bought again %"),
             "{{BG_RATE}}": bgv(L2 + ": bought again %"), "{{BG_SWAP}}": f'{int(bgv(L3 + ": customers")):,}',
             "{{BG_IN}}": bgv(L3 + ": bought again %"), "{{BG_OUT}}": bgv(L4 + ": bought again %")}.items():
    tpl = tpl.replace(k, str(v))
BGLAB = {"predicted purchase days per customer in the 8 weeks": "Predicted purchase days per customer, 8 hidden weeks",
         "actual purchase days per customer in the 8 weeks": "Actual purchase days per customer, 8 hidden weeks",
         "AUC weeks since last purchase (today's rule)": "AUC: weeks since the last purchase (today's rule)",
         "AUC BG/NBD expected purchase days": "AUC: BG/NBD expected purchase days",
         "AUC BG/NBD probability still active": "AUC: BG/NBD probability the member is still active",
         "AUC overdue against own rhythm (lower = more likely)": "AUC: weeks since last ÷ the member's own usual gap",
         L1 + ": bought again %": f"Plain rules list ({int(bgv(L1 + ': customers')):,}): bought again",
         L2 + ": bought again %": "BG/NBD list of the same size: bought again",
         L3 + ": bought again %": f"Members it adds from beyond 26 weeks ({int(bgv(L3 + ': customers')):,}): bought again",
         L4 + ": bought again %": f"Warm members it drops ({int(bgv(L4 + ': customers')):,}): bought again"}
tpl = tpl.replace("{{BGNBD}}", "\n".join(f'<tr><td>{e(lab)}</td><td class="num">{bg[k]}{"%" if k.endswith("%") else ""}</td></tr>' for k, lab in BGLAB.items()))
pa = bg["fitted parameters r, alpha, a, b"].split(", ")
tpl = tpl.replace("{{BGNBD_TEXT}}", (
    f"The model is well calibrated in total ({bgv('predicted purchase days per customer in the 8 weeks')} predicted against "
    f"{bgv('actual purchase days per customer in the 8 weeks')} actual). Its drop-out part hardly matters here: the fitted a and b "
    f"({float(pa[2]):,.0f} and {float(pa[3]):,.0f}) give every member the same chance of dropping out after a purchase, about "
    f"{100 * float(pa[2]) / (float(pa[2]) + float(pa[3])):.0f}%. That is why the "
    f"'still active' probability ranks buyers worse than recency, while the expected number of purchases ranks them a little better. "
    f"Comparing time since the last purchase with each member's own usual gap does not help (AUC "
    f"{float(bgv('AUC overdue against own rhythm (lower = more likely)')):.2f}): with only a few purchase days in two years, "
    f"a member's 'usual gap' is mostly noise. Conclusion: the rhythm model is a modest improvement for ranking colder members, "
    f"not a reason to replace the 26-week line."))

# ---- Step 10: the guide's seven conditions, for the three targets
pr = pd.read_csv(D / "group_profiles.csv", index_col=0)
sg = pd.read_csv(D / "stability_groups.csv").query("k == @K_CHOSEN").set_index("group")
cg = pd.read_csv(D / "backtest_outcome.csv").query("kind == 'campaign_group'")
cg = {int(l.split(".")[0]): v for l, v in zip(cg.label, cg.bought_again_pct)}
dd = pd.read_csv(D / "decisions.csv").set_index("group")
tg = [g for g in dd.index if dd.decision[g] == "keep"]
cl = pd.read_csv(D / "campaign_list.csv").group.value_counts()
def ch(g):
    c = "online only" if dd.channel[g] == "online" else "store only"
    return f"{float(pr.loc[f'{c}, % cust', str(g)]):.0f}% {c}"
CRIT = [("Large enough", "at least 5% of the pool (Step 7)", lambda g: f"{int(float(pr.loc['customers', str(g)])):,} ({float(pr.loc['share_pct', str(g)]):.0f}%)"),
        ("Identifiable", "placed from purchase data; customers on the list after the filters", lambda g: f"{cl[g]:,}"),
        ("Reachable", "all get the newsletter; members using the group's one channel", ch),
        ("Different", "Ladieswear share of pieces (member average); the groups also differ in channel (Step 9)", lambda g: f"{float(pr.loc['Ladieswear, % items', str(g)]):.0f}%"),
        ("Responsive", "came back by themselves in the backtest: the bar the campaign must beat", lambda g: f"{cg[g]:.1f}%"),
        ("Stable", "average overlap when found again in 100 bootstrap samples (Step 8)", lambda g: f"{sg.mean_jaccard[g]:.2f}"),
        ("Actionable", "a message and an offer of its own (above)", lambda g: "yes")]
tpl = tpl.replace("{{CRITERIA}}", "\n".join(
    f"<tr><td>{c}</td><td>{e(how)}</td>" + "".join(f'<td class="num">{e(str(fn(g)))}</td>' for g in tg) + "</tr>" for c, how, fn in CRIT))

sp = pd.read_csv(D / "sale_proxy.csv")
tpl = tpl.replace("{{SALE_PROXY}}", "\n".join(
    f'<tr{" class=\"pick\"" if "today" in x.definition else ""}><td>{e(x.definition)}</td><td class="num">{100 * x.mean_sale_share:.0f}%</td>'
    f'<td class="num">{x.ari_vs_today:.2f}</td><td>{x.groups_kept.replace(" ", ", ")}</td><td class="num">{x.campaign:,}</td>'
    f'<td class="num">{x.same_people_jaccard:.2f}</td><td class="num">{x.campaign_from_today_targets_1_3_pct:.0f}%</td>'
    f'<td class="num">{x.campaign_from_today_divided_6_7_pct:.0f}%</td></tr>' for x in sp.itertuples()))
oth = sp[~sp.definition.str.contains("today")]
tpl = tpl.replace("{{SALE_PROXY_TEXT}}", (
    f"Under every definition the same three targets are kept, with the same profiles, and no lapsing group gets in. The list has "
    f"{oth.campaign.min():,}–{oth.campaign.max():,} customers instead of 31,485, and {100 * oth.same_people_jaccard.min():.0f}–"
    f"{100 * oth.same_people_jaccard.max():.0f}% of the two lists' combined members are on both (Jaccard). What does move is the Online Divided group (7): "
    f"under two of the three other definitions it also passes the rule. That fits the rest of the report, which finds the Divided groups "
    f"sitting right on the line. The customers in each group change more (ARI {oth.ari_vs_today.min():.2f}–{oth.ari_vs_today.max():.2f}) "
    f"because the sale share is one of the eight forming columns. So the conclusion holds, while the exact list depends on the "
    f"definition, which is one more reason to build the final list with plain rules."))

tpl = tpl.replace("{{WEEKS_SENS}}", "\n".join(
    f'<tr{" class=\"pick\"" if x.weeks == 26 else ""}><td class="num">{x.weeks}</td><td>{x.groups_kept.replace(" ", ", ")}</td>'
    f'<td class="num">{x.campaign:,}</td><td class="num">{x.plain_rules:,}</td><td class="num">{x.rare_shoppers_beyond:,}</td></tr>'
    for x in ws.itertuples()))

bo = pd.read_csv(D / "backtest_outcome.csv")
tpl = tpl.replace("{{BT_OUTCOME}}", "\n".join(
    f'<tr{" class=\"pick\"" if x.decision == "keep" else ""}><td>{"<strong>" if x.kind == "list" else ""}{e(x.label)}{"</strong>" if x.kind == "list" else ""}</td>'
    f'<td>{e(x.decision) if isinstance(x.decision, str) else ""}</td><td class="num">{x.customers:,.0f}</td><td class="num">{x.bought_again_pct:.1f}%</td>'
    f'<td class="num">{x.ci_low:.1f}–{x.ci_high:.1f}%</td><td class="num">{x.two_plus_days_pct:.1f}%</td><td class="num">{x.mean_days:.2f}</td></tr>'
    for x in bo[bo.kind.isin(["group", "list"])].itertuples()))
bs = pd.read_csv(D / "backtest_stability.csv")
bj = bs[bs.group > 0].jaccard_refit_vs_today
tpl = tpl.replace("{{BT_STAB}}", f"The same groups come back that day: on the 28 July customers, k-means fitted on their own data agrees with today's model "
                  f"(adjusted Rand {bs[bs.group == 0].jaccard_refit_vs_today.iloc[0]:.2f}; each group {bj.min():.2f}–{bj.max():.2f} Jaccard). "
                  f"79% of the 28 July customers are also in today's pool, so this is not a fully independent check.")
tp = pd.read_csv(D / "timing_profile.csv")
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
tgt = set(pd.read_csv(D / "decisions.csv").query("decision == 'keep'").group)
tpl = tpl.replace("{{TIMING}}", "\n".join(
    f'<tr{" class=\"pick\"" if x.group in tgt else ""}><td>{x.group}. {e(x.name)}</td><td class="num">{MONTHS[int(x.usual_last_month) - 1]}</td>'
    f'<td class="num">{x.sale_months_share_pct:.0f}%</td><td class="num">{x.weekend_share_pct:.0f}%</td><td class="num">{x.bought_in_closure_pct:.0f}%</td>'
    f'<td class="num">{x.same_season_last_year_pct:.0f}%</td><td class="num">{x.median_gap_weeks:.0f}</td></tr>' for x in tp.itertuples()))


# ---- Step 4: descriptive statistics of the 13 candidate columns (step04b_describe_columns.py)
def num(v):
    if pd.isna(v):
        return ""
    if float(v).is_integer() and abs(v) >= 1:
        return f"{v:,.0f}"
    return f"{v:.3g}" if abs(v) < 10 else f"{v:,.1f}"


ds = pd.read_csv(D / "describe_columns.csv")
tpl = tpl.replace("{{DESC}}", "\n".join(
    f'<tr><td><code>{e(x.column)}</code></td><td class="num">{int(x.missing):,}</td><td class="num">{x.zero_pct:.0f}%</td>'
    + "".join(f'<td class="num">{num(getattr(x, c))}</td>' for c in ["mean", "sd", "min", "p25", "median", "p75", "p99", "max"])
    + f'<td class="num">{x.skew:.1f}</td></tr>' for x in ds.itertuples()))

# ---- Step 8 check: fewer columns, dimension reduction (step08c_alternatives.py)
frag = ROOT / "src" / "report" / "alternatives.html"
tpl = tpl.replace("{{ALTERNATIVES}}", frag.read_text(encoding="utf-8") if frag.exists() else "")
ac = pd.read_csv(D / "alternatives_columns.csv")
serves = (ac.kept_groups >= 3) & (ac.smallest_pct >= 5)
today = ac.n_columns == ac.n_columns.max()
ac["verdict"] = np.where(today, "today", np.where(ac.passes_all, "passes",
                         np.where(serves, "unstable", "fails: under 3 targets or a group under 5%")))
pick = pd.concat([ac.loc[ac[~today].groupby("n_columns").silhouette.idxmax()],
                  ac[ac.passes_all & ~today].sort_values("mixing_pct").head(5), ac[today]]).drop_duplicates("columns")
pick = pick.sort_values(["verdict", "n_columns"], key=lambda c: c.map({"today": 0, "passes": 1,
                        "unstable": 2, "fails: under 3 targets or a group under 5%": 3}) if c.name == "verdict" else c)
fmt = lambda v, f: "" if pd.isna(v) else f.format(v)
tpl = tpl.replace("{{ALT_COMBOS}}", "\n".join(
    f'<tr{" class=\"pick\"" if r.verdict == "today" else ""}><td>{e(r.columns.replace("_share", "").replace("_", " "))}</td>'
    f'<td class="num">{r.n_columns}</td><td class="num">{r.silhouette:.2f}</td><td class="num">{r.smallest_pct:.1f}%</td>'
    f'<td class="num">{r.kept_groups}</td><td class="num">{fmt(r.mixing_pct, "{:.0f}%")}</td><td class="num">{fmt(r.stability, "{:.2f}")}</td>'
    f'<td>{e(r.verdict)}</td></tr>' for r in pick.itertuples()))
tpl = tpl.replace("{{ALT_N}}", f"{len(ac)}").replace("{{ALT_PASS}}", f"{int((ac.passes_all & ~today).sum())}") \
         .replace("{{ALT_SERVE}}", f"{int((serves & ~today).sum())}") \
         .replace("{{ALT_HIGHER}}", f"{int((ac.silhouette > ac[today].silhouette.iloc[0]).sum())}")
best = ac[ac.passes_all & ~today].sort_values("mixing_pct").iloc[0]
now = ac[today].iloc[0]
tpl = tpl.replace("{{ALT_BEST_N}}", f"{best.n_columns}").replace("{{ALT_BEST_COLS}}", e(best.columns)) \
         .replace("{{ALT_BEST_MIX}}", f"{best.mixing_pct:.0f}").replace("{{ALT_TODAY_MIX}}", f"{now.mixing_pct:.0f}") \
         .replace("{{ALT_BEST_CAMP}}", f"{best.campaign:,}").replace("{{ALT_TODAY_CAMP}}", f"{now.campaign:,}")
dr = pd.read_csv(D / "alternatives_dr.csv")
tpl = tpl.replace("{{ALT_DR}}", "\n".join(
    f'<tr{" class=\"pick\"" if r.method.startswith("none") else ""}><td>{e(r.method)}</td><td class="num">{r.silhouette_reduced:.2f}</td>'
    f'<td class="num">{r.silhouette_original:.2f}</td><td class="num">{r.smallest_pct:.1f}%</td><td class="num">{r.kept_groups}</td>'
    f'<td class="num">{fmt(r.mixing_pct, "{:.0f}%")}</td><td class="num">{r.same_targets_as_today:.2f}</td>'
    f'<td class="num">{r.stability:.2f}</td><td>{e(r.stability_measure)}</td></tr>' for r in dr.itertuples()))


# ---- Step 5 check: other scalings and multivariate outliers (check_preparation.py)
sc = pd.read_csv(D / "check_scaling.csv")
tpl = tpl.replace("{{SCALING}}", "\n".join(
    f'<tr{" class=\"pick\"" if r.variant.startswith("today") else ""}><td>{e(r.variant)}</td><td class="num">{r.silhouette:.2f}</td>'
    f'<td class="num">{r.smallest_pct:.1f}%</td><td class="num">{r.kept_groups}</td><td class="num">{r.mixing_pct:.0f}%</td>'
    f'<td class="num">{r.same_targets_as_today:.2f}</td><td class="num">{r.stability:.2f}</td></tr>' for r in sc.itertuples()))
op = pd.read_csv(D / "check_outlier_profile.csv")
tpl = tpl.replace("{{OUTLIER_PROFILE}}", "\n".join(
    f'<tr><td>{e(r.who)}</td><td class="num">{r.customers:,}</td><td class="num">{r.pieces_median:.0f}</td>'
    f'<td class="num">{r.price_x_median:.2f}</td><td class="num">{r.on_sale_pct:.0f}%</td><td class="num">{r.online_pct:.0f}%</td>'
    f'<td class="num">{r.divided_pct:.0f}%</td><td class="num">{r.weeks_median:.0f}</td><td class="num">{r.in_target_groups_pct:.0f}%</td></tr>'
    for r in op.itertuples()))
oc = pd.read_csv(D / "check_outliers.csv")
tpl = tpl.replace("{{OUTLIERS}}", "\n".join(
    f'<tr{" class=\"pick\"" if r.variant.startswith("today") else ""}><td>{e(r.variant)}</td><td class="num">{r.customers:,}</td>'
    f'<td class="num">{r.kept_groups}</td><td class="num">{r.mixing_pct:.0f}%</td><td class="num">{r.same_targets_as_today:.2f}</td>'
    f'<td class="num">{fmt(r.same_groups_ARI, "{:.2f}")}</td><td class="num">{r.stability:.2f}</td></tr>' for r in oc.itertuples()))

# ---- Step 7: other scores and the Bayesian mixture (step07b_indices.py)
ix = pd.read_csv(D / "indices.csv")
bm = pd.read_csv(D / "bayes_mixture.csv")
kept = sorted(bm.groups_kept.unique())
tpl = tpl.replace("{{IDX_ELBOW}}", f"{ix.groups[ix.elbow].iloc[0]}").replace("{{IDX_SIL}}", f"{ix.groups[ix.silhouette.idxmax()]}") \
         .replace("{{IDX_CH}}", f"{ix.groups[ix.calinski_harabasz.idxmax()]}").replace("{{IDX_DB}}", f"{ix.groups[ix.davies_bouldin.idxmin()]}") \
         .replace("{{BGM_KEPT}}", " or ".join(f"all {k}" if k == 10 else str(k) for k in kept))

# ---- Step 10: the Bayesian reading of the test, simulated (step10c_test_design.py)
bt = pd.read_csv(D / "bayes_test.csv")
rows = []
for (g, arm), d in bt.groupby(["group", "arm"], sort=False):
    v = d.set_index("true_lift_pp").says_works_pct
    rows.append(f'<tr><td>{g}: {e(arm)}</td>' + "".join(f'<td class="num">{v.get(x, float("nan")):.0f}%</td>' for x in (0, 1, 2, 3, 5))
                + f'<td class="num">{d.interval_width_pp.median():.1f} points</td></tr>')
tpl = tpl.replace("{{BAYES}}", "\n".join(rows))

def embed(m):
    f = D / f"{m.group(1)}.png"
    if not f.exists():
        sys.exit(f"missing figure {f}")
    return "data:image/png;base64," + base64.b64encode(f.read_bytes()).decode()


tpl = re.sub(r"\{\{img:([\w-]+)\}\}", embed, tpl)
left = re.findall(r"\{\{[^}]+\}\}", tpl)
if left:
    sys.exit(f"unfilled: {left}")
main, extra = tpl.split(SPLIT)
OUT.write_text(main, encoding="utf-8")
OUT_EXTRA.write_text(extra, encoding="utf-8")
for o in (OUT, OUT_EXTRA):
    print(f"wrote {o.name}: {o.stat().st_size / 1e6:.2f} MB")

# the numbers written in sentences must still match the results (tests/test_report_numbers.py)
chk = subprocess.run([sys.executable, str(ROOT / "tests" / "test_report_numbers.py")], capture_output=True, text=True, encoding="utf-8")
print(chk.stdout.strip().splitlines()[-1])
if chk.returncode:
    sys.exit("a number in the report's text no longer matches outputs/:\n" + chk.stdout)
