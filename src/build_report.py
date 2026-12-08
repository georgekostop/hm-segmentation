"""Build segmentation_report.html (Deliverable 1) from src/report/template.html + src/report/steps8_10.html.
Style = the <style> of the course's ten-step guide, saved as src/report/guide_style.css.
Tables for Steps 4-7 are filled from outputs/steps4-10/*.csv; figures are embedded as base64."""
import base64
import html
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs" / "steps4-10"
OUT = ROOT / "segmentation_report.html"
tpl = (ROOT / "src" / "report" / "template.html").read_text(encoding="utf-8")
style = (ROOT / "src" / "report" / "guide_style.css").read_text(encoding="utf-8").rstrip()  # the course guide's look
tpl = tpl.replace("{{STYLE}}", style)
tpl = tpl.replace("{{STEP8_10}}", (ROOT / "src" / "report" / "steps8_10.html").read_text(encoding="utf-8"))
e = html.escape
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
                 f'<td class="num">{x.negative_silhouette_pct:.1f}%</td><td class="num">{x.smallest_group:,} ({x.smallest_group_pct:.1f}%)</td>'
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

b = pd.read_csv(D / "baseline_2019.csv")
tpl = tpl.replace("{{BASELINE}}", "\n".join(
    f'<tr{" class=\"pick\"" if (x.warm.startswith("warm") and x.price == "usual price") else ""}><td>{"All" if x.channel == "all" else f"{x.channel}, {x.warm}, {x.price}"}</td><td class="num">{x.customers:,}</td><td class="num">{100 * x.bought_8w:.1f}%</td></tr>'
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


def embed(m):
    f = D / f"{m.group(1)}.png"
    if not f.exists():
        sys.exit(f"missing figure {f}")
    return "data:image/png;base64," + base64.b64encode(f.read_bytes()).decode()


tpl = re.sub(r"\{\{img:([\w-]+)\}\}", embed, tpl)
left = re.findall(r"\{\{[^}]+\}\}", tpl)
if left:
    sys.exit(f"unfilled: {left}")
OUT.write_text(tpl, encoding="utf-8")
print(f"wrote {OUT.name}: {OUT.stat().st_size / 1e6:.2f} MB")
