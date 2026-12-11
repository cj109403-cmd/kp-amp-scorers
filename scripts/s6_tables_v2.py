# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Stage 6. Formats the markdown result tables from out/analysis/metrics_*.tsv and diffs_*.tsv (formatting only, no new statistics).
# Inputs  : out/analysis/metrics_*.tsv, out/analysis/diffs_*.tsv.
# Outputs : out/analysis/REPORT_TABLES_v2.md.
# Runs from this pack alone: yes
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 248af627d3d763bd
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""indep_val_v2 stage 6: markdown tables from out/analysis/metrics_*.tsv and diffs_*.tsv (formatting only, no new statistics)."""
import os, glob, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the pack folder
B = os.environ.get("IVV_BASE", ROOT); A = B + "/out/analysis/"
Mt = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(A + "metrics_*.tsv"))], ignore_index=True)
Df = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(A + "diffs_*.tsv"))], ignore_index=True)
ORDER = ["E1", "amPEPpy", "Macrel", "AMPlify", "AMP Scanner v2", "ampir", "APEX (Kp, MIC predictor)", "Net charge"]
def cell(r, d=2, pct=False):
    if r is None or r.empty or np.isnan(r.point.iloc[0]): return "—"
    p, lo, hi = r.point.iloc[0], r.lo.iloc[0], r.hi.iloc[0]
    if pct: return f"{100*p:.0f}% [{100*lo:.0f}, {100*hi:.0f}]"
    return f"{p:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
def get(cfgname, model, metric): return Mt[(Mt.config == cfgname) & (Mt.model == model) & (Mt.metric == metric)]
def nline(cfgname):
    r = Mt[(Mt.config == cfgname) & (Mt.metric == "auroc")]
    return "" if r.empty else f"阳性 {int(r.n_pos.max())} 条/{int(r.pos_papers.iloc[0])} 篇；阴性 {int(r.n_neg.max())} 条/{int(r.neg_clusters.iloc[0])} 簇"
out = []
def table(title, cfgname, cols):
    out.append(f"\n### {title}\n{nline(cfgname)}\n")
    out.append("| 模型 | " + " | ".join(c[0] for c in cols) + " |"); out.append("|---|" + "---|" * len(cols))
    for m in ORDER:
        if Mt[(Mt.config == cfgname) & (Mt.model == m)].empty: continue
        out.append(f"| {m} | " + " | ".join(cell(get(cfgname, m, c[1]), pct=c[2]) for c in cols) + " |")
RANKC = [("AUROC", "auroc", False), ("AUPRC", "auprc", False), ("召回@FPR1%", "rec_fpr1", True), ("召回@FPR5%", "rec_fpr5", True)]
for cfgname, t in (("main_hard", "主表 A：难阴性"), ("main_easy", "主表 B：易阴性"), ("diag_charge", "诊断：电荷配对片段")):
    if not Mt[Mt.config == cfgname].empty: table(t, cfgname, RANKC)
def optable(title, cfgname, op):
    out.append(f"\n### {title}（{op}）\n{nline(cfgname)}\n")
    cols = [("召回", f"{op}:recall", True), ("假阳性率", f"{op}:fpr", True), ("精确率 阴:阳=10:1", f"{op}:prec_10to1", True), ("F1 阴:阳=10:1", f"{op}:f1_10to1", False), ("精确率 1:1", f"{op}:prec_1to1", True), ("F1 1:1", f"{op}:f1_1to1", False)]
    out.append("| 模型 | " + " | ".join(c[0] for c in cols) + " |"); out.append("|---|" + "---|" * len(cols))
    for m in ORDER:
        if get(cfgname, m, f"{op}:recall").empty or np.isnan(get(cfgname, m, f"{op}:recall").point.iloc[0]): continue
        out.append(f"| {m} | " + " | ".join(cell(get(cfgname, m, c[1]), pct=c[2]) for c in cols) + " |")
for cfgname in ("main_hard", "main_easy"):
    for op in ("D", "C5", "C1", "G5", "G1"):
        if not Mt[(Mt.config == cfgname) & (Mt.metric == f"{op}:recall")].dropna(subset=["point"]).empty: optable(f"固定判定线 · {cfgname}", cfgname, op)
out.append("\n### E1 减各模型（同一批重抽样内配对）\n")
out.append("| 配置 | 对比 | 指标 | 差 [95% 区间] | 结论 |"); out.append("|---|---|---|---|---|")
for _, r in Df[Df.config.isin(["main_hard", "main_easy", "diag_charge"])].iterrows():
    out.append(f"| {r.config} | {r.vs} | {r.metric} | {r.point:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {r.verdict} |")
out.append("\n### 稳健性（AUROC 点估计 [区间]；E1 与净电荷、其余模型取最高/最低）\n")
out.append("| 配置 | n阳性/n阴性/论文 | E1 | 净电荷 | 同行最好 | 同行最差 |"); out.append("|---|---|---|---|---|---|")
for cfgname in sorted(Mt.config.unique()):
    r = Mt[(Mt.config == cfgname) & (Mt.metric == "auroc")]
    if r.empty: continue
    peers = r[~r.model.isin(["E1", "Net charge"])]
    def c(m): 
        x = r[r.model == m]; return cell(x.assign(point=x.point), 2) if not x.empty else "—"
    best = peers.loc[peers.point.idxmax()] if not peers.empty else None; worst = peers.loc[peers.point.idxmin()] if not peers.empty else None
    out.append(f"| {cfgname} | {int(r.n_pos.max())}/{int(r.n_neg.max())}/{int(r.pos_papers.iloc[0])} | {c('E1')} | {c('Net charge')} | " + (f"{best.model} {best.point:.2f}" if best is not None else "—") + " | " + (f"{worst.model} {worst.point:.2f}" if worst is not None else "—") + " |")
open(A + "REPORT_TABLES_v2.md", "w").write("\n".join(out) + "\n"); print("\n".join(out[:60]))
