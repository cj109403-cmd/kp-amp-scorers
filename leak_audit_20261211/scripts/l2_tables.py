# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Leak audit step 2a. Residual near-relative counts per group, top-20 closest pairs, identity distributions, peers' training overlap, substring relations; writes LEAK_TABLES.md.
# Inputs  : leak_audit_20261211/out/sim_*.tsv WITH the best_ref columns (the shipped copies have best_ref / k_ref removed, so this script cannot be re-run from the pack), and the E1 training table.
# Outputs : out/LEAK_TABLES.md, top20_pairs_E1.tsv, substring_relations_E1.tsv.
# Runs from this pack alone: no (see inputs)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 937b1ae0097115c0
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""leak audit step 2a: residual-relative counts, top-20 pairs, H2 distribution, peers' training overlap, substring relations.  Reads out/sim_*.tsv.  Writes out/LEAK_TABLES.md + tsv."""
import os, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the pack folder
KP = os.environ.get("KP", os.path.join(ROOT, "external")); LA = os.environ.get("IVV_BASE", ROOT) + "/leak_audit_20261211"; O = LA + "/out/"
def load(ref, qs): return pd.concat([pd.read_csv(O + f"sim_{ref}_{q}.tsv", sep="\t", dtype={"best_id_pos": float, "best_id_neg": float}) for q in qs], ignore_index=True)
E = load("e1", ["lit", "easy", "chg"]); out = []
def pct(a, n): return f"{a} ({100*a/n:.0f}%)"
def table(D, sets, title):
    rows = []
    for s in sets:
        x = D[D.qset == s]; n = len(x); eith = ((x.best_id >= 0.6) | (x.k_best >= 0.6)).sum()
        rows.append([s, n, pct(int((x.best_id >= 0.6).sum()), n), pct(int((x.best_id >= 0.8).sum()), n), pct(int((x.k_best >= 0.6).sum()), n), pct(int((x.k_best >= 0.8).sum()), n), pct(int(eith), n), f"{x.best_id.median():.2f}", f"{x.best_id.max():.2f}"])
    out.append(f"### {title}\n\n| 组 | 条数 | 全局比对一致率≥0.6 | ≥0.8 | 3-mer包含度≥0.6 | ≥0.8 | 两法任一≥0.6 | 最像者中位数 | 最大 |\n|---|---|---|---|---|---|---|---|---|")
    out.extend(["| " + " | ".join(map(str, r)) + " |" for r in rows]); out.append("")
table(E, ["POS", "H1", "H2", "EASY", "CHG"], "E1 训练表（7,508）：留下来的各组残留近亲（新算法）")
table(E, ["POS_X", "H1_X", "H2_X"], "方法自检：原隔离已剔除的序列（应被新算法大多重新抓到）")
# best ref label for residuals
rows = []
for s in ["POS", "H1", "H2"]:
    x = E[(E.qset == s) & (E.best_id >= 0.6)]; rows.append([s, len(x), int((x.best_ref_label == 1).sum()), int((x.best_ref_label == 0).sum())])
out.append("### 一致率≥0.6 的残留近亲，最像的那条训练序列是阳性还是阴性\n\n| 组 | 条数 | 最像者是训练阳性 | 最像者是训练阴性 |\n|---|---|---|---|"); out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]; out.append("")
# H2 / H1 distribution vs train negatives
rows = []
for s in ["POS", "H1", "H2"]:
    x = E[E.qset == s]
    for lab, col in (("对任意训练序列", "best_id"), ("对训练阴性(1,030)", "best_id_neg"), ("对训练阳性(6,478)", "best_id_pos")):
        v = x[col].dropna().values; rows.append([s, lab, f"{np.median(v):.2f}", f"{np.quantile(v,.9):.2f}", f"{(v>=0.5).mean()*100:.0f}%", f"{(v>=0.6).mean()*100:.0f}%", f"{(v>=0.7).mean()*100:.0f}%", f"{(v>=0.8).mean()*100:.0f}%"])
out.append("### 最像训练序列的一致率分布（新算法）\n\n| 组 | 比较对象 | 中位数 | 90分位 | ≥0.5 | ≥0.6 | ≥0.7 | ≥0.8 |\n|---|---|---|---|---|---|---|---|"); out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]; out.append("")
# peers
for ref, nm in (("ampeppy", "amPEPpy"), ("amplify", "AMPlify"), ("ampscanner", "AMP Scanner v2")):
    P = load(ref, ["lit", "easy"]); table(P, ["POS", "H1", "H2", "EASY"], f"{nm} 自己的训练文件（{ 'amPEPpy 22,941' if ref=='ampeppy' else ('AMPlify 7,797' if ref=='amplify' else 'AMP Scanner 3,164') } 条）")
# top-20
T = []
for s in ["POS", "H1", "H2", "EASY"]:
    x = E[E.qset == s].sort_values(["best_id", "k_best"], ascending=False).head(20).copy(); x["rank"] = range(1, len(x) + 1); T.append(x[["qset", "rank", "seq", "best_id", "best_ref", "best_ref_label", "k_best", "k_ref"]])
T = pd.concat(T); T.to_csv(O + "top20_pairs_E1.tsv", sep="\t", index=False)
out.append("### 残留最像的 20 对（全表在 top20_pairs_E1.tsv），每组前 5 对\n\n| 组 | 查询序列 | 最像训练序列 | 一致率 | 训练标签 |\n|---|---|---|---|---|")
for s in ["POS", "H1", "H2", "EASY"]:
    for _, r in T[T.qset == s].head(5).iterrows(): out.append(f"| {s} | {r.seq} | {r.best_ref} | {r.best_id:.2f} | {'阳性' if r.best_ref_label==1 else '阴性'} |")
out.append("")
# substring relations with E1 train
E1T = pd.read_csv(KP + "/e1_pack/data/dev_table.tsv", sep="\t", dtype=str); refs = [s.strip().upper() for s in E1T.sequence]; labs = E1T.label.values
rows = []; SUB = []
for s in ["POS", "H1", "H2", "EASY", "CHG"]:
    x = E[E.qset == s]; hit = 0
    for qid, q in zip(x.qid, x.seq):
        m = [i for i, r in enumerate(refs) if (q in r or r in q) and r != q]
        if m: hit += 1; SUB.append(dict(qset=s, qid=qid, seq=q, n_related=len(m), example=refs[m[0]], example_label=labs[m[0]]))
    rows.append([s, len(x), pct(hit, len(x))])
out.append("### 与 E1 训练序列有「子串」关系（查询是训练序列的一段，或训练序列是查询的一段；不含完全相同）\n\n| 组 | 条数 | 有子串关系 |\n|---|---|---|"); out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]; out.append("")
pd.DataFrame(SUB).to_csv(O + "substring_relations_E1.tsv", sep="\t", index=False)
open(O + "LEAK_TABLES.md", "w").write("\n".join(out)); print("\n".join(out))
