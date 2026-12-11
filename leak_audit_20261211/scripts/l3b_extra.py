# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Leak audit step 3b. AUROC after (i) dropping only the negatives that resemble E1's training negatives, (ii) dropping positives/negatives from papers that also contributed peptides to the E1 training table.
# Inputs  : out/eval_master.tsv, out/scores/*_all.tsv, out/pos/pos_table.tsv, leak_audit_20261211/out/sim_e1_*.tsv, paper_overlap.tsv.
# Outputs : leak_audit_20261211/out/auroc_extra.tsv, auroc_extra_diffs.tsv.
# Runs from this pack alone: yes
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = d34b0916dbc6be74
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""leak audit step 3b: (i) drop ONLY the negatives that resemble E1's training negatives; (ii) drop positives/negatives from papers that also contributed peptides to the E1 training table (via the DBAASP snapshot)."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the pack folder
KP = os.environ.get("KP", os.path.join(ROOT, "external")); B = os.environ.get("IVV_BASE", ROOT); LA = B + "/leak_audit_20261211"; O = LA + "/out/"
sys.path.insert(0, B + "/scripts"); sys.argv = ["x", "none"]
import s5_analysis_v2 as S
S.OUT = O + "s5copy/"; TH, C = S.calibration(); M = S.M
E = pd.concat([pd.read_csv(O + f"sim_e1_{q}.tsv", sep="\t") for q in ("lit", "easy", "chg")]).drop_duplicates("qid").set_index("qid")
M = M.merge(pd.read_csv(B + "/out/pos/pos_table.tsv", sep="\t", dtype=str, keep_default_na=False)[["seq", "papers_all"]].drop_duplicates("seq"), on="seq", how="left", suffixes=("", "_p")).fillna("")
bn = M.id.map(E.best_id_neg).astype(float); bp = M.id.map(E.best_id_pos).astype(float)
S.M["papers_all"] = M.papers_all.values
PO = pd.read_csv(O + "paper_overlap.tsv", sep="\t"); bad = set(PO[PO.n_of_those_in_E1_train > 0].paper)
inbad = M.papers_all.map(lambda s: any(p in bad for p in s.split("|") if p))
P0 = S.P0; H1 = S.H1; H2 = S.H2
print("positives on papers that also gave E1 training peptides:", int((P0 & inbad).sum()), "of", int(P0.sum()), "| H1 negatives:", int((H1 & inbad).sum()), "of", int(H1.sum()), "| papers:", len(bad))
cfgs = []
def add(name, pos, neg_extra, sel, kind="hard", tag=""):
    c = S.cfg(name, "x", pos, kind, neg_extra=neg_extra, hard_sel=sel); c["nb"] = 1000; c["tag"] = tag; cfgs.append(c)
T = pd.Series(True, index=M.index)
add("基线 难阴性", T, T, "H1H2", tag="a"); add("基线 H2", T, T, "H2", tag="a"); add("基线 H1", T, T, "H1", tag="a")
for t in (0.5, 0.6):
    ok = ~(bn >= t)
    add(f"只剔与训练阴性相似(≥{t})的阴性 难阴性", T, ok, "H1H2", tag="b"); add(f"只剔与训练阴性相似(≥{t})的阴性 H2", T, ok, "H2", tag="b"); add(f"只剔与训练阴性相似(≥{t})的阴性 H1", T, ok, "H1", tag="b")
ok = ~inbad
add("剔同论文(也出过E1训练肽)的阳性和阴性 难阴性", ok, ok, "H1H2", tag="c"); add("剔同论文 H1", ok, ok, "H1", tag="c")
R, D = [], []
for c in cfgs:
    r, d = S.evaluate(c, TH)
    if r is None: continue
    R += [x for x in r if x["metric"] == "auroc"]; D += [x for x in d if x["metric"] == "d_auroc"]
R = pd.DataFrame(R); D = pd.DataFrame(D); R.to_csv(O + "auroc_extra.tsv", sep="\t", index=False); D.to_csv(O + "auroc_extra_diffs.tsv", sep="\t", index=False)
rows = []
for c in cfgs:
    x = R[R.config == c["name"]]
    if not len(x): continue
    e = x[x.model == "E1"].iloc[0]; dd = D[D.config == c["name"]]
    row = {"设置": c["name"], "阳性": int(e.n_pos), "阴性": int(e.n_neg), "论文": int(e.pos_papers), "E1": f"{e.point:.2f} [{e.lo:.2f},{e.hi:.2f}]"}
    for m in S.MODELS:
        if m != "E1": row[m[:8]] = f"{x[x.model==m].iloc[0].point:.2f}"
    row["E1好于"] = f"{int((dd.verdict=='E1 better').sum())}/7"; rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
