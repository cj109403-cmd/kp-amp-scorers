# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Leak audit step 4. AUROC after removing sequences that are a substring of an E1 training sequence (or contain one).
# Inputs  : out/eval_master.tsv, out/scores/*_all.tsv, leak_audit_20261211/out/substring_relations_E1.tsv.
# Outputs : leak_audit_20261211/out/auroc_substring_*.tsv.
# Runs from this pack alone: yes
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = b484d598be8f6c31
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""leak audit step 4: AUROC after removing sequences that are a substring of an E1 training sequence (or contain one)."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the pack folder
KP = os.environ.get("KP", os.path.join(ROOT, "external")); B = os.environ.get("IVV_BASE", ROOT); LA = B + "/leak_audit_20261211"; O = LA + "/out/"
sys.path.insert(0, B + "/scripts"); sys.argv = ["x", "none"]
import s5_analysis_v2 as S
S.OUT = O + "s5copy/"; TH, C = S.calibration(); M = S.M
sub = set(pd.read_csv(O + "substring_relations_E1.tsv", sep="\t").qid); ok = ~M.id.isin(sub)
cfgs = []
for nm, sel in (("难阴性(H1+H2)", "H1H2"), ("只 H1", "H1"), ("只 H2", "H2")):
    c = S.cfg(f"剔子串关系|{nm}", "x", ok, "hard", neg_extra=ok, hard_sel=sel); c["nb"] = 1000; cfgs.append(c)
rows = []
for c in cfgs:
    r, d = S.evaluate(c, TH); x = pd.DataFrame([a for a in r if a["metric"] == "auroc"]); e = x[x.model == "E1"].iloc[0]; dd = pd.DataFrame([a for a in d if a["metric"] == "d_auroc"])
    print(c["name"], int(e.n_pos), int(e.n_neg), f"E1 {e.point:.2f} [{e.lo:.2f},{e.hi:.2f}]", "E1好于", int((dd.verdict == "E1 better").sum()), "/7", {m: round(float(x[x.model == m].point.iloc[0]), 2) for m in S.MODELS if m != "E1"})
    x.to_csv(O + f"auroc_substring_{c['name'].split('|')[1]}.tsv", sep="\t", index=False)
