# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Leak audit step 2b. Re-computes the AUROCs after removing sequences that look related to the E1 training table (or to each peer's own training set) by the new similarity measures; re-uses s5_analysis_v2.py unchanged.
# Inputs  : out/eval_master.tsv, out/scores/*_all.tsv, leak_audit_20261211/out/sim_*.tsv.
# Outputs : leak_audit_20261211/out/auroc_after_removal.tsv, auroc_diffs_after_removal.tsv, s5copy/calibration_thresholds.tsv.
# Runs from this pack alone: yes (numpy + pandas; a few minutes)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 6d05f8e78d2142ae
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""leak audit step 2b: re-compute AUROC after removing near relatives (new similarity methods).  Re-uses the frozen s5_analysis_v2.py functions unchanged
(imported; its own outputs are redirected to leak_audit_20261211/out/s5copy/).  Cluster bootstrap by paper, 1000 resamples."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the pack folder
KP = os.environ.get("KP", os.path.join(ROOT, "external")); B = os.environ.get("IVV_BASE", ROOT); LA = B + "/leak_audit_20261211"; O = LA + "/out/"; os.makedirs(O + "s5copy", exist_ok=True)
sys.path.insert(0, B + "/scripts"); sys.argv = ["x", "none"]
import s5_analysis_v2 as S
S.OUT = O + "s5copy/"
TH, C = S.calibration(); M = S.M
def load(ref, qs): return pd.concat([pd.read_csv(O + f"sim_{ref}_{q}.tsv", sep="\t") for q in qs], ignore_index=True).drop_duplicates("qid").set_index("qid")
E = load("e1", ["lit", "easy", "chg"]); nw = M.id.map(E.best_id).astype(float); kk = M.id.map(E.k_best).astype(float)
masks = {"全部(基线)": pd.Series(True, index=M.index), "一致率<0.7": ~(nw >= 0.7), "一致率<0.6": ~(nw >= 0.6), "3-mer<0.6": ~(kk >= 0.6), "两法都<0.6": ~((nw >= 0.6) | (kk >= 0.6))}
cfgs = []
for lab, mk in masks.items():
    for sel, tag in (("H1H2", "难阴性(H1+H2)"), ("H1", "只 H1(71)"), ("H2", "只 H2(217)")):
        if sel == "H2" and lab not in ("全部(基线)", "一致率<0.6", "两法都<0.6"): continue
        c = S.cfg(f"{lab}|{tag}", "x", mk, "hard", neg_extra=mk, hard_sel=sel); c["tag"] = (lab, tag); cfgs.append(c)
    if lab in ("全部(基线)", "一致率<0.6", "两法都<0.6", "3-mer<0.6"):
        c = S.cfg(f"{lab}|易阴性", "x", mk, "easy", neg_extra=mk); c["tag"] = (lab, "易阴性"); cfgs.append(c)
# each peer's own training set: drop what looks related to THEIR training files (new methods), compare E1/peer/charge on the same rows
for ref, nm in (("ampeppy", "amPEPpy"), ("amplify", "AMPlify"), ("ampscanner", "AMP Scanner v2")):
    P = load(ref, ["lit", "easy"]); pn = M.id.map(P.best_id).astype(float); pk = M.id.map(P.k_best).astype(float)
    mk = ~((pn >= 0.6) | (pk >= 0.6))
    for kind, tag in (("hard", "难阴性"), ("easy", "易阴性")):
        c = S.cfg(f"{nm}自己训练集两法<0.6|{tag}", "x", mk, kind, neg_extra=mk, only_models=["E1", nm, "Net charge"]); c["tag"] = (f"剔{nm}训练近亲", tag); cfgs.append(c)
rows, drows = [], []
for c in cfgs:
    c["nb"] = 1000; r, d = S.evaluate(c, TH)
    if r is None: continue
    rows += [x for x in r if x["metric"] == "auroc"]; drows += [x for x in d if x["metric"] == "d_auroc"]
    print("done", c["name"], flush=True)
R = pd.DataFrame(rows); D = pd.DataFrame(drows); R.to_csv(O + "auroc_after_removal.tsv", sep="\t", index=False); D.to_csv(O + "auroc_diffs_after_removal.tsv", sep="\t", index=False)
lines = []
for tag in ["难阴性(H1+H2)", "只 H1(71)", "只 H2(217)", "易阴性", "难阴性", ]:
    for c in cfgs:
        if c["tag"][1] != tag: continue
        x = R[R.config == c["name"]]
        if not len(x): continue
        e = x[x.model == "E1"].iloc[0]; row = {"设置": c["tag"][0], "阳性": int(e.n_pos), "阴性": int(e.n_neg), "论文": int(e.pos_papers), "E1": f"{e.point:.2f} [{e.lo:.2f},{e.hi:.2f}]"}
        for m in S.MODELS:
            if m == "E1": continue
            y = x[x.model == m]
            row[m] = f"{y.iloc[0].point:.2f}" if len(y) else ""
        row["E1好于几个"] = ""
        dd = D[D.config == c["name"]]; row["E1好于几个"] = f"{int((dd.verdict=='E1 better').sum())}/{len(dd)}"
        lines.append((tag, row))
for tag in dict.fromkeys(t for t, _ in lines):
    print("\n##", tag); print(pd.DataFrame([r for t, r in lines if t == tag]).to_string(index=False))
