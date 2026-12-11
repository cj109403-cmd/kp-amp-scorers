# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Sanity helper for ampir: 'make' writes a 600-sequence FASTA from AMP Scanner v2's own test files; 'auc' reads ampir's output for it and prints the AUROC (>= 0.80 required). A check that the install works, not a performance claim.
# Inputs  : make <out.fasta> | auc <ampir_output.tsv>; the AMP Scanner v2 repository (env AMPSCANNER_REPO or default).
# Outputs : a FASTA, or one line with the AUROC.
# Runs from this pack alone: no (needs the AMP Scanner v2 repository)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 6895bf992ce085f1
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""Sanity helper for ampir (indep_val_v1 stage 4n).  make: write a 600-sequence fasta (300 AMP + 300 decoy test sequences >=10 aa of AMP Scanner v2's own test files, seed 20261210).
auc: read ampir's output for that fasta and print the AUROC of ampir_prob_mature.  This is a sanity check that the install works (AUROC >= 0.80), NOT a performance claim."""
import sys, random, csv
import os
REPO = os.environ.get("AMPSCANNER_REPO", os.path.join(os.environ.get("KP", "external"), "data_raw/ampscanner2/20261201/repo")).rstrip("/") + "/original-dataset/"
def rd(p):
    out, cur = [], ""
    for line in open(p):
        line = line.strip()
        if line.startswith(">"):
            if cur: out.append(cur)
            cur = ""
        else:
            cur += line
    if cur: out.append(cur)
    return out
if sys.argv[1] == "make":
    rng = random.Random(20261210)
    pos = [s for s in rd(REPO + "AMP.te.fa") if len(s) >= 10]; neg = [s for s in rd(REPO + "DECOY.te.fa") if len(s) >= 10]
    pos = rng.sample(pos, 300); neg = rng.sample(neg, 300)
    with open(sys.argv[2], "w", newline="\n") as fh:
        for i, s in enumerate(pos): fh.write(f">p{i}\n{s}\n")
        for i, s in enumerate(neg): fh.write(f">n{i}\n{s}\n")
else:
    from scipy.stats import rankdata
    import numpy as np
    rows = list(csv.DictReader(open(sys.argv[2]), delimiter="\t"))
    y = np.array([1 if r["id"].startswith("p") else 0 for r in rows]); s = np.array([float(r["ampir_prob_mature"]) for r in rows])
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    au = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    print(f"VALIDATE AUROC {au:.4f} on {n1} AMP vs {n0} decoy test sequences (sanity only)")
    sys.exit(0 if au >= 0.80 else 4)
