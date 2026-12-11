# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Leak audit step 3 (paper level). Do the papers behind the positives and the literature negatives also appear in DBAASP as sources of peptides that are in the E1 training table?
# Inputs  : the DBAASP snapshot jsonl files and the E1 training table (external); out/eval_master.tsv, out/pos/pos_table.tsv.
# Outputs : leak_audit_20261211/out/paper_overlap.tsv.
# Runs from this pack alone: no (needs the DBAASP snapshot); its output paper_overlap.tsv is shipped
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = cc7e937295af01c4
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""leak audit step 3 (paper level): do the papers behind the positives / literature hard negatives also appear in DBAASP (2026-12-01 snapshot)
as sources of peptides that are in the E1 training table?  Reads only; writes leak_audit_20261211/out/paper_overlap*.tsv"""
import os, json, glob, collections
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the pack folder
KP = os.environ.get("KP", os.path.join(ROOT, "external")); B = os.environ.get("IVV_BASE", ROOT); LA = B + "/leak_audit_20261211"
E1 = pd.read_csv(KP + "/e1_pack/data/dev_table.tsv", sep="\t", dtype=str)
e1lab = dict(zip(E1.sequence.str.strip().str.upper(), E1.label))
D = KP + "/data_raw/dbaasp_full/20261201/"
pep = {}                      # dbaasp id -> (seq, set of pmids)
for fn in ["dbaasp_all_details.jsonl", "dbaasp_details_resume_20261201T114222Z.jsonl", "dbaasp_details_resume_20261201T125840Z_historical.jsonl"]:
    with open(D + fn) as f:
        for line in f:
            try: r = json.loads(line)
            except Exception: continue
            rec = r.get("record") or {}
            if not rec.get("sequence"): continue
            pm = {str(a["pubmed"]["pubmedId"]) for a in rec.get("articles", []) if a.get("pubmed") and a["pubmed"].get("pubmedId")}
            pep[rec["id"]] = (rec["sequence"].upper(), pm)
print("DBAASP peptides read:", len(pep), "| with >=1 pubmed:", sum(1 for s, p in pep.values() if p))
by_pmid = collections.defaultdict(set)
for pid, (s, pm) in pep.items():
    for p in pm: by_pmid[p].add(s)
M = pd.read_csv(B + "/out/eval_master.tsv", sep="\t", dtype=str, keep_default_na=False)
M = M.merge(pd.read_csv(B + "/out/pos/pos_table.tsv", sep="\t", dtype=str, keep_default_na=False)[["seq", "papers_all"]].drop_duplicates("seq"), on="seq", how="left").fillna("")
rows = []
for name, sel in (("POS", (M.set == "lit_pos32") & (M.E1_fail == "0")), ("H1", (M.set == "lit_inactive32") & (M.E1_fail == "0"))):
    d = M[sel]; papers = collections.defaultdict(set)
    for s, pa in zip(d.seq, d.papers_all):
        for p in str(pa).split("|"):
            if p: papers[p].add(s)
    for p, seqs in papers.items():
        pm = p.replace("PMID:", "") if p.startswith("PMID:") else None
        dseqs = by_pmid.get(pm, set()) if pm else set()
        inE1 = {s for s in dseqs if s in e1lab}
        rows.append(dict(group=name, paper=p, n_our_seq=len(seqs), id_type="PMID" if pm else p.split(":")[0], n_dbaasp_seq_citing=len(dseqs), n_of_those_in_E1_train=len(inE1),
                         E1_pos=sum(e1lab[s] == "1" for s in inE1), E1_neg=sum(e1lab[s] == "0" for s in inE1), our_seq_in_dbaasp=len(seqs & dseqs)))
R = pd.DataFrame(rows).sort_values(["group", "n_our_seq"], ascending=[True, False]); R.to_csv(LA + "/out/paper_overlap.tsv", sep="\t", index=False)
for g, x in R.groupby("group"):
    print(g, "papers:", len(x), "| id types:", x.id_type.value_counts().to_dict(), "| papers present in DBAASP snapshot:", int((x.n_dbaasp_seq_citing > 0).sum()),
          "| papers whose DBAASP peptides include >=1 E1 training seq:", int((x.n_of_those_in_E1_train > 0).sum()),
          "| our seqs on such papers:", int(x[x.n_of_those_in_E1_train > 0].n_our_seq.sum()), "of", int(x.n_our_seq.sum()))
print(R[(R.n_dbaasp_seq_citing > 0)].to_string(index=False))
