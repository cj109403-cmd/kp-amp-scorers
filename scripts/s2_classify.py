# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Stage 2. Per sequence: positive / tested-inactive / indeterminate at MIC thresholds 32 and 16 uM (rules in docs/PREREG_indepval_v2.md section 2).
# Inputs  : out/pos/records_merged.tsv.
# Outputs : out/pos/seq_status.tsv (+ console summary).
# Runs from this pack alone: yes
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 34112b963936c057
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""indep_val_v2 stage 2: per-sequence status at T=32 / T=16.  Same rules as indep_val_v1 s1 (pos: >=1 usable exact record <=T; inactive: no record <=T at all and >=1 clean
(MIC endpoint, not MIC/MBC-mixed, not multi-strain, not conflicting) record showing MIC > T; else indeterminate).  excluded records (audit error / doubtful / no value) are dropped first."""
import os, collections
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the pack folder
B = os.environ.get("IVV_BASE", ROOT); OUT = B + "/out/pos/"
D = pd.read_csv(OUT + "records_merged.tsv", sep="\t", dtype={"rec": str})
D = D[D.excluded == 0].copy()
assert D.seq.map(lambda s: 8 <= len(s) <= 25 and set(s) <= set("ACDEFGHIKLMNPQRSTVWY")).all()
def status(g, T):
    usable = g[(g.multi == 0) & (g.conflict == 0)]
    if ((usable.comp == "eq") & (usable.um <= T)).any(): return "pos"
    anyle = ((g.comp == "eq") & (g.um <= T)).any()
    clean = usable[(usable.mbc_mix == 0) & (usable.endpoint == "MIC")]
    if (not anyle) and ((((clean.comp == "eq") & (clean.um > T)) | ((clean.comp == "gt") & (clean.um >= T))).any()): return "inactive"
    return "indet"
rows = []
for s, g in D.groupby("seq"):
    pos_rec = g[(g.comp == "eq") & (g.um <= 32) & (g.multi == 0) & (g.conflict == 0)]
    paper = pos_rec.paper.min() if len(pos_rec) else g.paper.min()
    rows.append(dict(seq=s, length=len(s), batches="|".join(map(str, sorted(g.batch.unique()))), paper=paper, papers_all="|".join(sorted(g.paper.unique())), n_rec=len(g),
                     min_exact=(g[g.comp == "eq"].um.min() if (g.comp == "eq").any() else float("nan")), status32=status(g, 32), status16=status(g, 16),
                     any_unaudited_b2=int(((g.batch == 2) & (g.audit == "unaudited")).any()), all_b2_audited_ok=int(((g.batch == 2).all()) and (g.audit == "audit_OK").all()),
                     strong32=int(status(g, 32) == "inactive" and bool(((g.multi == 0) & (g.conflict == 0) & (g.mbc_mix == 0) & (g.endpoint == "MIC") & (((g.comp == "eq") & (g.um > 100)) | ((g.comp == "gt") & (g.um >= 100)))).any())),
                     resistant=int((g.resist != "NR").any() or (g.strain_class == "clinical_isolate").any()), has_cys=int("C" in s),
                     n_conflict=int(((g.comp == "eq") & (g.um <= 32)).any() and ((g.comp == "eq") & (g.um > 32)).any())))
S = pd.DataFrame(rows).sort_values("seq")
S.to_csv(OUT + "seq_status.tsv", sep="\t", index=False)
print("unique sequences:", len(S), "| in both batches:", int((S.batches == "1|2").sum()))
print(pd.crosstab(S.batches, S.status32)); print(pd.crosstab(S.batches, S.status16))
print("pos T=32 papers:", S[S.status32 == "pos"].paper.nunique(), "| top papers:", dict(S[S.status32 == "pos"].paper.value_counts().head(5)))
print("lengths pos32:", dict(S[S.status32=="pos"].length.value_counts().sort_index()))
print("lengths inact32:", dict(S[S.status32=="inactive"].length.value_counts().sort_index()))
print("conflicting seqs:", int(S.n_conflict.sum()), "| pos32 with unaudited b2 records only:", int(((S.status32=="pos")&(S.any_unaudited_b2==1)).sum()))
