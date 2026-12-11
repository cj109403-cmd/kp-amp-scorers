# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Stage 4. 'Tested inactive' peptides from the public MIC compilation GRAMPA (hard negatives H2): 8-25 aa, >=2 records, every record > 32 uM; then isolated against the E1 training table and the literature sequences.
# Inputs  : data_raw/grampa/.../data_grampa.csv, out/pos/seq_status.tsv, E1 training table, peers' training files (external).
# Outputs : out/neg/hard_public_candidates.tsv, out/neg/hard_public_H2.tsv.
# Runs from this pack alone: no (needs GRAMPA, the E1 training table and the peers' repositories)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 38fd72eaf7e233e8
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""indep_val_v2 stage 4: public-database 'tested inactive' peptides (hard-negative extension H2).  Source: GRAMPA (DBAASP / DRAMP / YADAMP / APD / DADP MIC records, log10 uM).
Rule: 8-25 aa, 20 standard letters, no unusual modification, >=2 MIC records, EVERY record > 32 uM (no species shows activity); then E1-isolated (exact / <=3 edits / identity>=0.8
against E1's training table removed; 0.7-0.8 flagged); not within <=3 edits of any merged literature sequence.  Pure python, no scorer."""
import os, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edtools as T
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the pack folder
KP = os.environ.get("KP", os.path.join(ROOT, "external")); B = os.environ.get("IVV_BASE", ROOT); RAW = KP + "/data_raw/"
t0 = time.time()
def say(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
d = pd.read_csv(RAW + "grampa/20261201/data_grampa.csv", dtype=str, keep_default_na=False)
d["uM"] = 10 ** d.value.astype(float)
d = d[(d.has_unusual_modification == "False") & d.sequence.str.len().between(8, 25) & d.sequence.map(lambda s: set(s) <= set("ACDEFGHIKLMNPQRSTVWY"))]
g = d.groupby("sequence").agg(n_rec=("uM", "size"), min_uM=("uM", "min"), max_uM=("uM", "max"), n_species=("bacterium", "nunique"), dbs=("database", lambda x: "|".join(sorted(set(x)))), src=("url_source", "first"))
g = g[(g.n_rec >= 2) & (g.min_uM > 32)].reset_index()
say("GRAMPA sequences with >=2 records, all > 32 uM:", len(g))
S = pd.read_csv(B + "/out/pos/seq_status.tsv", sep="\t", dtype=str); lit = set(S.seq)
e1dev = set(pd.read_csv(KP + "/e1_pack/data/dev_table.tsv", sep="\t", dtype=str)["sequence"].str.strip().str.upper())
E1B = T.by_len(e1dev); LITB = T.by_len(lit)
import glob, re
STDRE = re.compile(r"(?<![A-Za-z])[ACDEFGHIKLMNPQRSTVWY]{6,60}(?![A-Za-z])")
def harvest(paths):
    toks = set()
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.startswith(">"): toks.update(STDRE.findall(line))
    return toks
PEERS = {"amPEPpy": sorted(glob.glob(RAW + "ampeppy/20261201/repo/training_data/*.fasta")),
         "AMPlify": [RAW + "amplify/20261201/repo/data/" + f for f in ("AMPlify_AMP_train_common.fa", "AMPlify_AMP_test_common.fa", "AMPlify_non_AMP_train_balanced.fa", "AMPlify_non_AMP_test_balanced.fa")],
         "AMPScannerV2": sorted(glob.glob(RAW + "ampscanner2/20261201/repo/original-dataset/*.fa"))}
PEERI = {n: (lambda tk: (T.by_len(tk), tk))(harvest([p for p in ps if os.path.isfile(p)])) for n, ps in PEERS.items()}
rows = []
for r in g.itertuples(index=False):
    q = r.sequence
    d1, i1, _ = T.scan(q, E1B, 0.3); dl, il, _ = T.scan(q, LITB, 0.2)
    f1 = T.fail(q, q in e1dev, d1, i1)
    pf = {}
    for n, (byl, tk) in PEERI.items():
        dd, ii, _ = T.scan(q, byl, 0.2); pf["peer_" + n] = T.fail(q, q in tk, dd, ii)
    rows.append(dict(seq=q, length=len(q), n_rec=r.n_rec, n_species=r.n_species, min_uM=round(r.min_uM, 3), max_uM=round(r.max_uM, 3), dbs=r.dbs, src=r.src,
                     E1_exact=int(q in e1dev), E1_best_id=round(i1, 4), E1_fail=f1, E1_near=int(not f1 and i1 >= 0.7 - 1e-9),
                     lit_close=int(q in lit or (dl is not None and dl <= 3)), strong_gt100=int(r.max_uM > 100), **pf))
H = pd.DataFrame(rows)
H.to_csv(B + "/out/neg/hard_public_candidates.tsv", sep="\t", index=False)
say("candidates", len(H), "| E1 fail (removed)", int(H.E1_fail.sum()), "| lit_close (removed)", int(H.lit_close.sum()))
K = H[(H.E1_fail == 0) & (H.lit_close == 0)]
say("kept H2:", len(K), "| E1-near flagged", int(K.E1_near.sum()), "| max>100 (strong)", int(K.strong_gt100.sum()), "| n_species>=2", int((K.n_species >= 2).sum()))
say("by database:", dict(K.dbs.value_counts().head(8)))
say("by length:", dict(K.length.value_counts().sort_index()))
K.to_csv(B + "/out/neg/hard_public_H2.tsv", sep="\t", index=False)
