# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Stage 3. Assembles the master table (every scored sequence with its set, paper and isolation flags) and the FASTA inputs for the scorers; runs the count checks (181 / 131 / 28 / 217 / 1260 / 1260 / 1890).
# Inputs  : out/pos/pos_table.tsv, out/neg/hard_public_H2.tsv, out/neg/neg_{eval_easy,eval_hard,cal_easy}.tsv.
# Outputs : out/eval_master.tsv, out/scores/inputs/all.fasta, out/scores/inputs/e1_input.fasta, out/scores/inputs_counts.txt.
# Runs from this pack alone: yes (selfcheck/selfcheck.sh rebuilds out/eval_master.tsv and compares it with the shipped one)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 6290078ee291165e
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""indep_val_v2 stage 3: assemble the master table and the scoring input files.  NO scorer is run here.
Scored sequences = all 340 literature sequences (positives, tested-inactive, indeterminate) + the 217 public hard negatives (H2) + the negative windows from stage 2
(eval_easy, eval_hard = charge-matched diagnostic, cal_easy = calibration only).   Exit 2 on any failed check (T3)."""
import os, sys
os.environ["IVV_STAGE"] = "s3"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import config as C
P = pd.read_csv(C.BASE + "/out/pos/pos_table.tsv", sep="\t", dtype=str)
H = pd.read_csv(C.BASE + "/out/neg/hard_public_H2.tsv", sep="\t", dtype=str)
N = pd.concat([pd.read_csv(C.BASE + f"/out/neg/neg_{s}.tsv", sep="\t", dtype=str) for s in ("eval_easy", "eval_hard", "cal_easy")], ignore_index=True)
PEER = ["amPEPpy", "AMPlify", "AMPScannerV2"]
paper_of = dict(zip(P.seq, P.paper))
rows = []
for i, r in enumerate(P.sort_values("seq").itertuples(index=False)):
    d = r._asdict()
    rows.append(dict(id=f"L{i+1:04d}", seq=r.seq, length=int(r.length), role="lit", set={"pos": "lit_pos32", "inactive": "lit_inactive32", "indet": "lit_indet32"}[r.status32],
                     matched_pos="", paper=r.paper, status32=r.status32, status16=r.status16, strong32=r.strong32, batches=r.batches, any_unaudited_b2=r.any_unaudited_b2,
                     all_b2_audited_ok=r.all_b2_audited_ok, n_conflict=r.n_conflict, E1_fail=r.E1_fail, E1_near=r.E1_near, TD_fail=r.TD_fail, PUB_fail=r.PUB_fail, tierB_fail=r.tierB_fail,
                     **{"peer_" + n: d["peer_" + n] for n in PEER}))
for i, r in enumerate(H.sort_values("seq").itertuples(index=False)):
    d = r._asdict()
    rows.append(dict(id=f"G{i+1:04d}", seq=r.seq, length=int(r.length), role="pub_hard", set="pub_hard_H2", matched_pos="", paper="GRAMPA:" + r.seq, status32="inactive", status16="inactive",
                     strong32=r.strong_gt100, batches="", any_unaudited_b2="", all_b2_audited_ok="", n_conflict="0", E1_fail=r.E1_fail, E1_near=r.E1_near, TD_fail="", PUB_fail="1", tierB_fail="1",
                     **{"peer_" + n: d["peer_" + n] for n in PEER}))
for r in N.itertuples(index=False):
    d = r._asdict()
    rows.append(dict(id=r.nid, seq=r.seq, length=int(r.length), role="window", set=r.set, matched_pos=r.matched_pos, paper=paper_of[r.matched_pos], status32="", status16="", strong32="",
                     batches="", any_unaudited_b2="", all_b2_audited_ok="", n_conflict="", E1_fail="0", E1_near="0", TD_fail="0", PUB_fail="0", tierB_fail="0",
                     **{"peer_" + n: d["peer_overlap_" + n] for n in PEER}))
M = pd.DataFrame(rows)
bad = []
if M.seq.duplicated().any(): bad.append(f"duplicate sequences in the scoring set: {int(M.seq.duplicated().sum())}")
if M.id.duplicated().any(): bad.append("duplicate ids")
if not M.seq.map(lambda s: set(s) <= C.STD and 8 <= len(s) <= 25).all(): bad.append("non-standard residue or length outside 8-25")
exp = {"lit_pos32": 181, "lit_inactive32": 131, "lit_indet32": 28, "pub_hard_H2": 217}
cnt = M.groupby("set").size().to_dict()
for k, v in exp.items():
    if cnt.get(k) != v: bad.append(f"{k}: {cnt.get(k)} rows, expected {v}")
nmatch = int(((M.set == "lit_pos32") & (M.E1_fail == "0")).sum())
if not os.environ.get("IVV_TEST_LIBS"):
    for k, f in (("eval_easy", 10), ("eval_hard", 10), ("cal_easy", 15)):
        if cnt.get(k) != f * nmatch: bad.append(f"{k}: {cnt.get(k)} rows, expected {f * nmatch}")
if bad: C.stop(2, "; ".join(bad))
IN = C.BASE + "/out/scores/inputs/"; os.makedirs(IN, exist_ok=True)
M.to_csv(C.BASE + "/out/eval_master.tsv", sep="\t", index=False, lineterminator="\n")
for f in ("all.fasta", "e1_input.fasta"):
    with open(IN + f, "w", newline="\n") as fh:
        for r in M.itertuples(index=False): fh.write(f">{r.id}\n{r.seq}\n")
for f in os.listdir(IN):
    if b"\r" in open(IN + f, "rb").read(): C.stop(2, f"CR character in {f}")
print(M.groupby(["role", "set"]).size().to_string()); print("sequences to score:", len(M))
open(C.BASE + "/out/scores/inputs_counts.txt", "w").write(M.groupby(["role", "set"]).size().to_string() + f"\nn_all {len(M)}\n")
