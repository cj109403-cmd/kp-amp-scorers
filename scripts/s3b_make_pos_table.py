# ======================== PACK HEADER (new file, written when the pack was prepared) ========================
# Purpose : Builds out/pos/pos_table.tsv = per-sequence status (s2_classify.py) joined with the isolation flags (s3_isolation_v2.py), on the column "seq".
#           The original evaluation made this table with a one-off command that was not saved as a script; this file reproduces it.
#           Check done when the pack was prepared: its output is byte-identical to the pos_table.tsv that was used in the exam.
# Inputs  : out/pos/seq_status.tsv, out/iso/isolation_v2.tsv (both shipped).
# Outputs : out/pos/pos_table.tsv (path can be changed with --out).
# Runs from this pack alone: yes (pandas only).
# =====================================================================================================================
import os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.environ.get("IVV_BASE", ROOT)
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else B + "/out/pos/pos_table.tsv"
a = pd.read_csv(B + "/out/pos/seq_status.tsv", sep="\t", dtype=str, keep_default_na=False)
b = pd.read_csv(B + "/out/iso/isolation_v2.tsv", sep="\t", dtype=str, keep_default_na=False)
m = a.merge(b, on="seq", how="left")
assert len(m) == len(a) and m.seq.is_unique
m.to_csv(out, sep="\t", index=False, lineterminator="\n")
print("wrote", out, m.shape)
