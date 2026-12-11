# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Stage 3. Homology isolation of the 340 literature sequences against the E1 training table, TD_ref, the public libraries and three peers' own training files; cross-checks the pure-python edit distance against an earlier edlib run.
# Inputs  : out/pos/seq_status.tsv; external: E1 training table (e1_pack/data/dev_table.tsv), ref_sequences.txt, data_raw/*, an earlier isolation table for the cross-check.
# Outputs : out/iso/isolation_v2.tsv, out/iso/isolation_crosscheck.txt.
# Runs from this pack alone: no (needs the E1 training table and the raw libraries)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 447f8ece60966122
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""indep_val_v2 stage 3: homology isolation of the 340 literature sequences (positives, tested-inactive, indeterminate) against
 (1) E1 development table = E1's training sequences (7,508): FAIL if exact / <=3 edits / identity>=0.8 ; NEAR if 0.7<=identity<0.8 (flag only)
 (2) TD_ref (7,784), (3) the curated public libraries PUB (80,312), (4) each public peer's own training files where they are on this machine.
identity = 1 - edit_distance / max(len).  Pure-python edit distance (no edlib on the machine that runs this); cross-check against the earlier
evaluation's edlib results for the 175 batch-1 sequences (must agree exactly on the fail flags) is part of the script (stop if not)."""
import os, sys, re, glob, time, collections
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libload
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the pack folder
KP = os.environ.get("KP", os.path.join(ROOT, "external")); B = os.environ.get("IVV_BASE", ROOT); RAW = KP + "/data_raw/"
OUT = B + "/out/iso/"; os.makedirs(OUT, exist_ok=True)
t0 = time.time()
def say(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
S = pd.read_csv(B + "/out/pos/seq_status.tsv", sep="\t", dtype=str)
Q = sorted(S.seq)
say("queries", len(Q))

def ed_le(a, b, k):
    la, lb = len(a), len(b)
    if abs(la - lb) > k: return -1
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        ca = a[i - 1]; cur = [i] + [0] * lb; mn = i
        for j in range(1, lb + 1):
            v = prev[j - 1] + (ca != b[j - 1]); w = prev[j] + 1
            if w < v: v = w
            w = cur[j - 1] + 1
            if w < v: v = w
            cur[j] = v
            if v < mn: mn = v
        if mn > k: return -1
        prev = cur
    return prev[lb] if prev[lb] <= k else -1

def by_len(seqs):
    d = collections.defaultdict(list)
    for s in seqs:
        if s.isalpha(): d[len(s)].append(s)
    return d
def kfrac(m, frac): return max(3, int(frac * m + 1e-9))
def scan(q, byl, frac):
    """best (min edit distance, best identity, nearest) among library sequences within kfrac(max len, frac) edits."""
    L = len(q); best_d = None; best_id = 0.0; ref = None
    for n in range(max(1, L - 12), L + 13):
        m = max(L, n); k = kfrac(m, frac)
        if abs(n - L) > k: continue
        for r in byl.get(n, ()):
            d = ed_le(q, r, k)
            if d != -1:
                if best_d is None or d < best_d: best_d, ref = d, r
                idv = 1 - d / m
                if idv > best_id: best_id = idv
    return best_d, best_id, ref
def kmers(s): return {s[i:i + 3] for i in range(len(s) - 2)}
class Index:
    def __init__(self, seqs, maxlen=60):
        self.seqs = [s for s in seqs if s.isalpha() and len(s) <= maxlen]; self.inv = collections.defaultdict(list)
        for i, s in enumerate(self.seqs):
            for km in kmers(s): self.inv[km].append(i)
        self.byl = by_len(self.seqs)
    def scan(self, q, frac=0.2):
        L = len(q); qk = kmers(q); kq = kfrac(L + 4, frac); need = len(qk) - 3 * kq
        if need <= 0: return scan(q, self.byl, frac)
        cnt = collections.Counter()
        for km in qk:
            for i in self.inv.get(km, ()): cnt[i] += 1
        best_d = None; best_id = 0.0; ref = None
        for i, c in cnt.items():
            if c < need: continue
            r = self.seqs[i]; m = max(L, len(r)); k = kfrac(m, frac)
            d = ed_le(q, r, k)
            if d != -1:
                if best_d is None or d < best_d: best_d, ref = d, r
                if 1 - d / m > best_id: best_id = 1 - d / m
        return best_d, best_id, ref
def fail(seq, exact, d, idv): return int(exact or (d is not None and d <= 3) or idv >= 0.8 - 1e-9)

# ---- references
e1dev = set(pd.read_csv(KP + "/e1_pack/data/dev_table.tsv", sep="\t", dtype=str)["sequence"].str.strip().str.upper())
Lb = libload.load(RAW, KP + "/ref_sequences.txt", say=say, include_peptipedia=False)
TD, PUB = Lb["td"], Lb["PUB"]
say(f"E1 dev {len(e1dev)} | TD_ref {len(TD)} | PUB {len(PUB)} | E1dev subset of TD_ref: {len(e1dev & TD)} of {len(e1dev)}")
assert len(e1dev) == 7508 and len(TD) == 7784
del Lb["amps"]
E1B, TDB = by_len(e1dev), by_len(TD)
PUBI = Index(PUB); say("PUB index built:", len(PUBI.seqs))

# ---- peers' training files (as in the earlier evaluation)
STDRE = re.compile(r"(?<![A-Za-z])[ACDEFGHIKLMNPQRSTVWY]{6,60}(?![A-Za-z])")
def harvest(paths):
    toks = set()
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.startswith(">"): toks.update(STDRE.findall(line))
    return toks
PEERS = collections.OrderedDict([
    ("amPEPpy", sorted(glob.glob(RAW + "ampeppy/20261201/repo/training_data/*.fasta"))),
    ("AMPlify", [RAW + "amplify/20261201/repo/data/" + f for f in ("AMPlify_AMP_train_common.fa", "AMPlify_AMP_test_common.fa", "AMPlify_non_AMP_train_balanced.fa", "AMPlify_non_AMP_test_balanced.fa")]),
    ("AMPScannerV2", sorted(glob.glob(RAW + "ampscanner2/20261201/repo/original-dataset/*.fa"))),
])
PEERI = {}
for n, ps in PEERS.items():
    ps = [p for p in ps if os.path.isfile(p)]
    toks = harvest(ps); PEERI[n] = (by_len(toks), toks, len(ps)); say(f"peer {n}: {len(ps)} files, {len(toks)} sequences")

rows = []
for q in Q:
    d1, i1, r1 = scan(q, E1B, 0.3)
    dT, iT, rT = scan(q, TDB, 0.3)
    dP, iP, rP = PUBI.scan(q, 0.2)
    row = dict(seq=q, E1_exact=int(q in e1dev), E1_min_edit=("" if d1 is None else d1), E1_best_id=round(i1, 4),
               TD_exact=int(q in TD), TD_min_edit=("" if dT is None else dT), TD_best_id=round(iT, 4),
               PUB_exact=int(q in PUB), PUB_min_edit=("" if dP is None else dP), PUB_best_id=round(iP, 4))
    row["E1_fail"] = fail(q, row["E1_exact"], d1, i1); row["E1_near"] = int(not row["E1_fail"] and i1 >= 0.7 - 1e-9)
    row["TD_fail"] = fail(q, row["TD_exact"], dT, iT); row["PUB_fail"] = fail(q, row["PUB_exact"], dP, iP)
    row["tierB_fail"] = int(row["TD_fail"] or row["PUB_fail"])
    for n, (byl, toks, nf) in PEERI.items():
        dd, ii, _ = scan(q, byl, 0.2)
        row["peer_" + n] = fail(q, q in toks, dd, ii)
    rows.append(row)
    if len(rows) % 40 == 0: say("done", len(rows))
I = pd.DataFrame(rows)
I.to_csv(OUT + "isolation_v2.tsv", sep="\t", index=False)
# ---- cross-check against the earlier evaluation's edlib run (batch-1 sequences)
old = pd.read_csv(KP + "/newdata_eval_v1/out/isolation/isolation_per_sequence.tsv", sep="\t", dtype=str)
m = I.merge(old[["sequence", "fail_A", "fail_B", "peer_overlap_amPEPpy", "peer_overlap_AMPlify", "peer_overlap_AMPScannerV2"]], left_on="seq", right_on="sequence")
say("cross-check on", len(m), "batch-1 sequences present in the earlier table")
bad = {"TD": int((m.TD_fail.astype(int) != m.fail_A.astype(int)).sum()), "tierB": int((m.tierB_fail.astype(int) != m.fail_B.astype(int)).sum())}
for n, c in (("amPEPpy", "peer_overlap_amPEPpy"), ("AMPlify", "peer_overlap_AMPlify"), ("AMPScannerV2", "peer_overlap_AMPScannerV2")):
    bad["peer_" + n] = int((m["peer_" + n].astype(int) != m[c].astype(int)).sum())
say("mismatches vs earlier edlib results:", bad)
open(OUT + "isolation_crosscheck.txt", "w").write(f"matched {len(m)}\nmismatches {bad}\nE1dev subset of TD_ref: {len(e1dev & TD)} of {len(e1dev)}\n")
if any(bad.values()): say("STOP: my edit-distance implementation disagrees with the earlier edlib run"); sys.exit(2)
say("isolation done")
