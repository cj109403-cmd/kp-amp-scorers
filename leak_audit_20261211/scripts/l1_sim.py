#!/usr/bin/env python3
# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Leak audit step 1. Similarity of every evaluated sequence to a reference training set by two methods different from the frozen isolation: global alignment identity (BLOSUM62) over all length-compatible pairs, and 3-mer containment.
# Inputs  : usage l1_sim.py <e1|ampeppy|amplify|ampscanner|selftest> <lit|easy|chg> [budget_s]; out/eval_master.tsv, out/neg/hard_public_candidates.tsv, and the reference training sequences (external).
# Outputs : leak_audit_20261211/out/sim_<ref>_<qset>.tsv.
# Runs from this pack alone: no (needs the training sequences); 'selftest' runs alone
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = ee915a4a182e4be8
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""leak audit step 1: similarity of query peptides to a reference training set by two methods different from the frozen isolation
(which used banded edit distance):  (A) global (Needleman-Wunsch) alignment identity, BLOSUM62, linear gap -4,
identity = identical positions in the best-scoring alignment / max(len); computed EXHAUSTIVELY for all pairs whose length ratio >= 0.5
(pairs with ratio < 0.5 cannot reach identity 0.5);  (B) 3-mer containment = shared distinct 3-mers / distinct 3-mers of the shorter.
usage: l1_sim.py <ref e1|ampeppy|amplify|ampscanner> <qset lit|easy|chg> [budget_s]   (resumable; appends to leak_audit_20261211/out/sim_<ref>_<qset>.tsv)
numpy + pandas only; reads only; writes only under leak_audit_20261211/."""
import os, sys, time, glob, re, collections
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the pack folder
KP = os.environ.get("KP", os.path.join(ROOT, "external")); B = os.environ.get("IVV_BASE", ROOT); LA = B + "/leak_audit_20261211"; os.makedirs(LA + "/out", exist_ok=True)
t0 = time.time()
def say(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
AA = "ARNDCQEGHILKMFPSTWYV"; IDX = {a: i for i, a in enumerate(AA)}
_B = """4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0
-1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3
-2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3
-2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3
0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2
-1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2
0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3
-2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3
-1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1
-1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2
-1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1
-2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2
1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2
0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3
-2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1
0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4"""
B62 = np.array([[int(x) for x in l.split()] for l in _B.splitlines()], dtype=np.int16); assert B62.shape == (20, 20) and (B62 == B62.T).all()
TBL = np.zeros((21, 21), np.int16); TBL[:20, :20] = B62 * 64      # row=query code, col=ref code; code 20 = padding
GAP = -4
def enc(s): return np.array([IDX[c] for c in s], np.int8)

def nw_group(Q, RC, RL):
    """Q (nq,Lq) int8 query codes (same length); RC (nr,W) int8 padded ref codes (pad=20); RL (nr,) ref lengths.
    returns identity matrix (nq,nr) float32 = identical positions / max(Lq,RL) in the best-scoring global alignment (ties -> more identities)."""
    nq, Lq = Q.shape; nr, W = RC.shape; G = np.int16(GAP * 64)
    prev = [np.full((nq, nr), j * GAP * 64, np.int16) for j in range(W + 1)]
    for i in range(1, Lq + 1):
        qi = Q[:, i - 1]; S = TBL[qi]
        cur = [np.full((nq, nr), i * GAP * 64, np.int16)]
        for j in range(1, W + 1):
            rc = RC[:, j - 1]
            d = prev[j - 1] + S[:, rc] + (qi[:, None] == rc[None, :]).astype(np.int16)
            cur.append(np.maximum(np.maximum(d, prev[j] + G), cur[j - 1] + G))
        prev = cur
    arr = np.stack(prev)
    key = arr[RL[None, :], np.arange(nq)[:, None], np.arange(nr)[None, :]].astype(np.int32)
    matches = key & 63
    return (matches / np.maximum(Lq, RL)[None, :]).astype(np.float32)

def nw_py(a, b):                       # reference implementation for the self-test
    n, m = len(a), len(b); H = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): H[i][0] = (i * GAP, 0)
    for j in range(m + 1): H[0][j] = (j * GAP, 0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = B62[IDX[a[i - 1]], IDX[b[j - 1]]]; e = int(a[i - 1] == b[j - 1])
            c = [(H[i - 1][j - 1][0] + s, H[i - 1][j - 1][1] + e), (H[i - 1][j][0] + GAP, H[i - 1][j][1]), (H[i][j - 1][0] + GAP, H[i][j - 1][1])]
            H[i][j] = max(c)
    return H[n][m][1] / max(n, m)

# ------------------------------------------------------------------ queries and references
def queries(qset):
    M = pd.read_csv(B + "/out/eval_master.tsv", sep="\t", dtype=str, keep_default_na=False)
    out = []
    def add(df, name): out.append(pd.DataFrame(dict(qid=df.id.values, qset=name, seq=df.seq.str.upper().values)))
    if qset == "lit":
        add(M[(M.set == "lit_pos32") & (M.E1_fail == "0")], "POS"); add(M[(M.set == "lit_pos32") & (M.E1_fail == "1")], "POS_X")
        add(M[(M.set == "lit_inactive32") & (M.E1_fail == "0")], "H1"); add(M[(M.set == "lit_inactive32") & (M.E1_fail == "1")], "H1_X")
        add(M[M.set == "pub_hard_H2"], "H2")
        C = pd.read_csv(B + "/out/neg/hard_public_candidates.tsv", sep="\t", dtype=str, keep_default_na=False)
        X = C[C.E1_fail == "1"].sample(n=150, random_state=1).reset_index(drop=True); X["id"] = ["HX%04d" % i for i in range(len(X))]
        add(X, "H2_X")
    elif qset == "easy": add(M[M.set == "eval_easy"], "EASY")
    elif qset == "chg": add(M[M.set == "eval_hard"], "CHG")
    Q = pd.concat(out, ignore_index=True); assert Q.seq.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{8,25}").all(); return Q
STDRE = re.compile(r"(?<![A-Za-z])[ACDEFGHIKLMNPQRSTVWY]{6,60}(?![A-Za-z])")
def harvest(paths):
    toks = set()
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.startswith(">"): toks.update(STDRE.findall(line))
    return toks
def refs(name):
    RAW = KP + "/data_raw/"
    if name == "e1":
        d = pd.read_csv(KP + "/e1_pack/data/dev_table.tsv", sep="\t", dtype=str)
        assert len(d) == 7508; return [s.strip().upper() for s in d.sequence], [int(x) for x in d.label]
    P = {"ampeppy": sorted(glob.glob(RAW + "ampeppy/20261201/repo/training_data/*.fasta")),
         "amplify": [RAW + "amplify/20261201/repo/data/" + f for f in ("AMPlify_AMP_train_common.fa", "AMPlify_AMP_test_common.fa", "AMPlify_non_AMP_train_balanced.fa", "AMPlify_non_AMP_test_balanced.fa")],
         "ampscanner": sorted(glob.glob(RAW + "ampscanner2/20261201/repo/original-dataset/*.fa"))}[name]
    P = [p for p in P if os.path.isfile(p)]; t = sorted(harvest(P)); say(f"ref {name}: {len(P)} files, {len(t)} sequences"); return t, [-1] * len(t)

def main():
    ref, qset = sys.argv[1], sys.argv[2]; budget = float(sys.argv[3]) if len(sys.argv) > 3 else 140
    RS, RLAB = refs(ref); RLAB = np.array(RLAB); RLEN = np.array([len(s) for s in RS])
    outp = f"{LA}/out/sim_{ref}_{qset}.tsv"; Q = queries(qset)
    done = set(pd.read_csv(outp, sep="\t", dtype=str).qid) if os.path.exists(outp) else set()
    Q = Q[~Q.qid.isin(done)]; say(f"queries to do: {len(Q)} (already {len(done)})")
    if not len(Q): return
    # 3-mer inverted index
    def k3(s): return {s[i:i + 3] for i in range(len(s) - 2)}
    RK = [k3(s) for s in RS]; RKN = np.array([len(k) for k in RK]); inv = collections.defaultdict(list)
    for i, ks in enumerate(RK):
        for k in ks: inv[k].append(i)
    # reference codes
    Wmax = int(RLEN.max()); RCfull = np.full((len(RS), Wmax), 20, np.int8)
    for i, s in enumerate(RS): RCfull[i, :len(s)] = enc(s)
    Q["L"] = Q.seq.str.len(); rows = []
    hdr = not os.path.exists(outp)
    for L, g in Q.groupby("L"):
        sel = np.flatnonzero((RLEN >= np.ceil(0.5 * L)) & (RLEN <= 2 * L)); nr = len(sel)
        if nr == 0: continue
        RC = RCfull[sel][:, :int(RLEN[sel].max())]; RL = RLEN[sel]; lab = RLAB[sel]
        step = max(1, 100000 // nr)
        for a in range(0, len(g), step):
            if time.time() - t0 > budget: break
            gg = g.iloc[a:a + step]; Qc = np.stack([enc(s) for s in gg.seq]); ID = nw_group(Qc, RC, RL)
            for q, (qid, qs, qset_) in enumerate(zip(gg.qid, gg.seq, gg.qset)):
                v = ID[q]; bi = int(v.argmax()); bp = v[lab == 1].max() if (lab == 1).any() else np.nan; bn = v[lab == 0].max() if (lab == 0).any() else np.nan
                kq = k3(qs); cnt = collections.Counter()
                for k in kq:
                    for r in inv.get(k, ()): cnt[r] += 1
                best_k, best_r = 0.0, -1; nk6 = nk8 = 0
                for r, c in cnt.items():
                    cont = c / min(len(kq), RKN[r])
                    if cont > best_k: best_k, best_r = cont, r
                    nk6 += cont >= 0.6 - 1e-9; nk8 += cont >= 0.8 - 1e-9
                rows.append(dict(qid=qid, qset=qset_, seq=qs, L=L, best_id=round(float(v[bi]), 4), best_ref=RS[sel[bi]], best_ref_label=int(lab[bi]),
                                 best_id_pos=round(float(bp), 4) if bp == bp else "", best_id_neg=round(float(bn), 4) if bn == bn else "",
                                 n_ge06=int((v >= 0.6 - 1e-9).sum()), n_ge08=int((v >= 0.8 - 1e-9).sum()),
                                 k_best=round(best_k, 4), k_ref=(RS[best_r] if best_r >= 0 else ""), n_k_ge06=nk6, n_k_ge08=nk8))
        if time.time() - t0 > budget: break
    if rows:
        pd.DataFrame(rows).to_csv(outp, sep="\t", index=False, mode="a", header=hdr)
    say(f"wrote {len(rows)} rows; remaining {len(Q) - len(rows)}")

def selftest():
    rng = np.random.default_rng(0); seqs = ["".join(rng.choice(list(AA), rng.integers(8, 26))) for _ in range(60)]
    seqs += [s[:-2] + "AA" for s in seqs[:10]] + [s[1:] + "K" for s in seqs[10:20]]; bad = 0; n = 0
    for L in sorted({len(s) for s in seqs}):
        qs = [s for s in seqs if len(s) == L]
        rs = [s for s in seqs if 0.5 * L <= len(s) <= 2 * L]; RC = np.full((len(rs), max(len(s) for s in rs)), 20, np.int8)
        for i, s in enumerate(rs): RC[i, :len(s)] = enc(s)
        ID = nw_group(np.stack([enc(s) for s in qs]), RC, np.array([len(s) for s in rs]))
        for a, q in enumerate(qs):
            for b, r in enumerate(rs):
                n += 1; bad += abs(float(ID[a, b]) - nw_py(q, r)) > 1e-6
    print("selftest pairs", n, "mismatches", bad); assert bad == 0

if __name__ == "__main__":
    if sys.argv[1] == "selftest": selftest()
    else: main()
