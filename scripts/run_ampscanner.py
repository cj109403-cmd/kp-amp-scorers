# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Wrapper that scores sequences with the authors' own AMP Scanner v2 code and its 2020 server model; sequences shorter than 10 aa are refused (written as not scored).
# Inputs  : --input FASTA --out TSV, or --validate; the AMP Scanner v2 repository (env AMPSCANNER_REPO or <KP>/data_raw/ampscanner2/20261201/repo).
# Outputs : TSV with id, sequence, length, ampscanner_prob, note.
# Runs from this pack alone: no (needs the repository + the old TF environment)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 86c1f4b11df75b6f
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""AMP Scanner v2 (dan-veltri/amp-scanner-v2, GPLv3; commit 16d48ef78d150853bd4bd8a3b18b50b03a357a85) scorer wrapper.  Runs in the isolated env  tf1_amp.
Uses the authors' own functions (amp_scanner_v2_predict_tf1.py: check_and_encode_format, predict_amps) and the 2020 server model 021820_FULL_MODEL.h5.
The authors' encoder REFUSES sequences shorter than 10 aa; those are written as 'refused' (not scored).  Sequences >200 aa are not in our data.
Modes:  --validate : AUROC on 300 AMP.te.fa vs 300 DECOY.te.fa sequences >= 0.90 (SANITY ONLY: the FULL models were trained on all of train/eval/test, so this number is inflated);
                     exit 4 on failure (T6).
        --input F.fasta --out O.tsv : columns id, sequence, length, ampscanner_prob, note
"""
import sys, os, argparse, random, tempfile
REPO = os.environ.get("AMPSCANNER_REPO", os.path.join(os.environ.get("KP", "external"), "data_raw/ampscanner2/20261201/repo")).rstrip("/") + "/"
sys.path.insert(0, REPO)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import amp_scanner_v2_predict_tf1 as S         # the authors' module (the script's main() is guarded by __main__)
MODEL = REPO + "trained-models/021820_FULL_MODEL.h5"

def read_fa(p):
    ids, seqs = [], []
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            ids.append(line[1:].split()[0]); seqs.append("")
        else:
            seqs[-1] += line
    return ids, seqs

def score_list(ids, seqs):
    """returns list of float/None; only sequences with >=10 aa and standard residues go to the authors' encoder"""
    keep = [i for i, s in enumerate(seqs) if len(s) >= 10 and len(s) <= 200 and set(s) <= set("ACDEFGHIKLMNPQRSTVWY")]
    out = [None] * len(seqs)
    if not keep:
        return out
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "q.fa")
        open(fa, "w", newline="\n").write("".join(f">{ids[i]}\n{seqs[i]}\n" for i in keep))
        kids, kseqs, x, _ = S.check_and_encode_format(fa, S.amino_acids, 200)
        preds = S.predict_amps(x, MODEL)
    for j, i in enumerate(keep):
        out[i] = float(preds[j][0])
    return out

def auc(pos, neg):
    from scipy.stats import rankdata
    r = rankdata(np.array(list(pos) + list(neg))); n1, n0 = len(pos), len(neg)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true"); ap.add_argument("--input"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.validate:
        rng = random.Random(20261210)
        _, pos = read_fa(REPO + "original-dataset/AMP.te.fa"); _, neg = read_fa(REPO + "original-dataset/DECOY.te.fa")
        pos = [s for s in pos if len(s) >= 10]; neg = [s for s in neg if len(s) >= 10]
        pos = rng.sample(pos, 300); neg = rng.sample(neg, 300)
        sp = [x for x in score_list([f"p{i}" for i in range(300)], pos) if x is not None]
        sn = [x for x in score_list([f"n{i}" for i in range(300)], neg) if x is not None]
        au = auc(sp, sn)
        print(f"VALIDATE AUROC {au:.4f} on {len(sp)} AMP vs {len(sn)} decoy test sequences (inflated: FULL model saw them)")
        if au < 0.90:
            print("VALIDATE FAILED"); sys.exit(4)
        print("VALIDATE OK"); return
    ids, seqs = read_fa(a.input)
    sc = score_list(ids, seqs)
    with open(a.out, "w", newline="\n") as fh:
        fh.write("id\tsequence\tlength\tampscanner_prob\tnote\n")
        for i, s, x in zip(ids, seqs, sc):
            fh.write(f"{i}\t{s}\t{len(s)}\t" + ("" if x is None else f"{x:.6f}") + "\t" + ("" if x is not None else "refused (the authors' encoder needs >=10 aa)") + "\n")
    print("wrote", a.out, len(ids), "rows")

if __name__ == "__main__":
    main()
