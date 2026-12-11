# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Wrapper that scores sequences with the authors' own AMPlify code and its balanced 5-model ensemble (environment tf1_amp: python 3.6, TF 1.12); --validate runs two sanity checks.
# Inputs  : --input FASTA --out TSV, or --validate; the AMPlify repository (env AMPLIFY_REPO or <KP>/data_raw/amplify/20261201/repo).
# Outputs : TSV with id, sequence, length, amplify_prob, amplify_log_score, note.
# Runs from this pack alone: no (needs the AMPlify repository + the old TF environment)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 558b25c51323ae62
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""AMPlify (bcgsc/AMPlify, GPLv3; commit 3a07713c25b8a21ef66d31d10e121989d26d9320) scorer wrapper.  Runs in the isolated env  tf1_amp  (python 3.6, TF 1.12, Keras 2.2.4).
It imports the authors' own functions (src/AMPlify.py) and the authors' balanced ensemble (5 weight files); nothing is retrained or edited.
Modes:
  --validate   (i) AUROC on 300 AMP (AMPlify_AMP_test_common.fa) vs 300 non-AMP (AMPlify_non_AMP_test_balanced.fa) test sequences >= 0.90 (sanity: wrapper + weights work);
               (ii) wrapper == the authors' own CLI on 20 sequences (max abs diff <= 1e-6).     Exit 4 if either fails (T6: model not used).
  --input F.fasta --out O.tsv     score every sequence (2..200 aa, 20 standard residues): columns id, sequence, length, amplify_prob, amplify_log_score, note
"""
import sys, os, argparse, random, subprocess, glob, tempfile, math
REPO = os.environ.get("AMPLIFY_REPO", os.path.join(os.environ.get("KP", "external"), "data_raw/amplify/20261201/repo")).rstrip("/") + "/"
sys.path.insert(0, REPO + "src")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import AMPlify as A          # the authors' module (importing does not run main())

MODELS = [REPO + "models/balanced/AMPlify_balanced_model_weights_%d.h5" % (i + 1) for i in range(5)]
STD = set("ACDEFGHIKLMNPQRSTVWY")

def read_fa(p):
    ids, seqs = [], []
    cur = None
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            ids.append(line[1:].split()[0]); seqs.append("")
        else:
            seqs[-1] += line
    return ids, seqs

def score(seqs, models):
    ok = [i for i, s in enumerate(seqs) if 2 <= len(s) <= 200 and set(s) <= STD]
    out = [None] * len(seqs)
    if ok:
        X = A.one_hot_padding([seqs[i] for i in ok], A.MAX_LEN)
        ens, _ = A.ensemble(models, X)
        for k, i in enumerate(ok):
            out[i] = float(ens[k])
    return out

def auc(pos, neg):
    from scipy.stats import rankdata
    x = np.array(list(pos) + list(neg)); r = rankdata(x)
    n1, n0 = len(pos), len(neg)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true"); ap.add_argument("--input"); ap.add_argument("--out")
    a = ap.parse_args()
    models = A.load_multi_model(MODELS, A.build_amplify)
    if a.validate:
        rng = random.Random(20261210)
        _, pos = read_fa(REPO + "data/AMPlify_AMP_test_common.fa"); _, neg = read_fa(REPO + "data/AMPlify_non_AMP_test_balanced.fa")
        pos = rng.sample(pos, 300); neg = rng.sample(neg, 300)
        sp = [x for x in score(pos, models) if x is not None]; sn = [x for x in score(neg, models) if x is not None]
        au = auc(sp, sn)
        print(f"VALIDATE (i) AUROC {au:.4f} on {len(sp)} AMP vs {len(sn)} non-AMP test sequences")
        chk = pos[:10] + neg[:10]
        mine = score(chk, models)
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "chk.fa")
            open(fa, "w", newline="\n").write("".join(f">c{i}\n{s}\n" for i, s in enumerate(chk)))
            r = subprocess.run([sys.executable, REPO + "src/AMPlify.py", "-m", "balanced", "-s", fa, "-od", td, "-of", "tsv"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            fs = glob.glob(os.path.join(td, "AMPlify_balanced_results_*.tsv"))
            if r.returncode != 0 or not fs:
                print("VALIDATE (ii) the authors' CLI did not run:", r.stderr[-400:]); sys.exit(4)
            import csv
            rows = list(csv.DictReader(open(fs[0]), delimiter="\t"))
            cli = [float(x["Probability_score"]) for x in rows]
        dmax = max(abs(m - c) for m, c in zip(mine, cli))
        print(f"VALIDATE (ii) max abs diff wrapper vs authors' CLI on 20 sequences: {dmax:.2e} (CLI rounds to 8 decimals)")
        if au < 0.90 or dmax > 1e-6:
            print("VALIDATE FAILED"); sys.exit(4)
        print("VALIDATE OK"); return
    ids, seqs = read_fa(a.input)
    sc = score(seqs, models)
    with open(a.out, "w", newline="\n") as fh:
        fh.write("id\tsequence\tlength\tamplify_prob\tamplify_log_score\tnote\n")
        for i, s, x in zip(ids, seqs, sc):
            if x is None:
                fh.write(f"{i}\t{s}\t{len(s)}\t\t\trefused (length 2-200 / standard residues only)\n")
            else:
                ls = -10 * math.log10(1 - min(x, 0.99999999))
                fh.write(f"{i}\t{s}\t{len(s)}\t{x:.8f}\t{ls:.4f}\t\n")
    print("wrote", a.out, len(ids), "rows")

if __name__ == "__main__":
    main()
