# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Runner for Macrel's published AMP classifier (ONNX random forest) without onnxruntime, using onnx_tree_eval.py; --validate compares with Macrel's own expected output.
# Inputs  : --input FASTA --out TSV, or --validate; the Macrel repository (env MACREL_REPO or <KP>/data_raw/macrel/20261201/repo).
# Outputs : TSV with id, macrel_prob_AMP, macrel_label, note.
# Runs from this pack alone: no (needs the Macrel repository)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = aa68a821e88e5355
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""Runner for Macrel's published AMP classifier (macrel/data/models/AMP.onnx.gz) WITHOUT onnxruntime.

Features: Macrel's own code (macrel.AMP_features.fasta_features, imported from the repo, unchanged; includes the
'drop leading M' normalisation).  Model: the shipped ONNX random forest, evaluated by scripts/onnx_tree_eval.py.
Probability of 'AMP' = see ORIENT below; the orientation of the single stored weight is decided by the validation run against
Macrel's shipped expected output (tests/peptides/expected.prediction, produced by Macrel v1.6.1), not assumed.

Hemolysis model Hemo.onnx.gz is NOT on disk (skipped at download), so Macrel's hemolysis column cannot be produced.

Run (WSL): <python of the amp-esmc env> -I run_macrel.py --validate
           <python of the amp-esmc env> -I run_macrel.py --input x.fasta --out y.tsv
"""
import sys, os, argparse, hashlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.environ.get("MACREL_REPO", os.path.join(os.environ.get("KP", "external"), "data_raw/macrel/20261201/repo"))
sys.path.insert(0, REPO)
import onnx_tree_eval as O  # noqa: E402
from macrel.AMP_features import fasta_features  # noqa: E402

MODEL = REPO + "/macrel/data/models/AMP.onnx.gz"


def load():
    nodes, tcs, raw = O.load_tree_classifier_from_gz(MODEL)
    assert len(tcs) == 1
    return O.TreeEnsemble(tcs[0])


def score_fasta(te, path, orient):
    feats = fasta_features(path)
    X = feats.iloc[:, 2:].values.astype(np.float32)
    s = te.predict_scores(X)
    s0 = s[:, 0]
    p_amp = s0 if orient == "w0_is_AMP" else 1.0 - s0
    return feats, s, p_amp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--orient", default=None, choices=["w0_is_AMP", "w0_is_NAMP"])
    ap.add_argument("--input"); ap.add_argument("--out")
    a = ap.parse_args()
    te = load()
    print("model sha256 (gz file):", hashlib.sha256(open(MODEL, "rb").read()).hexdigest(), file=sys.stderr)
    print("trees", len(te.trees), "nodes", te.n_nodes, "classlabels", te.classlabels, "weights only for class ids", te.class_id_set, file=sys.stderr)
    if a.validate:
        exp = pd.read_csv(REPO + "/tests/peptides/expected.prediction", sep="\t", comment="#")
        print("expected rows", len(exp), "columns", list(exp.columns), file=sys.stderr)
        fa = REPO + "/example_seqs/expep.faa.gz"
        feats = fasta_features(fa)
        print("feature rows", len(feats), file=sys.stderr)
        X = feats.iloc[:, 2:].values.astype(np.float32)
        s = te.predict_scores(X)
        s0 = s[:, 0]
        mine = pd.DataFrame({"Access": feats.index, "Sequence": feats["sequence"].values, "s0": s0})
        m = exp.merge(mine, on="Access", how="left", suffixes=("", "_mine"))
        print("matched rows", int(m.s0.notna().sum()), "of", len(exp), "| same sequence:", int((m.Sequence == m.Sequence_mine).sum()))
        for name, p in (("w0_is_AMP", m.s0), ("w0_is_NAMP", 1 - m.s0)):
            d = (np.round(p, 3) - m.AMP_probability).abs()
            print(f"ORIENT {name}: exact match to 3 decimals in {int((d < 1e-9).sum())}/{len(m)} rows; max |round(p,3)-expected|={d.max():.4f}; "
                  f"max |p-expected|={(p - m.AMP_probability).abs().max():.5f}")
        # score range sanity: all in 0..1?
        print("s0 range", float(s0.min()), float(s0.max()))
        # how many sequences in the fasta in total vs expected
        return
    orient = a.orient or "w0_is_NAMP"  # decided by --validate (897/897 exact), see logs/s1_macrel_validate.log
    feats, s, p_amp = score_fasta(te, a.input, orient)
    with open(a.out, "w") as f:
        f.write("id\tmacrel_prob_AMP\tmacrel_label\tnote\n")
        for i, p in zip(feats.index, p_amp):
            f.write(f"{i}\t{p:.6f}\t{'AMP' if p > 0.5 else 'NAMP'}\tMacrel designed for <100 aa natural-like smORFs; orientation={orient}\n")
    print("wrote", a.out, file=sys.stderr)


if __name__ == "__main__":
    main()
