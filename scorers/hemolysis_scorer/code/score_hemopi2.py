#!/usr/bin/env python3
"""HemoPI2 random-forest classifier (the author's released model; pinned upstream commit 2b67a5c85422b25ae847100ebaa81ad586950928) as a batch scorer.

The author's files are NOT part of this package (the author's code is under GPL-3.0; the terms of the weights and data files were not checked, see docs/HEMOPI2.md). Download them yourself and point --hemopi2-dir at the folder that CONTAINS the extracted 'Model/' folder.
This script (1) checks the SHA-256 of every needed upstream file, (2) runs the author's own feature script (composition_calculate.py) in a subprocess, (3) loads the author's random forest
(only after its hash matched) and writes predict_proba[:, 1].

Needs the Python environment of the author's model: scikit-learn 1.3.1 (the pickle was written with it), numpy, pandas (see docs/HEMOPI2.md).
Input: FASTA or TSV/CSV with columns id, sequence; 20 standard amino acids, 6-40 aa. HemoPI2 does not represent C-terminal amidation.
Output TSV: id, raw_score (unrounded probability of the hemolytic class), score_round3 (what the author's own script reports), pred_label (the author's default call: score_round3 >= 0.45; NOT a pass line of this project), sequence (the scored sequence, so that score_both.py --hemopi2-scores can check that the file belongs to its input).
Usage:  python -I score_hemopi2.py --input in.tsv --output out.tsv --hemopi2-dir /path/containing/Model
"""
import argparse
import csv
import hashlib
import math
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_common as C  # noqa: E402

COMMIT = "2b67a5c85422b25ae847100ebaa81ad586950928"
SKLEARN = "1.3.1"
ASSETS = {
    "Model/composition_calculate.py": "c75b4b079264cbf2ec89d95e3a0fe1633a8611be84d7ea373d02c2a148902562",
    "Model/hemopi2_ml_clf.sav": "63973510af1b883c505e0c475297b4f9edf07b5c7bcd91546ffcb4fdec62dac5",
    "Model/Data/atom.csv": "16de8b333ff6dbc7539ea9d1d77a114ff6db09a6c53ddfb9ce7153aa08abaaa5",
    "Model/Data/bonds.csv": "9ded52e577d0f44d2a1d9cc5d932c89d312a973cf47aa538743b3b44c770f915",
    "Model/Data/PhysicoChemical.csv": "f8e94cf9464539ddd0e9e97a20da2fe0ffbdcb8a48c1a632d7117153bea11c04",
    "Model/Data/data": "ee61f3c40c87ccacd1b2070faad781ad0ce2e923a52b74d2a9836e2a5884061d",
    "Model/Data/Schneider-Wrede.csv": "5ae5c4e83e41490464ac0fc120e209de2e87a2b37b8ed3350b028b7760b89a56",
    "Model/Data/Grantham.csv": "87baa46a74c6510d466011358973d340d943844aeb8ce5fb46541db97aaa883c",
    "Model/Data/aa_attr_group.csv": "8cfa34e00a569810ab9af6c2562e27bb3dc2064eac0f24ca2920faa7ea90b4d9",
}
CHUNK = 200  # peptides per call of the author's feature script
LABEL_CUTOFF = 0.45  # the author's default call: score_round3 >= 0.45 is "Hemolytic"


def check_assets(root):
    """Problems (list of strings) with the author's files under root: missing, or not the pinned SHA-256."""
    return C.check_pinned_files(root, ASSETS)


def write_scores(out, res):
    """res: list of (id, sequence, raw probability). The sequence is the last column."""
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(("id", "raw_score", "score_round3", "pred_label", "sequence"))
        for ident, seq, s in res:
            s3 = round(s, 3)
            w.writerow((ident, format(s, ".10f"), format(s3, ".3f"), "Hemolytic" if s3 >= LABEL_CUTOFF else "Non-Hemolytic", seq))


def main():
    C.safe_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--hemopi2-dir", required=True, help="folder that contains the extracted 'Model/' folder")
    ap.add_argument("--tmp-dir", default=None, help="scratch folder for the feature file (default: system temp)")
    ap.add_argument("--allow-other-sklearn", action="store_true", help="run with a scikit-learn version other than 1.3.1 (not tested; results may differ)")
    a = ap.parse_args()
    out = Path(a.output)
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    root = Path(a.hemopi2_dir).resolve()
    bad = check_assets(root)
    if bad:
        sys.exit("HemoPI2 files do not match the pinned release:\n  " + "\n  ".join(bad))
    import sklearn
    if sklearn.__version__ != SKLEARN and not a.allow_other_sklearn:
        sys.exit(f"scikit-learn {sklearn.__version__} found, {SKLEARN} required (the author's pickle was written with it). Use the environment in docs/HEMOPI2.md.")
    import pandas as pd
    try:
        rows = C.read_input(a.input)
    except (ValueError, OSError) as e:
        sys.exit(f"input error: {e}")
    model_bytes = (root / "Model" / "hemopi2_ml_clf.sav").read_bytes()
    assert hashlib.sha256(model_bytes).hexdigest() == ASSETS["Model/hemopi2_ml_clf.sav"]
    forest = pickle.loads(model_bytes)  # only after the hash matched
    assert list(forest.classes_) == [0, 1]
    res = []
    for i in range(0, len(rows), CHUNK):
        part = rows[i:i + CHUNK]
        with tempfile.TemporaryDirectory(dir=a.tmp_dir) as tmp:
            t = Path(tmp)
            with open(t / "seqs", "w", encoding="ascii", newline="\n") as fh:  # LF line ends on every OS
                fh.write("".join(r["sequence"] + "\n" for r in part))
            feats = t / "features.csv"
            p = subprocess.run([sys.executable, "-I", str(root / "Model" / "composition_calculate.py"), str(t / "seqs"), str(t), str(feats)],
                               cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env={**os.environ, "TMPDIR": str(t)})
            if p.returncode:
                sys.exit("the author's feature script failed:\n" + p.stderr.decode(errors="replace")[-500:])
            frame = pd.read_csv(feats)
            if frame.shape != (len(part), forest.n_features_in_):
                sys.exit(f"unexpected feature table shape {frame.shape}")
            pr = forest.predict_proba(frame)[:, 1]
            for r, s in zip(part, pr):
                if not (math.isfinite(s) and 0 <= s <= 1):
                    sys.exit("unexpected probability")
                res.append((r["id"], r["sequence"], float(s)))
    write_scores(out, res)
    print(f"scored {len(res)} sequences with HemoPI2 RF (commit {COMMIT[:8]}, scikit-learn {sklearn.__version__}) -> {out}")


if __name__ == "__main__":
    main()
