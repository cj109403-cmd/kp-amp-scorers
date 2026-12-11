"""Read-only CLI acceptance check. Optional --with-snapshots runs only with explicit local snapshot access."""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
EXAMPLE = ROOT / "checks" / "example_peptides.tsv"
CLI = CODE / "predict_new_peptides.py"


def run(args, expected=0):
    """Run the prediction CLI offline on CPU; RuntimeError unless its exit code is expected."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = subprocess.run([sys.executable, "-I", "-B", str(CLI), *map(str, args)],
                            capture_output=True, text=True, env=env)
    if result.returncode != expected:
        raise RuntimeError(f"Exit {result.returncode}: {result.stderr}")
    return result


def as_rows(proc):
    """The result table on the standard output of a finished CLI run, as a list of dicts."""
    return list(csv.DictReader(io.StringIO(proc.stdout), delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-snapshots", action="store_true")
    for name in ("esmc", "pepbert", "prott5"):
        parser.add_argument("--" + name + "-snapshot", type=Path)
    args = parser.parse_args()
    measured = {}
    for mode, expected in (
        ("cache", [(0.502713907389, 0.296509126785), (0.427425402185, 0.248874039242),
                   (-0.00467798789207, 0.138646778493)]),
        ("light", [(0.236559139785, 0.193527489356), (0.166666666667, 0.0823812855009),
                   (0.00268817204301, 0.122858444119)]),
    ):
        rows = as_rows(run(["--mode", mode, "--input", EXAMPLE]))
        assert len(rows) == 3
        scores = np.array([(float(r["relative_rank_score"]), float(r["prob_mic_le_16uM"])) for r in rows])
        np.testing.assert_allclose(scores, expected, rtol=1e-6, atol=1e-7)
        assert rows[0]["seq"] == rows[1]["seq"] and rows[0]["form"] != rows[1]["form"]
        assert scores[0, 0] != scores[1, 0] and all(0 <= p <= 1 for p in scores[:, 1])
        assert any(f["code"] == "pi_extreme" for f in json.loads(rows[2]["synth_flags"]))
        measured[mode] = scores
        print(f"{mode}: three cases, two C-termini and synthesis flag matched")
    new = ["--sequence", "AVTNSQEYRL", "--form", "free"]
    rejected = run(["--mode", "cache", *new], expected=1)
    assert not rejected.stdout and "No complete three-model cache" in rejected.stderr
    light = as_rows(run(["--mode", "light", *new]))
    assert len(light) == 1 and 0 <= float(light[0]["prob_mic_le_16uM"]) <= 1
    print("Uncached sequence: explicit cache miss and successful light inference")
    if args.with_snapshots:
        options = []
        for name in ("esmc", "pepbert", "prott5"):
            path = getattr(args, name + "_snapshot")
            if path is not None:
                options.extend(["--" + name + "-snapshot", str(path)])
        rows = as_rows(run(["--mode", "full", "--input", EXAMPLE, *options]))
        assert len(rows) == 3
        scores = np.array([(float(r["relative_rank_score"]), float(r["prob_mic_le_16uM"])) for r in rows])
        print("Full vs cache absolute max [rank_score, p16]:", np.abs(scores - measured["cache"]).max(axis=0))
        # CDF ties at the score of an exact training row may move by one reference step.
        np.testing.assert_allclose(scores, measured["cache"], rtol=0, atol=0.01)


if __name__ == "__main__":
    main()
