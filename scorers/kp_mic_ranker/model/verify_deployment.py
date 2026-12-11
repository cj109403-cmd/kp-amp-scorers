"""Recompute deployment outputs from the packaged sequence, pooled, residue and head assets."""
import csv
from collections import Counter
from pathlib import Path
import importlib.util
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def module(name, path):
    """Import the Python file at path as a module called name."""
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def verify():
    """Rescore the packaged A-development entities from sequences and cached features and compare with deployment_reference.npz."""
    with (ROOT / "data/dev_entities.tsv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    indices = np.array([i for i,r in enumerate(rows) if r["setting"] == "A" and 10 <= len(r["seq"]) <= 20])
    if len(indices) != 314:
        raise ValueError("Unexpected number of A-development entities in the primary window")
    qc = module("synth_qc", ROOT / "code/synth_qc.py")
    scorer = module("portable_model", HERE / "model.py")
    with np.load(ROOT / "cache/features.npz", allow_pickle=False) as pooled:
        emb = [pooled[name][indices] for name in ("esmc", "pepbert", "prott5")]
    with np.load(ROOT / "cache/residues.npz", allow_pickle=False) as archive:
        keys = archive["seqs"].tolist()
        lookup = {s:i for i,s in enumerate(keys)}
        offsets, states = archive["offsets"], archive["states"]
    if len(lookup) != 482 or len(keys) != len(lookup) or offsets.shape != (483,):
        raise ValueError("Invalid residue cache index")
    if offsets[0] != 0 or offsets[-1] != len(states) or not np.array_equal(np.diff(offsets), [len(s) for s in keys]):
        raise ValueError("Invalid residue offsets")
    phys = []
    residues = []
    for i in indices:
        seq, form = rows[i]["seq"], rows[i]["form"]
        k = lookup[seq]
        residues.append(states[offsets[k]:offsets[k+1]])
        n = len(seq)
        counts = Counter(seq)
        m = qc.assess_peptide(seq, form)["metrics"]
        phys.append([n, math.log(n), *[counts[a]/n for a in "ACDEFGHIKLMNPQRSTVWY"],
                     m["charge_ph7"], m["charge_ph7"]/n, -m["mean_hydropathy"],
                     m["hydrophobic_moment_100"], m["hydrophobic_fraction"], float(form == "AMD")])
    current = scorer.score_many(emb, residues, np.asarray(phys))
    errors = {}
    with np.load(HERE / "deployment_reference.npz", allow_pickle=False) as reference:
        np.testing.assert_array_equal(reference["dev_row_1based"], indices+1)
        for name in ("rank_score", "threshold_score", "p16"):
            np.testing.assert_allclose(current[name], reference[name], rtol=0, atol=1e-12)
            errors[name] = float(np.max(np.abs(current[name]-reference[name])))
    return {"full_fit_deployment_entities": len(indices), "maximum_absolute_differences": errors}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
