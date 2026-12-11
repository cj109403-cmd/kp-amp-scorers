"""Shared entity-level chemistry and small 28-feature inference functions."""
import importlib.util
import math
from collections import Counter
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def from_file(path):
    """Import the Python file at path as a module named after the file."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


QC = from_file(CODE / "synth_qc.py")


def describe(sequence, form):
    """Return the 28 physicochemical features of one peptide and its synth_qc record.

    Column order: length, ln(length), the 20 residue fractions in AMINO_ACIDS order, net charge at pH 7,
    charge per residue, minus the mean hydropathy, hydrophobic moment at 100 degrees, hydrophobic fraction,
    and the C-terminal form (free = 0, AMD = 1). ValueError if the sequence or the form is invalid.
    """
    info = QC.assess_peptide(sequence, form)
    if not info["sequence_valid"] or not info["c_term_valid"]:
        raise ValueError(f"Invalid sequence or C-terminal form: {sequence!r}, {form!r}")
    n = len(sequence)
    counts = Counter(sequence)
    m = info["metrics"]
    x = [n, math.log(n), *[counts[a] / n for a in AMINO_ACIDS],
         m["charge_ph7"], m["charge_ph7"] / n, -m["mean_hydropathy"],
         m["hydrophobic_moment_100"], m["hydrophobic_fraction"], float(form == "AMD")]
    return np.asarray(x, dtype=float), info


def light_predict(phys, weights):
    """Light-mode scores. rank_score is the percentile of raw_rank_score in the reference and is capped at 0/1
    outside it; raw_rank_score keeps the uncapped linear score and beyond_reference marks the capped rows."""
    phys = np.asarray(phys)
    if phys.shape[-1:] != (28,) or not np.isfinite(phys).all():
        raise ValueError("Expected finite physicochemical features with 28 values on the last axis")
    raw = ((phys - weights["rank_mean"]) / weights["rank_scale"]) @ weights["rank_coef"] + weights["rank_bias"]
    ref = weights["rank_reference"]
    rank = (np.searchsorted(ref, raw, "left") + np.searchsorted(ref, raw, "right")) / (2 * len(ref))
    logits = ((phys - weights["class_mean"]) / weights["class_scale"]) @ weights["class_coef"] + weights["class_bias"]
    p = np.exp(-np.logaddexp(0., -logits))
    return dict(rank_score=rank, threshold_score=logits, p16=p, raw_rank_score=raw, raw_threshold_score=logits.copy(),
                beyond_reference=(raw > ref[-1]) | (raw < ref[0]))
