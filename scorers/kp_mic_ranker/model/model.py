"""Portable inference for the A-development continuous rank and 16 µM screening models.

Call score_many([esmc, pepbert, prott5], residues, phys). Each row represents one
10–20 aa peptide with a free or amidated C terminus. Model inputs include no labels.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import importlib.util

import numpy as np

HERE = Path(__file__).resolve().parent
VIEWS = ("esmc", "pepbert", "prott5", "phys")

N_PHYS = 28                      # physicochemical features per peptide (see peptide_features.describe)
RESIDUE_DIM = 1152               # ESM-C hidden size of the per-residue matrices
MIN_LENGTH, MAX_LENGTH = 10, 20  # scoring window in amino acids
N_REFERENCE = 490                # entries of each empirical training reference
TIE_TOLERANCE = 1e-10            # a score this close to a reference anchor counts as tied with it

MODEL_SHA256 = {
    "mean_scorer.npz": "fafc26e7c0341c245b1880a95ba07a51f417febca4dc3a695f0a2ed4a8f460c8",
    "threshold_addon.npz": "a56def4ae37dc4d78c775dd98692aead676c28d7583276d073a7576b8ade0ba4",
    "family_correction.npz": "8fe4426f534a6bffe1149616eae769547e8491eea161317d73c20e8c84ff03b5",
    "equal_logistic.json": "5364b5e32a8a084db4244c3ef54b7f1225ef4f6dd24385f4e38b1b90afa35288",
    # The three modules that _load imports are fingerprinted too, so an edited copy is refused before it runs.
    "mean_ranker.py": "553fa4c11751701e339c1d8701394add1454aebf147886a4388a5673cdd97e63",
    "family_corrector.py": "f497835ae22c032ca50aa01d4fa5fa1931bcce04311aec4ec78b3b9c395ca982",
    "calibration.py": "a58ca52da9baadda1c9213779c17593465ed42438b9f327621d919605dff0aee"
}


def _module(filename):
    """Import HERE/filename as a module named after the file."""
    spec = importlib.util.spec_from_file_location(filename[:-3], HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _load():
    """Check the fingerprints, then load the three modules and all weights score_many needs (cached after the first call)."""
    for name, expected in MODEL_SHA256.items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Model fingerprint mismatch: " + name)
    mean_api = _module("mean_ranker.py")
    family_api = _module("family_corrector.py")
    calib_api = _module("calibration.py")
    with np.load(HERE / "mean_scorer.npz", allow_pickle=False) as f:
        mean_weights = dict(f)
    with np.load(HERE / "threshold_addon.npz", allow_pickle=False) as f:
        threshold = dict(f)
    for name in ("threshold_reference", "phys_rank_reference"):
        ref = threshold[name]
        if ref.shape != (N_REFERENCE,) or not np.isfinite(ref).all() or (np.diff(ref) < 0).any():
            raise ValueError("Invalid empirical training reference: " + name)
    return (mean_api, mean_weights, family_api, family_api.load_scorer(), threshold,
            calib_api.EqualRankCalibrator.from_file())


def _midrank(reference, values):
    """Midrank percentile of values in the sorted reference; a value within TIE_TOLERANCE of an anchor ties with it."""
    if not np.isfinite(values).all():
        raise ValueError("Non-finite score cannot be ranked against the reference")
    left = np.searchsorted(reference, values - TIE_TOLERANCE, side="left")
    right = np.searchsorted(reference, values + TIE_TOLERANCE, side="right")
    return (left + right) / (2 * len(reference))


def _beyond(reference, values):
    """True where _midrank is pinned at 0 or 1 because the score lies outside the reference range."""
    return (values - TIE_TOLERANCE > reference[-1]) | (values + TIE_TOLERANCE < reference[0])


def _check_row_keys(row_keys, n):
    """Require one key per row for every input block (e.g. the peptide sequence it was built from)
    and the same keys, in the same order, in all five blocks."""
    names = (*VIEWS, "residues")
    if not isinstance(row_keys, dict) or set(row_keys) != set(names):
        raise ValueError("row_keys must be a dict with one key list for each of: " + ", ".join(names))
    reference = list(row_keys[names[0]])
    for name in names:
        keys = list(row_keys[name])
        if len(keys) != n:
            raise ValueError(f"row_keys[{name!r}] has {len(keys)} keys for {n} rows")
        if keys != reference:
            bad = next(i for i, (a, b) in enumerate(zip(keys, reference)) if a != b)
            raise ValueError(f"Block {name!r} is not row-aligned with {names[0]!r}: first mismatch at row {bad}")


def score_many(pooled_blocks, residues, phys, row_keys=None):
    """Return aligned rank_score, threshold_score and p16 vectors.

    rank_score is a continuous relative activity score. threshold_score is the
    original 16 µM screening score. p16 maps the screening score to a historical
    A-development probability with the fixed cross-prediction-based calibration.
    The percentile scores are capped at 0 and 1 outside their training reference, so the result
    also carries raw_rank_score and raw_threshold_score (uncapped) and beyond_reference (True where
    any reference was exceeded). See README.md for input conventions and held-out evaluation.

    The blocks are paired by row position; only the ESM-C block is cross-checked against the residues.
    row_keys (optional) makes the pairing checkable: a dict with one list of n keys for each of
    esmc, pepbert, prott5, phys and residues (e.g. the peptide sequence each block was built from);
    ValueError if the five lists differ. Without row_keys nothing beyond the ESM-C check is verified.
    """
    mean_api, mean_weights, family_api, family_weights, threshold, calibration = _load()
    phys = np.asarray(phys, dtype=np.float64)
    if phys.ndim != 2 or phys.shape[1] != N_PHYS or not len(phys) or not np.isfinite(phys).all():
        raise ValueError("Expected a nonempty finite (n, 28) physicochemical matrix")
    lengths = phys[:, 0]
    if ((lengths < MIN_LENGTH) | (lengths > MAX_LENGTH) | (lengths != np.floor(lengths))).any():
        raise ValueError("Scoring requires sequences of 10–20 amino acids")
    if not np.isin(phys[:, -1], (0., 1.)).all():
        raise ValueError("C-terminal form must be encoded as free=0 or AMD=1")
    if len(residues) != len(phys) or any(np.shape(h) != (int(n), RESIDUE_DIM) for h, n in zip(residues, lengths)):
        raise ValueError("Expected one unpadded, length-matched ESM-C matrix per sequence")
    if row_keys is not None:
        _check_row_keys(row_keys, len(phys))
    raw = mean_api.score_numpy(residues, pooled_blocks, phys, mean_weights)["mean_mean2"]
    percentile = family_api.base_percentile(raw, family_weights)
    rank = family_api.score_batch(percentile, *pooled_blocks, phys, family_weights)
    threshold_raw = np.full(len(phys), float(threshold["threshold_intercept"]))
    for name, block in zip(VIEWS, [*pooled_blocks, phys]):
        x = np.asarray(block, dtype=np.float64)
        scaled = (x - mean_weights[name + "_mean"]) / mean_weights[name + "_scale"]
        threshold_raw += scaled @ threshold[name + "_threshold_coef"]
    # Threshold fusion uses the original teacher reference, as in the strict five folds.
    equal = (_midrank(threshold["phys_rank_reference"], raw)
             + _midrank(threshold["threshold_reference"], threshold_raw)) / 2
    probability = np.asarray(calibration.predict_batch(equal, lengths))
    beyond = (_beyond(family_weights["base_reference"], raw) | _beyond(threshold["phys_rank_reference"], raw)
              | _beyond(threshold["threshold_reference"], threshold_raw))
    return {"rank_score": rank, "threshold_score": equal, "p16": probability,
            "raw_rank_score": raw, "raw_threshold_score": threshold_raw, "beyond_reference": beyond}
