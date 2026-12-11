"""The 428 hand-made "b3" features that the BMF head uses next to the ESM-C embedding.

Column order: amino-acid composition (20), dipeptide composition (400), net charge at pH 7, GRAVY,
isoelectric point, aromaticity, hydrophobic moments at three angles (3), sequence length.
The maths is the same as in the project's training code, so the stored BMF coefficients apply.
"""

import numpy as np

from amp_classifier.alphabet import AA20, AA_INDEX

B3_MAXLEN = 100  # composition and moment features read the first 100 residues only (valid inputs have at most 50)
N_B3_FEATURES = 428
# rotation per residue (degrees) of the three hydrophobic moments: ~100 for an alpha helix, 160-180 for a beta strand
MOMENT_ANGLES = (100, 160, 180)

# Eisenberg consensus hydrophobicity scale
EISENBERG = {
    "A": 0.62,
    "R": -2.53,
    "N": -0.78,
    "D": -0.90,
    "C": 0.29,
    "Q": -0.85,
    "E": -0.74,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "L": 1.06,
    "K": -1.50,
    "M": 0.64,
    "F": 1.19,
    "P": 0.12,
    "S": -0.18,
    "T": -0.05,
    "W": 0.81,
    "Y": 0.26,
    "V": 1.08,
}
EISENBERG_VECTOR = np.array([EISENBERG[a] for a in AA20], dtype=np.float64)


def encode_residues(seqs: list[str], maxlen: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode sequences as residue indices.

    Returns an int8 matrix ``[n, maxlen]`` holding the index in AA20 of every residue (-1 for
    padding and for letters outside AA20; only the first ``maxlen`` residues are encoded) and the
    int32 vector of the full sequence lengths.
    """
    codes = np.full((len(seqs), maxlen), -1, dtype=np.int8)
    lengths = np.zeros(len(seqs), dtype=np.int32)
    for i, seq in enumerate(seqs):
        lengths[i] = len(seq)
        for j, aa in enumerate(seq[:maxlen]):
            codes[i, j] = AA_INDEX.get(aa, -1)
    return codes, lengths


def aa_composition(codes: np.ndarray) -> np.ndarray:
    """Amino-acid composition ``[n, 20]``: share of each letter among the known residues of a row."""
    n_known = (codes >= 0).sum(1).astype(np.float64)
    counts = np.zeros((codes.shape[0], len(AA20)))
    for a in range(len(AA20)):
        counts[:, a] = (codes == a).sum(1)
    return counts / np.maximum(n_known, 1)[:, None]


def dipeptide_composition(codes: np.ndarray) -> np.ndarray:
    """Dipeptide composition ``[n, 400]``, column = 20 * first + second residue.

    Share of each ordered pair among the adjacent pairs of a row in which both residues are known.
    """
    first, second = codes[:, :-1].astype(np.int32), codes[:, 1:].astype(np.int32)
    known = (first >= 0) & (second >= 0)
    n_pairs = len(AA20) ** 2
    # pairs with an unknown residue go to one extra bin (index n_pairs) that is cut off again below
    pair = np.where(known, first * len(AA20) + second, n_pairs)
    n = codes.shape[0]
    flat = (pair + (n_pairs + 1) * np.arange(n)[:, None]).ravel()
    counts = np.bincount(flat, minlength=(n_pairs + 1) * n).reshape(n, n_pairs + 1)[:, :n_pairs]
    return counts.astype(np.float64) / np.maximum(known.sum(1), 1)[:, None]


def hydrophobic_moment(codes: np.ndarray, angle_deg: float) -> np.ndarray:
    """Eisenberg hydrophobic moment ``[n]`` for a rotation of ``angle_deg`` degrees per residue.

    Divided by the number of known residues (padding and unknown letters count as 0, not counted).
    """
    known = codes >= 0
    h = np.where(known, EISENBERG_VECTOR[np.clip(codes, 0, len(AA20) - 1)], 0.0)
    position = np.arange(codes.shape[1])[None, :]
    theta = np.deg2rad(angle_deg) * position
    moment = np.sqrt((h * np.sin(theta)).sum(1) ** 2 + (h * np.cos(theta)).sum(1) ** 2)
    return moment / np.maximum(known.sum(1), 1)


def physchem(seqs: list[str]) -> np.ndarray:
    """Net charge at pH 7, GRAVY, isoelectric point (searched in 0-14) and aromaticity ``[n, 4]``."""
    from Bio.SeqUtils import IsoelectricPoint
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    out = np.zeros((len(seqs), 4))
    for i, seq in enumerate(seqs):
        analysis = ProteinAnalysis(seq)
        iep = IsoelectricPoint.IsoelectricPoint(seq)
        out[i] = (iep.charge_at_pH(7.0), analysis.gravy(), iep.pi(min_=0.0, max_=14.0), analysis.aromaticity())
    return out


def b3_features(seqs: list[str]) -> np.ndarray:
    """The 428 hand-made features of the BMF head as float32 ``[n, 428]``."""
    codes, lengths = encode_residues(seqs, B3_MAXLEN)
    composition = aa_composition(codes)
    dipeptides = dipeptide_composition(codes)
    phys = physchem(seqs)
    charge, gravy, pi, aromaticity = (phys[:, k : k + 1] for k in range(4))
    moments = [hydrophobic_moment(codes, angle)[:, None] for angle in MOMENT_ANGLES]
    length = lengths.astype(np.float64)[:, None]
    x = np.hstack([composition, dipeptides, charge, gravy, pi, aromaticity, *moments, length])
    return x.astype(np.float32)
