"""Comparing a fresh run with an expected-output table (the pack's example, or an earlier run)."""

import csv

import numpy as np


def average_ranks(x: np.ndarray) -> np.ndarray:
    """0-based ranks; tied values share the mean of the ranks they span."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - 1 - (counts - 1) / 2.0)[inverse].astype(np.float64)


def spearman(a, b) -> float:
    """Spearman rank correlation with average ranks for ties.

    NaN for fewer than two values, non-finite values or a constant vector.

    Raises:
        ValueError: if the two vectors differ in length.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("spearman: the two vectors differ in length")
    if a.size < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    ra, rb = average_ranks(a), average_ranks(b)
    if ra.min() == ra.max() or rb.min() == rb.max():  # a constant column has no rank correlation
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def compare_with(expected_path, ids, e1, tol, seqs=None) -> bool:
    """Compare scored E1 values with an expected-output TSV and print a summary.

    Args:
        expected_path: TSV with the columns ``id`` and ``E1`` (and optionally ``sequence``).
        ids: the scored ids; ``e1`` is aligned with them.
        e1: the scored E1 values.
        tol: largest ``|dE1|`` that still counts as a match.
        seqs: the scored sequences; when given and the table has a ``sequence`` column they are compared too.

    Returns:
        True if the ids (and sequences) agree and ``max |dE1| <= tol``.

    Raises:
        ValueError: if the table lists an id more than once.
    """
    with open(expected_path, encoding="utf-8-sig") as f:  # utf-8-sig: a BOM must not spoil the 'id' header
        reader = csv.DictReader(f, delimiter="\t")
        rows, columns = list(reader), list(reader.fieldnames or [])
    seen, repeated = set(), {}  # `repeated` is used as an ordered set, in order of the second sighting
    for row in rows:
        if row["id"] in seen:
            repeated[row["id"]] = None
        seen.add(row["id"])
    if repeated:
        raise ValueError(
            f"the expected table {expected_path} lists these ids more than once "
            f"(whether or not their values agree): {list(repeated)}"
        )
    expected = {row["id"]: float(row["E1"]) for row in rows}
    if set(expected) != set(ids):
        print(f"COMPARE FAILED: the ids of {expected_path} differ from the scored ids")
        return False
    if seqs is not None and "sequence" in columns:
        scored_seq = dict(zip(ids, seqs, strict=True))
        differing = [r["id"] for r in rows if (r["sequence"] or "").strip() != scored_seq[r["id"]]]
        if differing:
            print(
                f"COMPARE FAILED: for {len(differing)} id(s) the sequence in {expected_path} "
                f"differs from the scored sequence; first ones: {differing[:10]}"
            )
            return False
    elif seqs is not None:
        print(f"note: {expected_path} has no sequence column, so only E1 is compared (the sequences are not)")
    position = {i: k for k, i in enumerate(ids)}
    scored = np.array([e1[position[i]] for i in expected], dtype=np.float64)
    wanted = np.array(list(expected.values()), dtype=np.float64)
    diff = np.abs(scored - wanted)
    ok = float(diff.max()) <= tol
    rho = spearman(scored, wanted) if len(scored) > 2 else float("nan")
    print(
        f"compare with {expected_path}: {len(scored)} sequences, max |dE1| = {diff.max():.3g}, "
        f"mean = {diff.mean():.3g}, Spearman = {rho:.6f}"
    )
    if ok:
        print(f"COMPARE OK (max difference <= {tol:g})")
    else:
        print(f"COMPARE FAILED (max difference > {tol:g}): check the environment (see README)")
    return ok
