"""F-204: score_many pairs the pooled blocks by row position; only ESM-C is cross-checked.
The fix adds an optional row_keys guard (one key per row for every block; mismatch -> ValueError).

Run (numpy only):
    python -B tests/mic/test_f204.py                           # fixed copy: all must pass
    set MIC_VARIANT=base && python -B tests/mic/test_f204.py   # baseline: the guard tests must FAIL
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _support as S  # noqa: E402

NAMES = ("esmc", "pepbert", "prott5", "phys", "residues")


def same_length_pair(phys):
    lengths = phys[:, 0]
    for i in range(len(lengths)):
        for j in range(i + 1, len(lengths)):
            if lengths[i] == lengths[j]:
                return i, j
    raise AssertionError("no same-length pair in the fictional batch")


def swapped(blocks, phys, i, j):
    """Swap rows i, j of the pepbert / prott5 / phys blocks only (the AG scenario)."""
    b = [x.copy() for x in blocks]
    p = phys.copy()
    for arr in (b[1], b[2], p):
        arr[[i, j]] = arr[[j, i]]
    return b, p


class Guard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = S.build_pack(S.VARIANT)
        cls.model = S.load_model(cls.pack)
        cls.blocks, cls.residues, cls.phys, cls.seqs, _ = S.fictional_inputs(cls.pack, 24, seed=8, spread=0.6)
        cls.i, cls.j = same_length_pair(cls.phys)

    def keys_travelling_with_rows(self):
        """Each block carries its own keys: the swapped blocks carry swapped keys."""
        k = {n: list(self.seqs) for n in NAMES}
        for n in ("pepbert", "prott5", "phys"):
            k[n][self.i], k[n][self.j] = k[n][self.j], k[n][self.i]
        return k

    def test_swapped_noncentral_blocks_rejected_when_keys_given(self):
        b, p = swapped(self.blocks, self.phys, self.i, self.j)
        with self.assertRaises(ValueError) as ctx:
            self.model.score_many(b, self.residues, p, row_keys=self.keys_travelling_with_rows())
        self.assertIn("not row-aligned", str(ctx.exception))

    def test_each_single_block_swap_rejected(self):
        for name in ("esmc", "pepbert", "prott5", "phys", "residues"):
            keys = {n: list(self.seqs) for n in NAMES}
            keys[name][self.i], keys[name][self.j] = keys[name][self.j], keys[name][self.i]
            with self.assertRaises(ValueError, msg=name):
                self.model.score_many(self.blocks, self.residues, self.phys, row_keys=keys)

    def test_bad_key_container_rejected(self):
        good = {n: list(self.seqs) for n in NAMES}
        short = dict(good, pepbert=self.seqs[:-1])
        missing = {n: v for n, v in good.items() if n != "prott5"}
        for bad in (short, missing, list(self.seqs), {**good, "extra": self.seqs}):
            with self.assertRaises(ValueError):
                self.model.score_many(self.blocks, self.residues, self.phys, row_keys=bad)

    def test_consistent_keys_give_identical_scores(self):
        keys = {n: list(self.seqs) for n in NAMES}
        with_keys = self.model.score_many(self.blocks, self.residues, self.phys, row_keys=keys)
        without = self.model.score_many(self.blocks, self.residues, self.phys)
        for k in ("rank_score", "threshold_score", "p16"):
            self.assertTrue(np.array_equal(np.asarray(with_keys[k]), np.asarray(without[k])), k)
        # keys may be numpy arrays too
        arr = {n: np.array(self.seqs) for n in NAMES}
        again = self.model.score_many(self.blocks, self.residues, self.phys, row_keys=arr)
        self.assertTrue(np.array_equal(np.asarray(again["p16"]), np.asarray(without["p16"])))


class DocumentedLimit(unittest.TestCase):
    """Without row_keys the pairing is still positional: this is NOT detected (true for baseline and fix)."""

    def test_unkeyed_swap_still_silently_changes_scores(self):
        pack = S.build_pack(S.VARIANT)
        model = S.load_model(pack)
        blocks, residues, phys, _, _ = S.fictional_inputs(pack, 24, seed=8, spread=0.6)
        i, j = same_length_pair(phys)
        ok = model.score_many(blocks, residues, phys)
        b, p = swapped(blocks, phys, i, j)
        bad = model.score_many(b, residues, p)                       # no exception
        self.assertGreater(float(np.max(np.abs(np.asarray(ok["p16"]) - np.asarray(bad["p16"])))), 1e-4)


class Regression(unittest.TestCase):
    """Calls without row_keys: baseline vs fixed bit-identical."""

    def test_unkeyed_calls_bit_identical(self):
        base, fixed = S.build_pack("base"), S.build_pack("fixed")
        mb, mf = S.load_model(base), S.load_model(fixed)
        worst = 0.0
        for seed, spread in ((11, 0.5), (12, 1.0), (13, 2.0)):
            blocks, residues, phys, _, _ = S.fictional_inputs(base, 30, seed=seed, spread=spread)
            a, b = mb.score_many(blocks, residues, phys), mf.score_many(blocks, residues, phys)
            for k in ("rank_score", "threshold_score", "p16"):
                self.assertTrue(np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k)
                worst = max(worst, float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))))
        self.assertEqual(worst, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
