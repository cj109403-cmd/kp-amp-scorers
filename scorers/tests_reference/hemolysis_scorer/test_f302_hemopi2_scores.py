"""F-302: score_both.read_hemopi2() (the --hemopi2-scores merge step) must check the SEQUENCES, not only the id set.
Fictional fixtures only (fixed seed). numpy only; no stub module needed (score_hemopi2 / score_both import only stdlib + numpy + h3_common).
The HemoPI2 model itself (sklearn pickle) is never loaded: the score file is written by the writer function / by a copy of the baseline writer lines.
H3_VARIANT=baseline -> the repro tests must FAIL;  H3_VARIANT=next (default) -> everything passes.
"""
import inspect
import math
import random
import tempfile
import unittest
from pathlib import Path

import h3pack_loader as L

AA = "ACDEFGHIKLMNPQRSTVWY"


def make_batch(n, seed, ids=None):
    rng = random.Random(seed)
    rows, seen = [], set()
    while len(rows) < n:
        s = "".join(rng.choice(AA) for _ in range(rng.randint(8, 30)))
        if s in seen:
            continue
        seen.add(s)
        rows.append({"id": ids[len(rows)] if ids else f"p{len(rows):03d}", "sequence": s, "c_term": "unknown"})
    return rows


def make_scores(n, seed):
    rng = random.Random(seed)
    return [rng.randint(0, 200) / 200 for _ in range(n)]


def baseline_format_file(path, rows, scores):
    """A copy of the baseline score_hemopi2.main() writer lines: columns id, raw_score, score_round3, pred_label."""
    import csv
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(("id", "raw_score", "score_round3", "pred_label"))
        for r, s in zip(rows, scores):
            s3 = round(s, 3)
            w.writerow((r["id"], format(s, ".10f"), format(s3, ".3f"), "Hemolytic" if s3 >= 0.45 else "Non-Hemolytic"))


def write_file(mods, path, rows, scores):
    """Write a score file in the format of the code under test."""
    HP = mods["score_hemopi2"]
    if hasattr(HP, "write_scores"):
        HP.write_scores(Path(path), [(r["id"], r["sequence"], s) for r, s in zip(rows, scores)])
    else:
        baseline_format_file(path, rows, scores)


def call_read(mods, path, rows):
    """read_hemopi2 takes either the id set (baseline) or {id: sequence} (fixed); the second parameter is named 'ids' / 'seqs' accordingly."""
    SB = mods["score_both"]
    p = list(inspect.signature(SB.read_hemopi2).parameters)[1]
    arg = {r["id"] for r in rows} if p == "ids" else {r["id"]: r["sequence"] for r in rows}
    return SB.read_hemopi2(str(path), arg)


class ReadHemopi2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.M = L.under_test()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.A = make_batch(12, seed=3021)
        self.sA = make_scores(12, seed=1)

    def tearDown(self):
        self.tmp.cleanup()

    # ---------- the reported defect ----------
    def test_same_ids_other_batch_is_rejected(self):
        """HemoPI2 output of batch A (ids p000..p011) is offered for batch B = same ids, different peptides."""
        B = make_batch(12, seed=3022, ids=[r["id"] for r in self.A])
        self.assertNotEqual([r["sequence"] for r in self.A], [r["sequence"] for r in B])
        f = self.dir / "hp_A.tsv"
        write_file(self.M, f, self.A, self.sA)
        with self.assertRaises(SystemExit) as cm:
            call_read(self.M, f, B)
        self.assertNotEqual(cm.exception.code, 0)

    def test_one_changed_sequence_is_rejected_and_named(self):
        B = [dict(r) for r in self.A]
        s = B[7]["sequence"]
        B[7]["sequence"] = ("A" if s[0] != "A" else "C") + s[1:]
        f = self.dir / "hp_A.tsv"
        write_file(self.M, f, self.A, self.sA)
        with self.assertRaises(SystemExit) as cm:
            call_read(self.M, f, B)
        self.assertIn("p007", str(cm.exception.code))

    def test_file_without_sequence_column_is_rejected(self):
        """An output file in the old format (no sequence column) cannot be checked, so it is refused with a one-line message."""
        f = self.dir / "hp_old.tsv"
        baseline_format_file(f, self.A, self.sA)
        with self.assertRaises(SystemExit) as cm:
            call_read(self.M, f, self.A)
        self.assertIn("sequence", str(cm.exception.code))

    def test_duplicate_column_names_are_rejected(self):
        f = self.dir / "hp_dupcol.tsv"
        lines = ["id\traw_score\tscore_round3\tpred_label\tsequence\traw_score"]
        for r, s in zip(self.A, self.sA):
            lines.append(f"{r['id']}\t{s:.10f}\t{round(s, 3):.3f}\tx\t{r['sequence']}\t0.5")
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            call_read(self.M, f, self.A)

    # ---------- matching file ----------
    def test_matching_file_is_accepted_and_values_are_read_exactly(self):
        f = self.dir / "hp_A.tsv"
        write_file(self.M, f, self.A, self.sA)
        got = call_read(self.M, f, self.A)
        self.assertEqual(list(got), [r["id"] for r in self.A])
        self.assertEqual(list(got.values()), [float(format(s, ".10f")) for s in self.sA])

    # ---------- controls that already worked ----------
    def test_missing_extra_duplicate_and_bad_values_still_rejected(self):
        f = self.dir / "hp_A.tsv"
        write_file(self.M, f, self.A, self.sA)
        with self.assertRaises(SystemExit):
            call_read(self.M, f, self.A[:-1])                       # one id missing from the input -> extra id in the file
        with self.assertRaises(SystemExit):
            call_read(self.M, f, self.A + make_batch(1, 77, ids=["zz"]))   # one id in the input but not in the file
        for case, bad_scores in (("range", self.sA[:-1] + [1.5]), ("nan", self.sA[:-1] + [float("nan")])):
            g = self.dir / f"hp_{case}.tsv"
            write_file(self.M, g, self.A, bad_scores)
            with self.assertRaises(SystemExit, msg=case):
                call_read(self.M, g, self.A)
        g = self.dir / "hp_dupid.tsv"
        write_file(self.M, g, self.A + [self.A[0]], self.sA + [self.sA[0]])
        with self.assertRaises(SystemExit):
            call_read(self.M, g, self.A)


class WriterAndEquivalence(unittest.TestCase):
    def test_writer_first_four_columns_are_bit_identical_to_baseline_format(self):
        N = L.load("next")
        HP = N["score_hemopi2"]
        self.assertTrue(hasattr(HP, "write_scores"))
        with tempfile.TemporaryDirectory() as t:
            for case in range(25):
                rows = make_batch(random.Random(case).randint(1, 60), seed=4000 + case)
                scores = make_scores(len(rows), seed=case)
                fb, fn = Path(t) / f"b{case}.tsv", Path(t) / f"n{case}.tsv"
                baseline_format_file(fb, rows, scores)
                HP.write_scores(fn, [(r["id"], r["sequence"], s) for r, s in zip(rows, scores)])
                lb = fb.read_bytes().decode().split("\n")
                ln = fn.read_bytes().decode().split("\n")
                self.assertEqual(len(lb), len(ln))
                self.assertEqual(ln[0].split("\t")[-1], "sequence")
                for a, b, r in zip(lb[1:], ln[1:], rows):
                    if not a:
                        continue
                    self.assertEqual(b, a + "\t" + r["sequence"])
                self.assertEqual(lb[0] + "\tsequence", ln[0])

    def test_reader_results_are_identical_to_baseline_on_valid_batches(self):
        B, N = L.load("baseline"), L.load("next")
        with tempfile.TemporaryDirectory() as t:
            for case in range(40):
                rows = make_batch(random.Random(case).randint(1, 80), seed=5000 + case)
                scores = make_scores(len(rows), seed=case + 1)
                fb, fn = Path(t) / f"b{case}.tsv", Path(t) / f"n{case}.tsv"
                baseline_format_file(fb, rows, scores)
                write_file(N, fn, rows, scores)
                gb = B["score_both"].read_hemopi2(str(fb), {r["id"] for r in rows})
                gn = N["score_both"].read_hemopi2(str(fn), {r["id"]: r["sequence"] for r in rows})
                self.assertEqual(list(gb.items()), list(gn.items()), case)       # same ids in the same order, bitwise the same floats
                self.assertTrue(all(math.isfinite(v) for v in gn.values()))


if __name__ == "__main__":
    unittest.main()
