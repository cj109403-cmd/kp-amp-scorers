"""F-301: score_both.compare() must not report a pass when the expected/actual table has NaN/Inf, a different sequence, or NA on one side only.
Fictional fixtures only (fixed seed). numpy only; score_both is imported without any stub module.
H3_VARIANT=baseline  -> the repro tests must FAIL;  H3_VARIANT=next (default) -> everything passes.
"""
import contextlib
import io
import math
import random
import tempfile
import unittest
from pathlib import Path

import h3pack_loader as L

AA = "ACDEFGHIKLMNPQRSTVWY"
NA = "NA"


def make_rows(n=12, seed=301):
    """Fictional output rows exactly as score_both.main builds them (all values are strings)."""
    rng = random.Random(seed)
    rows, seen = [], set()
    while len(rows) < n:
        s = "".join(rng.choice(AA) for _ in range(rng.randint(8, 25)))
        if s in seen:
            continue
        seen.add(s)
        i = len(rows)
        rows.append({"id": f"fx{i:03d}", "sequence": s, "length": str(len(s)), "c_term_used": rng.choice(["amide", "free", "unknown"]),
                     "esmc_head_score": format(rng.uniform(-6, 2), ".6f"), "hemopi2_score": format(rng.randint(0, 200) / 200, ".6f"),
                     "esmc_rank_pct": format(rng.uniform(0.08, 1), ".4f"), "hemopi2_rank_pct": format(rng.uniform(0.08, 1), ".4f"),
                     "note": "" if 10 <= len(s) <= 20 else f"length {len(s)} outside the 10-20 aa training range of the ESM-C head"})
    return rows


def copy_rows(rows):
    return [dict(r) for r in rows]


def as_exp(rows):
    return {r["id"]: dict(r) for r in rows}


def run_compare(mod, out_rows, exp, tol_e=1e-3, tol_h=0.0051, tol_r=0.1):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = mod.compare(out_rows, exp, tol_e, tol_h, tol_r)
    return res, buf.getvalue()


class Compare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.SB = L.under_test()["score_both"]

    def setUp(self):
        self.rows = make_rows()

    # ---------- the reported defects (must be False; baseline returns True for all but the control) ----------
    def test_nan_in_actual_row2_is_not_a_pass(self):
        out = copy_rows(self.rows)
        out[1]["esmc_head_score"] = "nan"
        res, txt = run_compare(self.SB, out, as_exp(self.rows))
        self.assertFalse(res, txt)

    def test_nan_in_expected_row2_is_not_a_pass(self):
        exp = as_exp(self.rows)
        exp[self.rows[1]["id"]]["hemopi2_score"] = "nan"
        res, txt = run_compare(self.SB, copy_rows(self.rows), exp)
        self.assertFalse(res, txt)

    def test_nan_on_both_sides_is_not_a_pass(self):
        out = copy_rows(self.rows)
        exp = as_exp(self.rows)
        out[3]["esmc_rank_pct"] = "nan"
        exp[self.rows[3]["id"]]["esmc_rank_pct"] = "nan"
        res, txt = run_compare(self.SB, out, exp)
        self.assertFalse(res, txt)

    def test_inf_on_both_sides_is_not_a_pass(self):
        out = copy_rows(self.rows)
        exp = as_exp(self.rows)
        out[2]["esmc_head_score"] = "inf"
        exp[self.rows[2]["id"]]["esmc_head_score"] = "inf"
        res, txt = run_compare(self.SB, out, exp)
        self.assertFalse(res, txt)

    def test_nan_in_first_row_control(self):
        """Control (already worked in the baseline): NaN in the first row fails."""
        out = copy_rows(self.rows)
        out[0]["esmc_head_score"] = "nan"
        res, txt = run_compare(self.SB, out, as_exp(self.rows))
        self.assertFalse(res, txt)

    def test_wrong_sequences_same_length_is_not_a_pass(self):
        out = copy_rows(self.rows)
        for r in out:      # every sequence wrong, length unchanged
            r["sequence"] = r["sequence"][1:] + r["sequence"][0]       # rotation: same length, same composition
        self.assertTrue(all(o["sequence"] != r["sequence"] for o, r in zip(out, self.rows)))
        res, txt = run_compare(self.SB, out, as_exp(self.rows))
        self.assertFalse(res, txt)

    def test_one_wrong_sequence_is_not_a_pass(self):
        out = copy_rows(self.rows)
        s = out[5]["sequence"]
        out[5]["sequence"] = ("A" if s[0] != "A" else "C") + s[1:]
        res, txt = run_compare(self.SB, out, as_exp(self.rows))
        self.assertFalse(res, txt)
        self.assertIn(out[5]["id"], txt)    # reported per id

    def test_na_on_one_side_for_some_rows_is_not_a_pass(self):
        out = copy_rows(self.rows)
        out[4]["esmc_head_score"] = NA      # actual NA, expected has a value, other rows comparable
        res, txt = run_compare(self.SB, out, as_exp(self.rows))
        self.assertFalse(res, txt)
        self.assertIn(out[4]["id"], txt)

    def test_na_in_expected_for_some_rows_is_not_a_pass(self):
        exp = as_exp(self.rows)
        exp[self.rows[6]["id"]]["hemopi2_score"] = NA
        res, txt = run_compare(self.SB, copy_rows(self.rows), exp)
        self.assertFalse(res, txt)
        self.assertIn(self.rows[6]["id"], txt)

    # ---------- behaviour that must be preserved ----------
    def test_identical_passes(self):
        res, txt = run_compare(self.SB, copy_rows(self.rows), as_exp(self.rows))
        self.assertTrue(res, txt)
        self.assertIn("COMPARE OK", txt)
        self.assertNotIn("(partial)", txt)

    def test_within_tolerance_passes_and_beyond_fails(self):
        out = copy_rows(self.rows)
        out[2]["esmc_head_score"] = format(float(out[2]["esmc_head_score"]) + 5e-4, ".6f")
        res, txt = run_compare(self.SB, out, as_exp(self.rows))
        self.assertTrue(res, txt)
        out[2]["esmc_head_score"] = format(float(self.rows[2]["esmc_head_score"]) + 5e-3, ".6f")
        res, txt = run_compare(self.SB, out, as_exp(self.rows))
        self.assertFalse(res, txt)

    def test_skip_one_model_is_still_a_marked_partial_pass(self):
        """--skip-esmc: the two ESM-C columns are NA in the whole output; this stays an explicit partial pass."""
        out = copy_rows(self.rows)
        for r in out:
            r["esmc_head_score"] = NA
            r["esmc_rank_pct"] = NA
        res, txt = run_compare(self.SB, out, as_exp(self.rows))
        self.assertTrue(res, txt)
        self.assertIn("COMPARE OK (partial)", txt)
        self.assertIn("esmc_head_score", txt.split("not compared")[1])

    def test_skip_one_model_with_nan_in_remaining_column_fails(self):
        out = copy_rows(self.rows)
        for r in out:
            r["esmc_head_score"] = NA
            r["esmc_rank_pct"] = NA
        out[7]["hemopi2_score"] = "nan"
        res, txt = run_compare(self.SB, out, as_exp(self.rows))
        self.assertFalse(res, txt)

    def test_id_set_difference_and_other_columns_still_fail(self):
        out = copy_rows(self.rows)[:-1]
        res, _ = run_compare(self.SB, out, as_exp(self.rows))
        self.assertFalse(res)
        out = copy_rows(self.rows)
        out[1]["c_term_used"] = "amide" if out[1]["c_term_used"] != "amide" else "free"
        res, _ = run_compare(self.SB, out, as_exp(self.rows))
        self.assertFalse(res)
        out = copy_rows(self.rows)
        out[2]["note"] = "x"
        res, _ = run_compare(self.SB, out, as_exp(self.rows))
        self.assertFalse(res)

    def test_non_numeric_expected_still_fails(self):
        exp = as_exp(self.rows)
        exp[self.rows[1]["id"]]["esmc_head_score"] = "abc"
        res, txt = run_compare(self.SB, copy_rows(self.rows), exp)
        self.assertFalse(res, txt)
        self.assertIn("not a number", txt)


class ExpectedFile(unittest.TestCase):
    """Round 2 (verifier nit): a SHORT data row in the --compare file made compare() crash with a TypeError (float(None)) AFTER the output and meta files were written.
    main() calls load_expected() before any scoring, so refusing the file there (one line, via sys.exit) means nothing is written."""

    @classmethod
    def setUpClass(cls):
        cls.SB = L.under_test()["score_both"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rows = make_rows()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rows, cut=None, eol="\n", extra_cell_row=None):
        """Write rows as an expected TSV. cut = (row index, number of cells kept) truncates that data row; extra_cell_row = index of a row that gets one extra trailing cell."""
        cols = self.SB.COLS
        lines = ["\t".join(cols)]
        for i, r in enumerate(rows):
            cells = [str(r[c]) for c in cols]
            if cut is not None and i == cut[0]:
                cells = cells[:cut[1]]
            if extra_cell_row == i:
                cells.append("")
            lines.append("\t".join(cells))
        p = Path(self.tmp.name) / "expected.tsv"
        p.write_bytes((eol.join(lines) + eol).encode("utf-8"))
        return str(p)

    def test_short_data_row_is_refused_with_one_line(self):
        for kept in (1, 3, 4, 5, 8):       # 4..8 kept: a numeric cell is missing -> float(None) crash in the baseline; 8 kept: only 'note' missing
            p = self.write(self.rows, cut=(2, kept))
            with self.assertRaises(SystemExit, msg=f"kept {kept} cells: the file was accepted") as cm:
                self.SB.load_expected(p)
            msg = str(cm.exception.code)
            self.assertIn("cannot use the --compare file", msg)
            self.assertIn("fewer cells", msg)
            self.assertIn(self.rows[2]["id"], msg)
            self.assertNotIn("\n", msg)

    def test_baseline_behaviour_this_replaces_short_row_crashes_compare_after_the_run(self):
        """Documents the defect: a file with a short row is accepted by load_expected (baseline) and compare() then raises TypeError. In next load_expected refuses it first, so compare() is never reached."""
        p = self.write(self.rows, cut=(2, 4))
        try:
            exp = self.SB.load_expected(p)
        except SystemExit:
            return                                   # next: refused up front, nothing to crash
        with self.assertRaises(TypeError):           # baseline: accepted, then crashes
            run_compare(self.SB, copy_rows(self.rows), exp)
        self.fail("a short row was accepted by load_expected")

    def test_valid_expected_files_load_identically_to_the_baseline(self):
        B, N = L.load("baseline")["score_both"], L.load("next")["score_both"]
        rng = random.Random(3012)
        for case in range(40):
            rows = make_rows(n=rng.choice([1, 5, 12, 30]), seed=2000 + case)
            for r in rows:
                if rng.random() < 0.3:
                    r["note"] = ""                   # empty last cell, still present
                if case % 4 == 3:
                    r["hemopi2_score"] = NA
                    r["hemopi2_rank_pct"] = NA
            p = self.write(rows, eol=rng.choice(["\n", "\r\n"]))
            if case % 5 == 0:
                Path(p).write_bytes(b"\xef\xbb\xbf" + Path(p).read_bytes() + b"\n\n")     # BOM and trailing blank lines
            self.assertEqual(B.load_expected(p), N.load_expected(p), f"case {case}")

    def test_an_extra_trailing_cell_is_still_accepted_as_before(self):
        """Not part of the nit: extra cells never crashed anything and are not newly rejected (valid-looking files keep working)."""
        B, N = L.load("baseline")["score_both"], L.load("next")["score_both"]
        p = self.write(self.rows, extra_cell_row=1)
        self.assertEqual(B.load_expected(p), N.load_expected(p))


class Equivalence(unittest.TestCase):
    """Normal valid fictional tables: baseline and next give the same verdict; the printed report is the same except for one extra line 'compare sequence: ...'."""

    def test_same_verdict_and_report_on_valid_inputs(self):
        B, N = L.load("baseline")["score_both"], L.load("next")["score_both"]
        rng = random.Random(3011)
        n_cases = 0
        for case in range(60):
            rows = make_rows(n=rng.choice([10, 12, 15, 30]), seed=1000 + case)
            out = copy_rows(rows)
            kind = case % 4
            for r in out:
                if kind == 1:      # small perturbations inside tolerance
                    r["esmc_head_score"] = format(float(r["esmc_head_score"]) + rng.uniform(-9e-4, 9e-4), ".6f")
                    r["hemopi2_score"] = format(float(r["hemopi2_score"]) + rng.choice([0.0, 0.005, -0.005]), ".6f")
                elif kind == 2:    # a clear failure in one numeric column (valid numbers, just different)
                    r["esmc_head_score"] = format(float(r["esmc_head_score"]) + 1.0, ".6f")
                elif kind == 3:    # --skip-hemopi2 style: whole columns NA in the output
                    r["hemopi2_score"] = NA
                    r["hemopi2_rank_pct"] = NA
            tb = run_compare(B, copy_rows(out), as_exp(rows))
            tn = run_compare(N, copy_rows(out), as_exp(rows))
            self.assertEqual(tb[0], tn[0], f"case {case}")
            lb = tb[1].splitlines()
            ln = [x for x in tn[1].splitlines() if not x.startswith("compare sequence:")]
            self.assertEqual(lb, ln, f"case {case}")
            self.assertEqual(len(tn[1].splitlines()) - len(lb), 1, f"case {case}")
            n_cases += 1
        self.assertEqual(n_cases, 60)

    def test_package_example_expected_file_against_itself(self):
        """The pack's own example_expected_output.tsv, compared with itself: pass in both (partial-free)."""
        import csv
        for var in ("baseline", "next"):
            SB = L.load(var)["score_both"]
            p = L.PKG[var] / "example_expected_output.tsv"
            with open(p, encoding="utf-8-sig", newline="") as f:
                recs = list(csv.DictReader(f, delimiter="\t"))
            exp = SB.load_expected(str(p))
            res, txt = run_compare(SB, [dict(r) for r in recs], exp)
            self.assertTrue(res, txt)
            self.assertNotIn("(partial)", txt)

    def test_example_expected_sequences_match_example_inputs(self):
        """The new sequence comparison must not break the pack's own acceptance run: the sequence/id/c_term columns of both expected files equal what read_input gives for the example inputs."""
        import csv
        for var in ("baseline", "next"):
            C = L.load(var)["h3_common"]
            for inp, exp in (("example_input.tsv", "example_expected_output.tsv"), ("example_input.fasta", "example_expected_output_fasta.tsv")):
                rows = C.read_input(str(L.PKG[var] / inp))
                with open(L.PKG[var] / exp, encoding="utf-8-sig", newline="") as f:
                    recs = list(csv.DictReader(f, delimiter="\t"))
                self.assertEqual([(r["id"], r["sequence"], r["c_term"]) for r in rows], [(q["id"], q["sequence"], q["c_term_used"]) for q in recs], (var, inp))


if __name__ == "__main__":
    unittest.main()
