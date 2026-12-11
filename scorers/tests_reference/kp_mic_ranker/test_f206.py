"""F-206: the CLI must reject duplicate TSV column names and duplicate ids (including a blank id whose
default query_<row> collides with a handwritten id).

Run (numpy only):
    python -B tests/mic/test_f206.py                           # fixed copy: all must pass
    set MIC_VARIANT=base && python -B tests/mic/test_f206.py   # baseline: the Repro tests must FAIL
"""
import csv
import io
import json
import sys
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _support as S  # noqa: E402

SEQS = S.fictional_sequences(6, seed=31)


def tsv(name, header, rows):
    return S.write_tsv(Path(S._TMP) / name, header, rows)


def call_inputs(cli, path):
    return cli.inputs(Namespace(sequence=None, form=None, input=path))


class Repro(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = S.build_pack(S.VARIANT)
        cls.cli = S.load_cli(cls.pack)

    def test_duplicate_explicit_id_rejected(self):
        p = tsv("dup_id.tsv", ["id", "seq", "form"], [("A", SEQS[0], "free"), ("B", SEQS[1], "AMD"), ("A", SEQS[2], "free")])
        with self.assertRaises(ValueError) as ctx:
            call_inputs(self.cli, p)
        self.assertIn("Duplicate id", str(ctx.exception))
        self.assertIn("A", str(ctx.exception))

    def test_default_id_colliding_with_explicit_id_rejected(self):
        p = tsv("dup_default.tsv", ["id", "seq", "form"], [("query_2", SEQS[0], "free"), ("", SEQS[1], "AMD")])
        with self.assertRaises(ValueError):
            call_inputs(self.cli, p)
        p = tsv("dup_default2.tsv", ["id", "seq", "form"], [("", SEQS[0], "free"), ("query_1", SEQS[1], "AMD")])
        with self.assertRaises(ValueError):
            call_inputs(self.cli, p)

    def test_duplicate_header_rejected(self):
        for header in (["id", "seq", "form", "seq"], ["id", "seq", "form", "id"], ["seq", "form", "form"]):
            rows = [tuple(("x" + str(i) if h == "id" else SEQS[i] if h == "seq" else "free") for h in header)
                    for i in range(2)]
            p = tsv("dup_header.tsv", header, rows)
            with self.assertRaises(ValueError, msg=header) as ctx:
                call_inputs(self.cli, p)
            self.assertIn("duplicate column", str(ctx.exception))

    def test_duplicate_header_message_names_only_the_columns_that_matter(self):
        p = tsv("dup_header_named.tsv", ["id", "seq", "form", "seq", "note", "note", "", ""],
                [("a", SEQS[0], "free", SEQS[1], "n", "n", "", "")])
        with self.assertRaises(ValueError) as ctx:
            call_inputs(self.cli, p)
        self.assertIn("duplicate column names: seq", str(ctx.exception))
        self.assertNotIn("note", str(ctx.exception))

    @S.needs_light
    def test_cli_exits_without_output_on_duplicates(self):
        p = tsv("cli_dup.tsv", ["id", "seq", "form"], [("A", SEQS[0], "free"), ("A", SEQS[1], "AMD")])
        res = S.run_cli(self.pack, ["--mode", "light", "--input", p])
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(res.stdout, "")
        self.assertIn("Duplicate id", res.stderr)


class Regression(unittest.TestCase):
    """Valid inputs: parsed rows (and CLI rows) identical between baseline and fixed."""

    @classmethod
    def setUpClass(cls):
        cls.base, cls.fixed = S.build_pack("base"), S.build_pack("fixed")
        cls.cb, cls.cf = S.load_cli(cls.base), S.load_cli(cls.fixed)

    def test_valid_tables_parse_identically(self):
        tables = {
            "all_ids": (["id", "seq", "form"], [(f"pep{i}", s, ("free", "AMD")[i % 2]) for i, s in enumerate(SEQS)]),
            "no_id_column": (["seq", "form"], [(s, "free") for s in SEQS]),
            "blank_ids": (["id", "seq", "form"], [("", s, "AMD") for s in SEQS]),
            "mixed_blank": (["id", "seq", "form"], [("a", SEQS[0], "free"), ("", SEQS[1], "free"), ("query_9", SEQS[2], "AMD")]),
            "repeated_sequence": (["id", "seq", "form"], [("x", SEQS[0], "free"), ("y", SEQS[0], "AMD")]),
            "extra_columns": (["note", "id", "seq", "form", "z"], [("n", "k1", SEQS[0], "free", "q"), ("n", "k2", SEQS[1], "AMD", "q")]),
        }
        for name, (header, rows) in tables.items():
            p = tsv(name + ".tsv", header, rows)
            self.assertEqual(call_inputs(self.cb, p), call_inputs(self.cf, p), name)
        p = tsv("blank_ids2.tsv", ["id", "seq", "form"], [("", s, "AMD") for s in SEQS])
        self.assertEqual([r[0] for r in call_inputs(self.cf, p)], [f"query_{i}" for i in range(1, len(SEQS) + 1)])

    def test_harmless_duplicate_headers_accepted_like_baseline(self):
        """Duplicates among columns the parser never reads (blank trailing header cells, a repeated note column)
        do not change the parsed rows; the baseline accepted them and so must the fixed copy."""
        rows3 = [(SEQS[0], "free"), (SEQS[1], "AMD")]
        tables = {
            "two_blank_trailing": (["id", "seq", "form", "", ""], [(f"k{i}", q, f, "", "") for i, (q, f) in enumerate(rows3)]),
            "three_blank_trailing": (["id", "seq", "form", "", "", ""], [(f"k{i}", q, f, "", "", "") for i, (q, f) in enumerate(rows3)]),
            "repeated_note": (["id", "seq", "form", "note", "note"], [(f"k{i}", q, f, "a", "b") for i, (q, f) in enumerate(rows3)]),
            "note_around": (["note", "id", "seq", "form", "note"], [("a", f"k{i}", q, f, "b") for i, (q, f) in enumerate(rows3)]),
            "blank_in_the_middle": (["id", "", "seq", "form", ""], [(f"k{i}", "x", q, f, "y") for i, (q, f) in enumerate(rows3)]),
            "no_id_two_notes": (["seq", "form", "note", "note"], [(q, f, "a", "b") for q, f in rows3]),
        }
        for name, (header, rows) in tables.items():
            p = tsv("harmless_" + name + ".tsv", header, rows)
            old, new = call_inputs(self.cb, p), call_inputs(self.cf, p)
            self.assertEqual(old, new, name)
            self.assertEqual([(q, f) for _, q, f in new], rows3, name)

    @S.needs_light
    def test_cli_light_accepts_harmless_duplicate_headers(self):
        rows = [(f"k{i}", q, ("free", "AMD")[i % 2], "", "") for i, q in enumerate(SEQS[:3])]
        p = tsv("cli_blank_dups.tsv", ["id", "seq", "form", "", ""], rows)
        old = S.run_cli(self.base, ["--mode", "light", "--input", p], expect=0).stdout.split("\n")
        new = S.run_cli(self.fixed, ["--mode", "light", "--input", p], expect=0).stdout.split("\n")
        self.assertEqual(len(old), len(new))
        for o, n in zip(old, new):
            if o:
                self.assertEqual(o, "	".join(n.split("	")[:len(o.split("	"))]))

    def test_single_sequence_path_unchanged(self):
        ns = Namespace(sequence=SEQS[0], form="free", input=None)
        self.assertEqual(self.cb.inputs(ns), self.cf.inputs(ns))

    @S.needs_light
    def test_cli_light_rows_identical_for_valid_input(self):
        p = tsv("cli_ok.tsv", ["id", "seq", "form"], [(f"pep{i}", s, ("free", "AMD")[i % 2]) for i, s in enumerate(SEQS)])
        old = S.run_cli(self.base, ["--mode", "light", "--input", p], expect=0).stdout.split("\n")
        new = S.run_cli(self.fixed, ["--mode", "light", "--input", p], expect=0).stdout.split("\n")
        self.assertEqual(len(old), len(new))
        for o, n in zip(old, new):                      # the fixed tree appends the F-203 columns: compare the original 11
            if o:
                self.assertEqual(o, "	".join(n.split("	")[:len(o.split("	"))]))


class AcceptanceExampleLayouts(unittest.TestCase):
    """checks/verify_predictor.py runs the CLI on checks/example_peptides.tsv (3 rows: rows 0 and 1 share a
    sequence and differ in form; row 2 carries a pi_extreme flag). That file is not part of this working copy and
    its id column was never inspected [not verified]. These tests show with a FICTIONAL 3-row table of the same
    shape which id layouts the fixed CLI accepts, and pin the one layout it refuses (same id on both forms)."""

    EXTREME = "KRKRKRKRKRKRKRK"                         # fictional low-complexity peptide -> pi_extreme flag
    ROWS = [(SEQS[0], "free"), (SEQS[0], "AMD"), (EXTREME, "free")]

    @classmethod
    def setUpClass(cls):
        cls.fixed = S.build_pack("fixed")
        cls.cf = S.load_cli(cls.fixed)

    def example(self, name, ids):
        header = ["seq", "form"] if ids is None else ["id", "seq", "form"]
        rows = [(q, f) if ids is None else (ids[i], q, f) for i, (q, f) in enumerate(self.ROWS)]
        return tsv("example_" + name + ".tsv", header, rows)

    def assert_acceptance_shape(self, rows):
        """The structural assertions of verify_predictor.py that do not depend on the real score values."""
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0]["seq"] == rows[1]["seq"] and rows[0]["form"] != rows[1]["form"])
        self.assertTrue(any(f["code"] == "pi_extreme" for f in json.loads(rows[2]["synth_flags"])))

    @S.needs_light
    def test_example_layouts_that_satisfy_the_acceptance_check(self):
        layouts = {"no_id_column": None, "blank_ids": ["", "", ""], "distinct_ids": ["ex_free", "ex_AMD", "ex_extreme"],
                   "id_per_peptide_and_form": ["ex1_free", "ex1_AMD", "ex2"]}
        for name, ids in layouts.items():
            p = self.example(name, ids)
            self.assertEqual(len(call_inputs(self.cf, p)), 3, name)
            res = S.run_cli(self.fixed, ["--mode", "light", "--input", p], expect=0)
            self.assert_acceptance_shape(list(csv.DictReader(io.StringIO(res.stdout), delimiter=chr(9))))      # as verify_predictor.as_rows

    def test_same_id_on_both_forms_is_refused_documented_decision(self):
        """If the shipped example gave the two same-sequence rows ONE id, the fixed CLI would refuse it and
        checks/verify_predictor.py would fail on the assembled pack. Decision recorded in notes/mic.md."""
        p = self.example("same_id", ["ex1", "ex1", "ex2"])
        with self.assertRaises(ValueError) as ctx:
            call_inputs(self.cf, p)
        self.assertIn("Duplicate id", str(ctx.exception))
        self.assertIn("ex1", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
