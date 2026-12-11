"""F-303: h3_common.read_input
  (a) a table row with FEWER cells than the header must raise ValueError (the docstring promises it; the baseline pads with "" and silently turns a missing c_term into 'unknown');
  (b) a valid quoted CSV (a quoted field that contains the delimiter) must parse;
  (c) a FASTA whose first line is a ';' comment must be read as FASTA, not handed to the table parser.
Fictional fixtures only (fixed seed); numpy/stdlib only (h3_common imports nothing else).
H3_VARIANT=baseline -> the repro tests must FAIL;  H3_VARIANT=next (default) -> everything passes.
The Equivalence class loads both variants and requires IDENTICAL results (list of dicts) on valid inputs, and identical error messages on invalid inputs outside the three changed categories.
"""
import contextlib
import csv
import io
import random
import tempfile
import unittest
from pathlib import Path

import h3pack_loader as L

AA = "ACDEFGHIKLMNPQRSTVWY"


def peptides(n, seed, lo=6, hi=40):
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        s = "".join(rng.choice(AA) for _ in range(rng.randint(lo, hi)))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


NOTES_BALANCED = ["x", "", "n/a", "peptide 7", '5" long', 'say "hi"', '"closed"', '""', 'a"b"c']
NOTES_UNCLOSED = ['"oops', '"', '"5 inch', '"x y', '"""']


def random_table(rng, case, notes, force_note=False, quote_all=None):
    """Fictional table: returns (raw bytes, number of peptides, text). quote_all=None: random; True/False: fixed. In quote_all mode every cell is written as properly escaped CSV."""
    n = rng.randint(1, 30)
    seqs = peptides(n, 7000 + case)
    ids = [f"id{case}_{i}" for i in range(n)]
    delim = rng.choice(["\t", ","])
    syn =["amide", "amidated", "NH2", "free", "acid", "COOH", "", "unknown", "NA", "?"]
    cols = ["id", "sequence"]
    with_ct = rng.random() < 0.7
    extra = rng.random() < 0.4 or force_note
    if with_ct:
        cols.append(rng.choice(["c_term", "cterm", "C-term", "c term", "C_Terminus"]))
    if extra:
        cols.insert(rng.randint(0, len(cols)), "note")
    rng.shuffle(cols)
    header = [rng.choice([c, c.upper(), c.capitalize()]) if c in ("id", "sequence") else c for c in cols]
    quote_all = (rng.random() < 0.3) if quote_all is None else quote_all
    q = (lambda x: '"' + x.replace('"', '""') + '"') if quote_all else (lambda x: x)
    lines = [delim.join(q(h) for h in header)]
    for i in range(n):
        cells = []
        for c in cols:
            if c == "id":
                cells.append(ids[i])
            elif c == "sequence":
                cells.append(seqs[i])
            elif c == "note":
                cells.append(rng.choice(notes))
            else:
                cells.append(rng.choice(syn))
        lines.append(delim.join(q(x) for x in cells))
    eol = rng.choice(["\n", "\r\n", "\r"])
    text = eol.join(lines) + rng.choice(["", eol, eol + eol, eol + "  " + eol])
    raw = text.encode("utf-8")
    if rng.random() < 0.3:
        raw = b"\xef\xbb\xbf" + raw
    return raw, n, text


class Files:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.n = 0

    def write(self, text, encoding="utf-8", raw=None):
        self.n += 1
        p = Path(self.tmp.name) / f"in{self.n}.txt"
        p.write_bytes(raw if raw is not None else text.encode(encoding))
        return str(p)

    def close(self):
        self.tmp.cleanup()


def read(mod, path):
    """(result, error message) without the stderr note."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        try:
            return mod.read_input(path), None
        except ValueError as e:
            return None, str(e)


class ReadInput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.C = L.under_test()["h3_common"]

    def setUp(self):
        self.f = Files()

    def tearDown(self):
        self.f.close()

    # ---------- (a) short rows ----------
    def test_short_row_tsv_raises(self):
        p = self.f.write("id\tsequence\tc_term\np1\tACDEFGHIKL\tamide\np2\tACDEFGHIKM\n")
        res, err = read(self.C, p)
        self.assertIsNone(res, f"short row accepted: {res}")
        self.assertIn("row 3", err)

    def test_short_row_csv_raises(self):
        p = self.f.write("id,sequence,c_term\np1,ACDEFGHIKL\n")
        res, err = read(self.C, p)
        self.assertIsNone(res, f"short row accepted: {res}")

    def test_short_row_missing_only_unused_column_raises(self):
        """The docstring says: a different number of cells than the header is an error (also for an unused column)."""
        p = self.f.write("id\tsequence\tnote\np1\tACDEFGHIKL\n")
        res, err = read(self.C, p)
        self.assertIsNone(res)

    def test_row_with_more_cells_still_raises_with_the_old_message(self):
        p = self.f.write("id\tsequence\np1\tACDEFGHIKL\textra\n")
        res, err = read(self.C, p)
        self.assertIsNone(res)
        self.assertEqual(err, "table row 2 has more cells than the header (3 > 2)")

    # ---------- (b) quoted CSV ----------
    def test_quoted_field_with_comma_in_an_unused_column(self):
        p = self.f.write('id,sequence,note\np1,ACDEFGHIKL,"a,b"\n')
        res, err = read(self.C, p)
        self.assertEqual(err, None)
        self.assertEqual(res, [{"id": "p1", "sequence": "ACDEFGHIKL", "c_term": "unknown"}])

    def test_quoted_id_with_comma_and_escaped_quote_in_note(self):
        p = self.f.write('id,sequence,c_term,note\n"p,1",ACDEFGHIKL,amide,"say ""hi"", ok"\np2,"ACDEFGHIKM",free,x\n')
        res, err = read(self.C, p)
        self.assertEqual(err, None)
        self.assertEqual(res, [{"id": "p,1", "sequence": "ACDEFGHIKL", "c_term": "amide"}, {"id": "p2", "sequence": "ACDEFGHIKM", "c_term": "free"}])

    # ---------- (d) round 2 (verifier finding): an unclosed quote must never swallow the following rows silently ----------
    SEQS5 = ["ACDEFGHIKL", "ACDEFGHIKM", "ACDEFGHIKN", "ACDEFGHIKP", "ACDEFGHIKQ"]

    def five_rows(self, header, bad_cell, bad_row=1, delim="\t", bad_col=None):
        """header = list of column names (one of them 'id', 'sequence'); the cell of column bad_col (default: the last) of data row bad_row is bad_cell, every other unused cell is 'x'."""
        bad_col = len(header) - 1 if bad_col is None else bad_col
        lines = [delim.join(header)]
        for i, s in enumerate(self.SEQS5):
            cells = []
            for j, h in enumerate(header):
                cells.append(f"p{i}" if h == "id" else s if h == "sequence" else "amide" if h == "c_term" else "x")
            if i == bad_row:
                cells[bad_col] = bad_cell
            lines.append(delim.join(cells))
        return self.f.write("\n".join(lines) + "\n")

    def assert_loud_not_short(self, p, row):
        res, err = read(self.C, p)
        self.assertIsNone(res, f"rows were lost silently: {[r['id'] for r in res or []]} of 5")
        self.assertIn("quoted field runs over several lines", err)
        self.assertIn(f"table row {row}", err)
        self.assertNotIn("\n", err)

    def test_unbalanced_quote_in_last_unused_column_does_not_drop_rows_tsv(self):
        """The verifier's table: header id/sequence/comment, 5 rows, the comment of p1 is '\"oops'. Baseline: all 5 read; the first-round version: only p0 and p1, no error."""
        self.assert_loud_not_short(self.five_rows(["id", "sequence", "comment"], '"oops'), row=3)

    def test_unbalanced_quote_in_last_unused_column_does_not_drop_rows_csv(self):
        self.assert_loud_not_short(self.five_rows(["id", "sequence", "comment"], '"5 inch', delim=","), row=3)

    def test_unbalanced_quote_in_a_middle_unused_column_raises(self):
        self.assert_loud_not_short(self.five_rows(["id", "note", "sequence", "c_term"], '"oops', bad_row=2, bad_col=1), row=4)

    def test_two_stray_quotes_that_pair_up_across_rows_raise(self):
        """The worst case for the first-round version: a stray quote in a MIDDLE column of row p1 and another one in a middle column of row p3 pair up, the cell count of the merged record is right
        again, and rows p2 and p3 vanish with no error. Baseline: all 5 rows are read."""
        header = ["id", "note", "sequence", "c_term"]
        lines = ["\t".join(header)]
        for i, s in enumerate(self.SEQS5):
            note = '"a' if i == 1 else 'b"' if i == 3 else "x"
            lines.append("\t".join([f"p{i}", note, s, "amide"]))
        p = self.f.write("\n".join(lines) + "\n")
        res, err = read(self.C, p)
        self.assertIsNone(res, f"rows were lost silently: {[r['id'] for r in res or []]} of 5")
        self.assertIn("quoted field runs over several lines", err)
        self.assertIn("table row 3", err)

    def test_unbalanced_quote_in_the_id_column_raises(self):
        self.assert_loud_not_short(self.five_rows(["id", "sequence", "c_term"], '"p1', bad_row=0, bad_col=0), row=2)

    def test_unbalanced_quote_in_the_header_raises(self):
        p = self.f.write('id\tsequence\t"note\np0\tACDEFGHIKL\tx\np1\tACDEFGHIKM\tx\n')
        res, err = read(self.C, p)
        self.assertIsNone(res)
        self.assertIn("table row 1", err)

    def test_quoted_cell_with_a_line_break_is_rejected_with_a_clear_message(self):
        """A well-formed quoted cell that contains a line break is NOT readable (the first-round change note claimed it was; that was wrong and is withdrawn)."""
        p = self.f.write('id,sequence,note\np1,ACDEFGHIKL,"line one\nline two"\np2,ACDEFGHIKM,x\n')
        res, err = read(self.C, p)
        self.assertIsNone(res)
        self.assertIn("quoted field runs over several lines", err)
        self.assertIn("table row 2", err)

    def test_unbalanced_quote_on_the_last_line_of_the_file_changes_nothing(self):
        """No later line can be swallowed: the file is read as in the baseline (the stray quote is in an unused column)."""
        p = self.five_rows(["id", "sequence", "comment"], '"oops', bad_row=4)
        res, err = read(self.C, p)
        self.assertEqual(err, None)
        self.assertEqual([r["id"] for r in res], ["p0", "p1", "p2", "p3", "p4"])

    def test_known_residual_closed_quote_followed_by_text_is_read_without_the_quotes(self):
        """KNOWN RESIDUAL, pinned on purpose (see the h3 pack's decision notes, 'Decisions for the project owner'): a cell like "p1"x (a closing quote followed by more text) is read by the csv module as p1x;
        the baseline rejected such an id (quote inside the id). Closing this needs csv strict mode, which also rejects an unclosed quote on the very last line and loses the row number in the message;
        that is a design choice for the project owner. If it is changed, change this test with it."""
        res, err = read(self.C, self.f.write('id\tsequence\n"p1"x\tACDEFGHIKL\n'))
        self.assertEqual(err, None)
        self.assertEqual(res, [{"id": "p1x", "sequence": "ACDEFGHIKL", "c_term": "unknown"}])

    def test_quote_inside_a_cell_or_a_closed_quoted_cell_is_still_fine(self):
        for note in ('5" long', 'say "hi"', '"closed"', '""', '"a,b"'):
            res, err = read(self.C, self.five_rows(["id", "sequence", "comment"], note, delim=","))
            self.assertEqual(err, None, note)
            self.assertEqual(len(res), 5, note)

    # ---------- (c) FASTA with leading ';' comment ----------
    def test_fasta_starting_with_semicolon_comment(self):
        p = self.f.write(";generated by a tool\n;second comment\n>p1 some text\nACDEFG\nHIKL\n>p2\nACDEFGHIKM\n")
        res, err = read(self.C, p)
        self.assertEqual(err, None)
        self.assertEqual(res, [{"id": "p1", "sequence": "ACDEFGHIKL", "c_term": "unknown"}, {"id": "p2", "sequence": "ACDEFGHIKM", "c_term": "unknown"}])

    # ---------- controls (already true in the baseline) ----------
    def test_controls(self):
        p = self.f.write("id\tsequence\tc_term\np1\tACDEFGHIKL\tNH2\np2\tACDEFGHIKM\t\np3\tACDEFGHIKN\tfree\n")
        res, err = read(self.C, p)
        self.assertEqual([r["c_term"] for r in res], ["amide", "unknown", "free"])      # a present-but-blank last cell is fine
        self.assertEqual(read(self.C, self.f.write(""))[1], "the input file is empty")
        self.assertIn("header only", read(self.C, self.f.write("id\tsequence\n"))[1])
        self.assertIn("needs a header", read(self.C, self.f.write(";only a comment\n"))[1])


class Equivalence(unittest.TestCase):
    """Valid inputs: identical results. Invalid inputs outside the three fixed categories: identical error messages."""

    @classmethod
    def setUpClass(cls):
        cls.B, cls.N = L.load("baseline")["h3_common"], L.load("next")["h3_common"]

    def setUp(self):
        self.f = Files()

    def tearDown(self):
        self.f.close()

    def same(self, text=None, raw=None):
        p = self.f.write(text or "", raw=raw)
        rb, eb = read(self.B, p)
        rn, en = read(self.N, p)
        self.assertEqual((rb, eb), (rn, en), text)
        return rb, eb

    def test_package_examples(self):
        for n in ("example_input.tsv", "example_input.fasta"):
            rb, _ = read(self.B, str(L.PKG["baseline"] / n))
            rn, _ = read(self.N, str(L.PKG["next"] / n))
            self.assertEqual(rb, rn)
            self.assertEqual(len(rn), 12)

    def test_random_valid_tables(self):
        """150 random valid tables (varied delimiter / column order / header case / c_term spelling / quoting / EOL / BOM). Round 2: the unused 'note' column now also carries quote-bearing
        values (a quote inside a cell, a closed quoted cell, an empty quoted cell); with quote_all the cells are written as properly escaped CSV. Results must be IDENTICAL."""
        rng = random.Random(3031)
        for case in range(150):
            raw, n, text = random_table(rng, case, NOTES_BALANCED)
            rb, eb = self.same(raw=raw)
            self.assertIsNone(eb, f"case {case}: {text!r}")
            self.assertEqual(len(rb), n)

    def test_random_tables_with_unclosed_quotes_never_lose_rows(self):
        """Round 2 (verifier finding). 300 random tables whose unused 'note' column sometimes holds an UNCLOSED quote (e.g. '"oops').
        Allowed outcomes for the new version: identical to the baseline, or a loud ValueError. NEVER a different (shorter) list. Oracle for the loud case, computed with the csv module alone:
        a record that spans several lines <=> the new version raises 'quoted field runs over several lines' (and the baseline had read the file)."""
        rng = random.Random(3033)
        stats = {"same": 0, "raised_several_lines": 0, "raised_other": 0}
        for case in range(300):
            raw, n, text = random_table(rng, case, NOTES_BALANCED * 6 + NOTES_UNCLOSED, force_note=True, quote_all=False)
            p = self.f.write("", raw=raw)
            rb, eb = read(self.B, p)
            rn, en = read(self.N, p)
            lines = [ln for ln in raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
            delim = "\t" if "\t" in lines[0] else ","
            spans = len(list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delim))) != len(lines)
            ctx = f"case {case}: {text!r}\nbaseline: {eb}\nnext: {en}"
            self.assertIsNone(eb, ctx)                          # every one of these tables is read by the baseline (QUOTE_NONE)
            self.assertEqual(len(rb), n, ctx)
            if spans:
                self.assertIsNone(rn, ctx)
                self.assertIn("quoted field runs over several lines", en, ctx)
                stats["raised_several_lines"] += 1
            elif en is not None:
                self.assertIn("fewer cells", en, ctx)           # an unclosed quote in a middle column on the LAST line swallows the rest of that line
                stats["raised_other"] += 1
            else:
                self.assertEqual(rn, rb, ctx)                   # bit-identical
                stats["same"] += 1
        self.assertGreater(stats["raised_several_lines"], 40, stats)    # the generator really exercises the case
        self.assertGreater(stats["same"], 40, stats)

    def test_random_valid_fasta(self):
        rng = random.Random(3032)
        for case in range(100):
            n = rng.randint(1, 20)
            seqs = peptides(n, 8000 + case)
            out = []
            for i, s in enumerate(seqs):
                out.append(f">id{case}_{i}" + rng.choice(["", " description here", "\tx"]))
                if rng.random() < 0.3:
                    out.append(";comment between records")
                k = rng.choice([len(s), 7, 10, 60])
                out += [s[j:j + k] for j in range(0, len(s), k)]
            eol = rng.choice(["\n", "\r\n"])
            rb, eb = self.same(eol.join(out) + eol)
            self.assertIsNone(eb)
            self.assertEqual([r["sequence"] for r in rb], seqs)

    def test_invalid_inputs_outside_the_three_changes_have_identical_errors(self):
        good = "id\tsequence\tc_term\n"
        cases = [
            "", "\n\n", "id\tsequence\n", "id\tsequence\tc_term\n",                                  # empty / header only
            "name\tseq\np1\tACDEFGHIKL\n",                                                          # no id/sequence columns
            "id\tsequence\tid\np1\tACDEFGHIKL\tx\n",                                                 # duplicate header names
            "id\tsequence\tc_term\tcterm\np1\tACDEFGHIKL\tfree\tfree\n",                              # two c_term columns
            good + "p1\tACDEFGHIKL\tmaybe\n",                                                       # bad c_term
            good + "p1\tACDEFGHIKL\tfree\np1\tACDEFGHIKM\tfree\n",                                   # duplicate id
            good + "\tACDEFGHIKL\tfree\n",                                                          # empty id
            good + "p1\t\tfree\n",                                                                  # empty sequence cell
            good + "p1\tACDEFGHIKL EF\tfree\n",                                                     # whitespace in sequence
            good + "p1\tacdefghikl\tfree\n",                                                        # lowercase
            good + "p1\tACDEFGHIKX\tfree\n",                                                        # non-standard residue
            good + "p1\tACDEF\tfree\np2\tACDE\tfree\n",                                             # too short
            good + "p1\t" + "A" * 41 + "\tfree\n",                                                  # too long
            good + "p1\tACDEFGHIKL\tfree\textra\n",                                                 # more cells than header
            ">p1\nACDEFGHIKL\n>p1\nACDEFGHIKM\n",                                                   # FASTA duplicate id
            ">p1\nACDE FGHIKL\n",                                                                   # FASTA whitespace
            ">\nACDEFGHIKL\n",                                                                      # FASTA empty id
            ">p1\n",                                                                                # FASTA without sequence
        ]
        for text in cases:
            rb, eb = self.same(text)
            self.assertTrue(eb is not None or rb, text)
        self.same(raw=b"\xff\xfe\x00bad")                                                           # not UTF-8


if __name__ == "__main__":
    unittest.main()
