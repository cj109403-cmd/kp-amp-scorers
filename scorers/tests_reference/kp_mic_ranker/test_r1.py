"""R1 refactor guards (numpy only, fictional data only).

The R1 round of mic_predictor_next changes structure, not behaviour. The equivalence proof is the WSL harness in
r1_work/mic (original environment, BASE / REF / NEW). These tests are the Windows-side companion: each refactored helper is
compared with an inline copy of the code it replaced, and the numeric modules R1 touched are compared with the baseline.

Run (numpy only):   python -B -m unittest discover -s tests/mic -p "test_r1.py"
They always build the fixed pack (fixed_pack()) and ignore MIC_VARIANT: the "baseline must still fail" check is carried by the S7 reproduction tests (test_f203 ... test_f210), not by this file.
"""
import hashlib
import io
import json
import random
import sys
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _support as S  # noqa: E402

S.install_stat_stubs()
TAB, LF = chr(9), chr(10)


def fixed_pack():
    return S.build_pack("fixed")


class DuplicateIds(unittest.TestCase):
    """predict_new_peptides.inputs: the duplicate-id message lists the first 5 repeats in detection order."""

    @classmethod
    def setUpClass(cls):
        cls.pack = fixed_pack()
        cls.cli = S.load_cli(cls.pack)

    @staticmethod
    def old_message(labels):
        seen, repeated = set(), []
        for label in labels:
            if label in seen and label not in repeated:
                repeated.append(label)
            seen.add(label)
        return repeated[:5]

    def run_inputs(self, name, labels):
        seq = S.fictional_sequences(1, seed=3)[0]
        path = S.write_tsv(Path(S._TMP) / name, ["id", "seq", "form"], [(label, seq, "free") for label in labels])
        return self.cli.inputs(Namespace(sequence=None, form=None, input=path))

    def test_seven_repeats_in_reverse_order(self):
        labels = ["r%d" % k for k in range(7)] + ["r%d" % (6 - k) for k in range(7)]
        with self.assertRaises(ValueError) as ctx:
            self.run_inputs("rev7.tsv", labels)
        self.assertTrue(str(ctx.exception).endswith("r6, r5, r4, r3, r2"), str(ctx.exception))

    def test_random_id_lists_match_the_old_algorithm(self):
        rng = random.Random(11)
        for case in range(60):
            labels = ["id%d" % rng.randint(0, rng.choice([4, 12, 80])) for _ in range(rng.randint(1, 40))]
            expected = self.old_message(labels)
            if expected:
                with self.assertRaises(ValueError) as ctx:
                    self.run_inputs("rand%d.tsv" % case, labels)
                self.assertTrue(str(ctx.exception).endswith(": " + ", ".join(expected)), (labels, str(ctx.exception)))
            else:
                self.assertEqual([r[0] for r in self.run_inputs("rand%d.tsv" % case, labels)], labels)


class ResultTable(unittest.TestCase):
    """predict_new_peptides.featurize / check_scores / write_table against the code main() used to contain."""

    @classmethod
    def setUpClass(cls):
        cls.pack = fixed_pack()
        cls.cli = S.load_cli(cls.pack)
        cls.pf = S.load_features(cls.pack)
        cls.seqs = S.fictional_sequences(40, seed=5)
        cls.rows = [("p%d" % i, s, ("free", "AMD")[i % 2]) for i, s in enumerate(cls.seqs)]
        cls.rows[3] = ('id with space and "quote", comma', cls.seqs[3], "free")

    def prediction(self, n):
        rng = np.random.default_rng(9)
        pred = {k: rng.normal(size=n) for k in ("rank_score", "threshold_score", "raw_rank_score", "raw_threshold_score")}
        pred["p16"] = rng.uniform(size=n)
        pred["rank_score"][0], pred["threshold_score"][1], pred["p16"][2] = 1e-300, 0.1 + 0.2, 1.0
        pred["raw_rank_score"][3] = 123456789.123456789
        pred["beyond_reference"] = rng.uniform(size=n) > 0.5
        return pred

    @staticmethod
    def old_table(rows, infos, pred, mode, model):
        import csv
        out = io.StringIO(newline="")
        writer = csv.writer(out, delimiter=TAB, lineterminator=LF)
        writer.writerow(("id", "seq", "form", "length", "mode", "model", "relative_rank_score",
                         "threshold_score", "prob_mic_le_16uM", "synth_review", "synth_flags",
                         "raw_rank_score", "raw_threshold_score", "beyond_reference"))
        for i, (label, seq, form) in enumerate(rows):
            flags = infos[i]["flags"]
            writer.writerow((label, seq, form, len(seq), mode, model,
                             *(format(float(pred[k][i]), ".12g") for k in ("rank_score", "threshold_score", "p16")),
                             int(bool(flags)), json.dumps(flags, ensure_ascii=False, separators=(",", ":")),
                             *(format(float(pred[k][i]), ".12g") for k in ("raw_rank_score", "raw_threshold_score")),
                             int(bool(pred["beyond_reference"][i]))))
        return out.getvalue()

    def test_featurize_matches_describe(self):
        phys, infos = self.cli.featurize(self.rows)
        for i, (_, seq, form) in enumerate(self.rows):
            x, qc = self.pf.describe(seq, form)
            self.assertEqual(phys[i].tobytes(), x.tobytes())
            self.assertEqual(infos[i], qc)

    def test_featurize_refuses_a_row_outside_the_window(self):
        rows = self.rows[:3] + [("short", "KKKKK", "free")]
        with self.assertRaises(ValueError) as ctx:
            self.cli.featurize(rows)
        self.assertEqual(str(ctx.exception), "short: supported scoring window is 10–20 aa, received 5")

    def test_write_table_is_byte_identical_to_the_old_main(self):
        _, infos = self.cli.featurize(self.rows)
        pred = self.prediction(len(self.rows))
        buf = io.StringIO(newline="")
        self.cli.write_table(buf, self.rows, infos, pred, "light", "phys28_linear")
        self.assertEqual(buf.getvalue(), self.old_table(self.rows, infos, pred, "light", "phys28_linear"))
        self.assertTrue(buf.getvalue().startswith("id" + TAB + "seq" + TAB + "form"))
        self.assertEqual(tuple(buf.getvalue().split(LF)[0].split(TAB)), self.cli.OUTPUT_COLUMNS)

    def test_check_scores(self):
        n = len(self.rows)
        self.cli.check_scores(self.prediction(n), n)
        for key in self.cli.SCORE_KEYS:
            bad = self.prediction(n)
            bad[key] = bad[key].copy()
            bad[key][2] = np.nan
            with self.assertRaises(ValueError) as ctx:
                self.cli.check_scores(bad, n)
            self.assertEqual(str(ctx.exception), "Invalid score column: " + key)
            short = self.prediction(n)
            short[key] = short[key][:-1]
            with self.assertRaises(ValueError):
                self.cli.check_scores(short, n)
        wide = self.prediction(n)
        wide["p16"][4] = 1.0000001
        with self.assertRaises(ValueError) as ctx:
            self.cli.check_scores(wide, n)
        self.assertEqual(str(ctx.exception), "Invalid probability from threshold model")


class ReplayHelpers(unittest.TestCase):
    """replay_check.check_hash / in_window / budget_ties and the refit_fivefold use of them."""

    @classmethod
    def setUpClass(cls):
        cls.pack = fixed_pack()
        cls.rc = S.load_module(cls.pack / "code" / "replay_check.py", "rc_r1")

    def test_check_hash_matches_a_chunked_sha256(self):
        rng = np.random.default_rng(2)
        for name, size in (("empty", 0), ("one", 1), ("chunk", 1 << 20), ("chunk_plus", (1 << 20) + 1), ("big", 3 * (1 << 20) + 17)):
            path = Path(S._TMP) / ("hash_%s.bin" % name)
            path.write_bytes(rng.integers(0, 256, size, dtype=np.uint8).tobytes())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.rc.check_hash(path, digest)
            with self.assertRaises(ValueError) as ctx:
                self.rc.check_hash(path, "0" * 64)
            self.assertEqual(str(ctx.exception), "Input hash mismatch for " + path.name)

    def test_in_window_matches_the_old_expression(self):
        rows = [dict(len=str(n)) for n in (1, 9, 10, 15, 20, 21, 100)]
        np.testing.assert_array_equal(self.rc.in_window(rows), np.array([10 <= int(r["len"]) <= 20 for r in rows]))
        self.assertEqual(self.rc.in_window(rows).dtype, bool)

    def test_budget_ties_match_the_old_expression(self):
        for ids in ([], [0], list(range(490)), [489, 3, 3, 17]):
            old = np.array([hashlib.sha256(f"budget-v1-{i+1}".encode()).hexdigest() for i in ids])
            new = self.rc.budget_ties(ids)
            self.assertEqual(new.dtype, old.dtype)
            self.assertEqual(new.tolist(), old.tolist())

    def test_replay_alias_no_longer_shadows_the_stdlib_math(self):
        self.assertFalse(hasattr(self.rc, "math"))
        self.assertTrue(hasattr(self.rc.replay_math, "Union"))

    def test_refit_fivefold_has_no_second_copy_of_the_tie_expression(self):
        text = (self.pack / "code" / "refit_fivefold.py").read_text(encoding="utf-8")
        self.assertNotIn("budget-v1", text)
        self.assertNotIn("hashlib", text)
        self.assertIn("audit.budget_ties(ids)", text)


class NumericModulesAgainstBaseline(unittest.TestCase):
    """Constants were named, nothing else: the touched numeric modules still equal the baseline bit for bit."""

    @classmethod
    def setUpClass(cls):
        cls.base, cls.fixed = S.build_pack("base"), S.build_pack("fixed")

    def test_synth_qc_assessments(self):
        base = S.load_module(self.base / "code" / "synth_qc.py", "qc_b")
        fixed = S.load_module(self.fixed / "code" / "synth_qc.py", "qc_f")
        rng = random.Random(21)
        aa = S.AA
        cases = ["K" * n for n in (1, 4, 10, 20)] + ["D" * 12, "E" * 15, "C" * 10, "H" * 12, "R" * 20, "KRH" * 6, "DECY" * 4, "AVTNSQEYRL"]
        cases += ["".join(rng.choice(aa) for _ in range(rng.randint(1, 45))) for _ in range(400)]
        cases += ["abc", "", "AXA", "KK KK", None, 5]
        for seq in cases:
            for term in ("free", "AMD", "amd", None):
                a, b = base.assess_peptide(seq, term), fixed.assess_peptide(seq, term)
                self.assertEqual(json.dumps(a, ensure_ascii=False, sort_keys=True), json.dumps(b, ensure_ascii=False, sort_keys=True), (seq, term))
        statuses = {fixed.assess_peptide(s, t)["metrics"]["pi_status"] for s in cases if isinstance(s, str) for t in ("free", "AMD")}
        self.assertGreaterEqual(statuses, {"in_range", "no_finite_root"})        # below_0 / above_14 cannot occur with these pKa values

    def test_family_corrector_and_mean_ranker(self):
        mean_w, thr_w, fam = S.weights()
        bf = S.load_module(self.base / "model" / "family_corrector.py", "fc_b")
        ff = S.load_module(self.fixed / "model" / "family_corrector.py", "fc_f")
        bm = S.load_module(self.base / "model" / "mean_ranker.py", "mr_b")
        fm = S.load_module(self.fixed / "model" / "mean_ranker.py", "mr_f")
        blocks, residues, phys, _, _ = S.fictional_inputs(self.fixed, 25, seed=8, spread=1.5)
        ref = fam["base_reference"]
        probe = np.r_[ref[:4], ref[-4:], ref[:4] - 1e-10, ref[:4] + 1e-10, ref[0] - 1.0, ref[-1] + 1.0, np.linspace(ref[0], ref[-1], 33)]
        np.testing.assert_array_equal(bf.base_percentile(probe, fam), ff.base_percentile(probe, fam))
        pct = np.random.default_rng(4).uniform(size=len(phys))
        np.testing.assert_array_equal(bf.score_batch(pct, *blocks, phys, fam), ff.score_batch(pct, *blocks, phys, fam))
        a, b = bm.score_numpy(residues, blocks, phys, mean_w), fm.score_numpy(residues, blocks, phys, mean_w)
        self.assertEqual(sorted(a), sorted(b))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], key)
        self.assertEqual((fm.DIMS, fm.RESIDUE_DIM, fm.RESIDUAL_CAP, fm.MIN_COSINE), ((1152, 320, 1024, 28), 1152, .35, .999))
        self.assertEqual((ff.NEIGHBORS, ff.TEMPERATURE, ff.PRIOR_WEIGHT, ff.MIN_NORM, ff.TIE_TOLERANCE), (8, .15, 4, 1e-12, 1e-10))

    def test_model_constants_keep_their_values(self):
        model = S.load_model(self.fixed)
        self.assertEqual((model.N_PHYS, model.RESIDUE_DIM, model.MIN_LENGTH, model.MAX_LENGTH, model.N_REFERENCE, model.TIE_TOLERANCE),
                         (28, 1152, 10, 20, 490, 1e-10))
        self.assertEqual(sorted(model.MODEL_SHA256), sorted(["mean_scorer.npz", "threshold_addon.npz", "family_correction.npz", "equal_logistic.json",
                                                             "mean_ranker.py", "family_corrector.py", "calibration.py"]))      # the F-207 list

    def test_midrank_ties_within_1e_10_only(self):
        """The tolerance is read by no CLI case unless a score lands within 1e-9 of an anchor, so it is pinned here on a fictional reference."""
        model, base = S.load_model(self.fixed), S.load_model(self.base)
        reference = np.sort(np.random.default_rng(11).normal(size=60))
        offsets = np.array([0.0, 5e-11, -5e-11, 9.9e-11, -9.9e-11, 2e-10, -2e-10, 5e-10, -5e-10, 9e-10, -9e-10])
        values = np.r_[(reference[:6, None] + offsets).ravel(), (reference[-3:, None] + offsets).ravel(), reference[0] - 1.0, reference[-1] + 1.0]
        np.testing.assert_array_equal(model._midrank(reference, values), base._midrank(reference, values))
        np.testing.assert_array_equal(model._beyond(reference, values),
                                      (values - 1e-10 > reference[-1]) | (values + 1e-10 < reference[0]))
        self.assertNotEqual(model._midrank(reference, np.array([reference[3] + 5e-10]))[0], model._midrank(reference, np.array([reference[3]]))[0])

    def test_offline_encoders_dims_follow_the_snapshot_order(self):
        enc = S.load_module(self.fixed / "code" / "offline_encoders.py", "enc_f")
        self.assertEqual(list(enc.EMBEDDING_DIMS.items()), [("esmc", 1152), ("pepbert", 320), ("prott5", 1024)])
        self.assertEqual(list(enc.EMBEDDING_DIMS), list(enc.DEFAULTS))


if __name__ == "__main__":
    unittest.main()
