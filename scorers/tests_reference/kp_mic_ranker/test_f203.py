"""F-203: saturated relative-rank score, NaN must raise, raw score + beyond_reference exposed.

Run (numpy only):
    python -B tests/mic/test_f203.py                      # fixed copy: all must pass
    set MIC_VARIANT=base && python -B tests/mic/test_f203.py   # baseline: the Repro tests must FAIL
The Regression tests always compare both trees and do not depend on MIC_VARIANT.
"""
import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _support as S  # noqa: E402

OLD_HEADER = ["id", "seq", "form", "length", "mode", "model", "relative_rank_score",
              "threshold_score", "prob_mic_le_16uM", "synth_review", "synth_flags"]
NEW_COLUMNS = ["raw_rank_score", "raw_threshold_score", "beyond_reference"]


def light_weights():
    with np.load(S.REVIEW_PACK / "code" / "light_model.npz", allow_pickle=False) as f:
        return dict(f)


def light_phys(pack, n=60, seed=3):
    pf = S.load_features(pack)
    seqs = S.fictional_sequences(n, seed=seed)
    return np.vstack([pf.describe(s, ("free", "AMD")[i % 2])[0] for i, s in enumerate(seqs)])


def push(phys, w, t):
    """Synthetic (not physical) rows whose linear raw score is pushed t scale-units upward."""
    return phys + t * w["rank_scale"] * np.sign(w["rank_coef"])


def fictional_light_weights(seed=31, ref_n=490):
    """Fictional light-model weights with the real key names/shapes (always available, unlike the read-only
    review copy of light_model.npz); the references are the sorted raw scores of a fictional population."""
    rng = np.random.default_rng(seed)
    w = {}
    for head in ("rank", "class"):
        w[head + "_mean"] = rng.normal(0, 1, 28)
        w[head + "_scale"] = rng.uniform(0.5, 2.0, 28)
        w[head + "_coef"] = rng.normal(0, 0.3, 28)
        w[head + "_bias"] = np.asarray(rng.normal())                      # 0-d array, as np.load returns it
    pf = S.load_features(S.build_pack("base"))
    pop = np.vstack([pf.describe(q, ("free", "AMD")[i % 2])[0] for i, q in enumerate(S.fictional_sequences(ref_n, seed=seed + 1))])
    raw = ((pop - w["rank_mean"]) / w["rank_scale"]) @ w["rank_coef"] + w["rank_bias"]
    w["rank_reference"] = np.sort(raw)
    return w


OLD_KEYS = ("rank_score", "threshold_score", "p16")
NEW_KEYS = ("raw_rank_score", "raw_threshold_score", "beyond_reference")
BEYOND_BATCH = dict(n=100, seed=5, spread=2.0)     # on the fictional weights every reference-only case occurs here
EPS = 1e-10


def beyond_terms(raw, traw):
    """The three terms of model.score_many's beyond_reference, one by one (same expression as model._midrank)."""
    _, thr, fam = S.weights()

    def beyond(ref, v):
        return (v - EPS > ref[-1]) | (v + EPS < ref[0])
    return {"base_reference": beyond(fam["base_reference"], raw),
            "phys_rank_reference": beyond(thr["phys_rank_reference"], raw),
            "threshold_reference": beyond(thr["threshold_reference"], traw)}


def assert_flag_is_or_of_three(pack, model):
    """AssertionError unless model.score_many's beyond_reference equals the OR of the three terms on the BEYOND_BATCH."""
    blocks, residues, phys, _, _ = S.fictional_inputs(pack, **BEYOND_BATCH)
    out = model.score_many(blocks, residues, phys)
    t = beyond_terms(np.asarray(out["raw_rank_score"]), np.asarray(out["raw_threshold_score"]))
    np.testing.assert_array_equal(np.asarray(out["beyond_reference"]), np.logical_or.reduce(list(t.values())))


def mutated_model(pack, tag, old, new):
    """Load a copy of the pack's model/ with exactly one source expression replaced (mutation testing)."""
    src = (pack / "model" / "model.py").read_text(encoding="utf-8")
    if src.count(old) != 1:
        raise AssertionError(f"mutation anchor not found exactly once: {old}")
    dest = Path(S._TMP) / "mutants" / tag
    shutil.copytree(pack / "model", dest / "model", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (dest / "model" / "model.py").write_text(src.replace(old, new), encoding="utf-8")
    return S.load_model(dest)


class Repro(unittest.TestCase):
    """Exercises the tree chosen by MIC_VARIANT (default: the fixed working copy)."""

    @classmethod
    def setUpClass(cls):
        cls.pack = S.build_pack(S.VARIANT)

    @S.needs_light
    def test_light_strong_candidates_distinguishable_and_flagged(self):
        pf, w = S.load_features(self.pack), light_weights()
        phys = light_phys(self.pack)
        strong = np.vstack([push(phys[:1], w, 10.0), push(phys[:1], w, 30.0)])   # raw far above reference max
        pred = pf.light_predict(np.vstack([phys, strong]), w)
        ref = w["rank_reference"]
        n = len(phys)
        self.assertEqual(list(pred["rank_score"][n:]), [1.0, 1.0])           # existing column stays capped (unchanged)
        raw = np.asarray(pred["raw_rank_score"])
        self.assertTrue(raw[n] > ref[-1] and raw[n + 1] > raw[n])            # the raw score separates the two
        inside = (raw >= ref[0]) & (raw <= ref[-1])
        self.assertTrue(inside.any() and (~inside).any())                    # fictional rows on both sides
        np.testing.assert_array_equal(np.asarray(pred["beyond_reference"]), ~inside)
        self.assertTrue(pred["beyond_reference"][n] and pred["beyond_reference"][n + 1])

    @S.needs_light
    def test_light_nan_raises(self):
        pf, w = S.load_features(self.pack), light_weights()
        phys = light_phys(self.pack, n=4)
        phys[1, 5] = np.nan
        with self.assertRaises(ValueError):
            pf.light_predict(phys, w)
        phys[1, 5] = np.inf
        with self.assertRaises(ValueError):
            pf.light_predict(phys, w)

    def test_light_raw_threshold_score_is_an_independent_copy(self):
        pf, w = S.load_features(self.pack), fictional_light_weights()
        out = pf.light_predict(light_phys(self.pack, n=6), w)
        self.assertIsNot(out["raw_threshold_score"], out["threshold_score"])
        self.assertFalse(np.shares_memory(out["raw_threshold_score"], out["threshold_score"]))
        np.testing.assert_array_equal(out["raw_threshold_score"], out["threshold_score"])       # same numbers
        before = out["threshold_score"].copy()
        out["raw_threshold_score"][:] = 123.0                              # an in-place edit of one column ...
        np.testing.assert_array_equal(out["threshold_score"], before)      # ... must not change the other

    def test_midrank_nan_raises(self):
        model = S.load_model(self.pack)
        with self.assertRaises(ValueError):
            model._midrank(np.linspace(0, 1, 490), np.array([0.5, np.nan]))

    def test_score_many_exposes_raw_and_flag(self):
        model = S.load_model(self.pack)
        _, thr, fam = S.weights()
        blocks, residues, phys, _, _ = S.fictional_inputs(self.pack, 30, seed=5, spread=3.0)
        out = model.score_many(blocks, residues, phys)
        raw = np.asarray(out["raw_rank_score"])
        traw = np.asarray(out["raw_threshold_score"])
        eps = 1e-10
        expect = np.zeros(len(raw), bool)
        for ref, v in ((fam["base_reference"], raw), (thr["phys_rank_reference"], raw), (thr["threshold_reference"], traw)):
            expect |= (v - eps > ref[-1]) | (v + eps < ref[0])
        np.testing.assert_array_equal(np.asarray(out["beyond_reference"]), expect)
        self.assertGreaterEqual(int(expect.sum()), 4)                          # the spread=3 case does saturate
        self.assertLess(int(expect.sum()), len(expect))                        # and some rows stay inside
        # saturated rows tie on the capped percentile but are told apart by the raw score
        top = np.flatnonzero(raw - eps > fam["base_reference"][-1])
        self.assertGreaterEqual(len(top), 2)
        self.assertEqual(len(set(raw[top].tolist())), len(top))
        # raw equals the base scorer's own mean_mean2 (bit-identical)
        base_raw = S.load_module(S.BASE_TREE / "model" / "mean_ranker.py", "mr").score_numpy(
            residues, blocks, phys, S.weights()[0])["mean_mean2"]
        np.testing.assert_array_equal(raw, base_raw)

    def test_score_many_nan_input_still_raises(self):
        model = S.load_model(self.pack)
        blocks, residues, phys, _, _ = S.fictional_inputs(self.pack, 6, seed=6)
        for pos in range(3):
            bad = [b.copy() for b in blocks]
            bad[pos][2, 7] = np.nan
            with self.assertRaises(ValueError):
                model.score_many(bad, residues, phys)
        bad_phys = phys.copy()
        bad_phys[3, 4] = np.nan
        with self.assertRaises(ValueError):
            model.score_many(blocks, residues, bad_phys)
        bad_res = [r.copy() for r in residues]
        bad_res[1][0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.score_many(blocks, bad_res, phys)

    @S.needs_light
    def test_cli_light_appends_columns(self):
        seqs = S.fictional_sequences(8, seed=11)
        tsv = Path(S._TMP) / "f203_in.tsv"
        S.write_tsv(tsv, ["id", "seq", "form"], [(f"p{i}", s, ("free", "AMD")[i % 2]) for i, s in enumerate(seqs)])
        res = S.run_cli(self.pack, ["--mode", "light", "--input", tsv], expect=0)
        head, rows = S.parse_tsv(res.stdout)
        self.assertEqual(head, OLD_HEADER + NEW_COLUMNS)
        for r in rows:
            self.assertIn(r["beyond_reference"], ("0", "1"))
            self.assertTrue(np.isfinite(float(r["raw_rank_score"])) and np.isfinite(float(r["raw_threshold_score"])))
        self.assertIn("light", res.stderr)                                    # mixed-mode warning on stderr


class BeyondFlagReferences(unittest.TestCase):
    """beyond_reference is the OR of three references; each one must be able to make the test fail on its own."""

    @classmethod
    def setUpClass(cls):
        cls.pack = S.build_pack(S.VARIANT)

    def batch_terms(self):
        model = S.load_model(self.pack)
        blocks, residues, phys, _, _ = S.fictional_inputs(self.pack, **BEYOND_BATCH)
        out = model.score_many(blocks, residues, phys)
        return beyond_terms(np.asarray(out["raw_rank_score"]), np.asarray(out["raw_threshold_score"]))

    def test_fictional_weights_use_three_different_references(self):
        _, thr, fam = S.weights()
        refs = {"base": fam["base_reference"], "phys": thr["phys_rank_reference"], "thr": thr["threshold_reference"]}
        for a in refs:
            for b in refs:
                if a < b:
                    self.assertFalse(np.array_equal(refs[a], refs[b]), (a, b))
        self.assertFalse(np.array_equal(refs["base"][[0, -1]], refs["phys"][[0, -1]]))      # different end points

    def test_each_reference_alone_beyond_for_some_row(self):
        t = self.batch_terms()
        for name, term in t.items():
            others = np.logical_or.reduce([v for k, v in t.items() if k != name])
            self.assertGreaterEqual(int((term & ~others).sum()), 1, name)     # a row beyond this reference only
        self.assertGreaterEqual(int((~np.logical_or.reduce(list(t.values()))).sum()), 10)     # and rows inside all three

    def test_flag_is_or_of_the_three_references(self):
        assert_flag_is_or_of_three(self.pack, S.load_model(self.pack))

    def test_dropping_or_swapping_a_reference_term_is_detected(self):
        base_t = 'family_weights["base_reference"], raw)'
        phys_t = 'threshold["phys_rank_reference"], raw)'
        thr_t = 'threshold["threshold_reference"], threshold_raw)'
        none = "np.zeros(len(raw), bool)"
        mutations = {
            "drop_base": (f"_beyond({base_t}", none),
            "drop_phys": (f"_beyond({phys_t}", none),
            "drop_thr": (f"_beyond({thr_t}", none),
            "phys_reads_base": (f"_beyond({phys_t}", f"_beyond({base_t}"),
            "base_reads_phys": (f"_beyond({base_t}", f"_beyond({phys_t}"),
        }
        assert_flag_is_or_of_three(self.pack, S.load_model(self.pack))              # unmutated code passes
        for tag, (old, new) in mutations.items():
            mutant = mutated_model(self.pack, tag, old, new)
            with self.subTest(mutation=tag), self.assertRaises(AssertionError):
                assert_flag_is_or_of_three(self.pack, mutant)

    def test_tolerance_1e_minus_10_is_pinned_without_copying_the_expression(self):
        """A value 0.5e-10 beyond the reference extreme is still 'inside' and 2e-10 beyond is 'outside'. Pinned by
        model._beyond and, independently of it, by model._midrank (pinned at 1.0 / 0.0 only when outside)."""
        model = S.load_model(self.pack)
        ref = np.linspace(-1.0, 1.0, 490)
        inside = np.array([ref[-1] + 0.5e-10, ref[0] - 0.5e-10])
        outside = np.array([ref[-1] + 2e-10, ref[0] - 2e-10])
        self.assertFalse(model._beyond(ref, inside).any())
        self.assertTrue(model._beyond(ref, outside).all())
        self.assertTrue(0.0 < model._midrank(ref, inside)[1] and model._midrank(ref, inside)[0] < 1.0)
        np.testing.assert_array_equal(model._midrank(ref, outside), [1.0, 0.0])


class Regression(unittest.TestCase):
    """Baseline vs fixed on normal, valid, fictional inputs: existing outputs must be bit-identical."""

    @classmethod
    def setUpClass(cls):
        cls.base, cls.fixed = S.build_pack("base"), S.build_pack("fixed")

    @S.needs_light
    def test_light_predict_bit_identical(self):
        w = light_weights()
        worst = 0.0
        for seed in (3, 4, 5):
            phys = light_phys(self.base, n=80, seed=seed)
            a = S.load_features(self.base).light_predict(phys, w)
            b = S.load_features(self.fixed).light_predict(phys, w)
            for key in ("rank_score", "threshold_score", "p16"):
                self.assertTrue(np.array_equal(a[key], b[key]), key)
                worst = max(worst, float(np.max(np.abs(a[key] - b[key]))))
            # saturating rows too: old columns still identical
            far = push(phys, w, 25.0)
            a, b = (S.load_features(p).light_predict(far, w) for p in (self.base, self.fixed))
            for key in ("rank_score", "threshold_score", "p16"):
                self.assertTrue(np.array_equal(a[key], b[key]), key)
        self.assertEqual(worst, 0.0)

    def test_score_many_bit_identical(self):
        mb, mf = S.load_model(self.base), S.load_model(self.fixed)
        worst = 0.0
        for seed, spread in ((1, 0.4), (2, 1.0), (3, 3.0), (4, 8.0)):
            blocks, residues, phys, _, _ = S.fictional_inputs(self.base, 40, seed=seed, spread=spread)
            a = mb.score_many(blocks, residues, phys)
            b = mf.score_many(blocks, residues, phys)
            for key in ("rank_score", "threshold_score", "p16"):
                self.assertTrue(np.array_equal(np.asarray(a[key]), np.asarray(b[key])), (key, seed))
                worst = max(worst, float(np.max(np.abs(np.asarray(a[key]) - np.asarray(b[key])))))
        self.assertEqual(worst, 0.0)

    @S.needs_light
    def test_cli_light_old_columns_byte_identical(self):
        seqs = S.fictional_sequences(25, seed=21)
        tsv = Path(S._TMP) / "f203_reg.tsv"
        S.write_tsv(tsv, ["id", "seq", "form"], [(f"p{i}", s, ("free", "AMD")[i % 2]) for i, s in enumerate(seqs)])
        old = S.run_cli(self.base, ["--mode", "light", "--input", tsv], expect=0).stdout.split("\n")
        new = S.run_cli(self.fixed, ["--mode", "light", "--input", tsv], expect=0).stdout.split("\n")
        self.assertEqual(len(old), len(new))
        for o, n in zip(old, new):
            if o:
                self.assertEqual(o, "\t".join(n.split("\t")[:len(o.split("\t"))]))


class LightShapes(unittest.TestCase):
    """light_predict keeps accepting every input shape the baseline accepted (valid feature count on the last
    axis, incl. a single 1-D peptide vector), bit-identically, and still refuses a wrong feature count."""

    @classmethod
    def setUpClass(cls):
        cls.base, cls.fixed = S.build_pack("base"), S.build_pack("fixed")
        cls.pf_base, cls.pf_fixed = S.load_features(cls.base), S.load_features(cls.fixed)

    def weight_sets(self):
        yield "fictional", fictional_light_weights()
        if S.HAVE_LIGHT:
            yield "real_light_model", light_weights()

    def test_1d_nd_and_empty_inputs_bit_identical(self):
        for wname, w in self.weight_sets():
            phys = light_phys(self.base, n=12, seed=9)
            shapes = {"1d": phys[3], "1d_pushed_beyond": push(phys[3:4], w, 25.0)[0], "1d_pushed_below": push(phys[4:5], w, -25.0)[0],
                      "2d": phys, "2d_single_row": phys[:1], "3d": phys.reshape(3, 4, 28), "empty": phys[:0],
                      "list_of_lists": phys[:3].tolist()}
            for name, x in shapes.items():
                a, b = self.pf_base.light_predict(x, w), self.pf_fixed.light_predict(x, w)
                for key in OLD_KEYS:
                    self.assertEqual(np.shape(a[key]), np.shape(b[key]), (wname, name, key))
                    self.assertTrue(np.array_equal(a[key], b[key]), (wname, name, key))      # max abs diff 0.0
                for key in NEW_KEYS:
                    self.assertEqual(np.shape(b[key]), np.shape(b["rank_score"]), (wname, name, key))
            one = self.pf_fixed.light_predict(phys[3], w)
            self.assertEqual(np.shape(one["rank_score"]), ())
            self.assertTrue(np.isfinite(float(one["raw_rank_score"])))
            hi = self.pf_fixed.light_predict(shapes["1d_pushed_beyond"], w)
            lo = self.pf_fixed.light_predict(shapes["1d_pushed_below"], w)
            self.assertEqual((float(hi["rank_score"]), float(lo["rank_score"])), (1.0, 0.0))
            self.assertTrue(bool(hi["beyond_reference"]) and bool(lo["beyond_reference"]))

    def test_non_finite_raises_for_every_shape(self):
        for wname, w in self.weight_sets():
            phys = light_phys(self.fixed, n=4, seed=9)
            for bad in (np.nan, np.inf, -np.inf):
                for x in (phys[1].copy(), phys.copy(), phys.reshape(2, 2, 28).copy()):
                    x.flat[5] = bad
                    with self.assertRaises(ValueError):
                        self.pf_fixed.light_predict(x, w)

    def test_wrong_feature_count_raises(self):
        for wname, w in self.weight_sets():
            for shape in ((5, 27), (5, 29), (5, 1), (27,), (1,), (0,), (), (3, 4, 27)):
                with self.subTest(weights=wname, shape=shape), self.assertRaises(ValueError):
                    self.pf_fixed.light_predict(np.ones(shape), w)

    def test_documented_baseline_broadcasts_width_one_silently(self):
        """Why the explicit feature-count check stays: a (n, 1) matrix broadcasts against the 28 means in the baseline
        and is scored without any error (the baseline's own broadcasting error only catches the other wrong widths)."""
        w = fictional_light_weights()
        out = self.pf_base.light_predict(np.ones((5, 1)), w)
        self.assertEqual(np.shape(out["rank_score"]), (5,))
        with self.assertRaises(ValueError):
            self.pf_base.light_predict(np.ones((5, 27)), w)


if __name__ == "__main__":
    unittest.main(verbosity=2)
