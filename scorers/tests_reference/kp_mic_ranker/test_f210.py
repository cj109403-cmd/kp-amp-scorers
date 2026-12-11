"""F-210: edge cases of the replay / verification scripts (zero-quota fold, single-fold check, NaN, python -O,
view count). scipy / sklearn are NOT installed here: minimal stand-ins are injected into sys.modules by this
test only (see _support.install_stat_stubs), so only code paths that need numpy plus rankdata are exercised.
NOT verified under real scipy/sklearn: roc_auc_score / spearmanr paths, GroupKFold fold layout, main() of
replay_check.py and refit_fivefold.py (need real data, torch, the cache) -- only extracted pure functions are tested.

Run (numpy only):
    python -B tests/mic/test_f210.py                           # fixed copy: all must pass
    set MIC_VARIANT=base && python -B tests/mic/test_f210.py   # baseline: the Repro tests must FAIL
"""
import ast
import csv
import hashlib
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _support as S  # noqa: E402

S.install_stat_stubs()


def load_replay(variant):
    pack = S.build_pack(variant)
    return (S.load_module(pack / "code" / "replay_check.py", "rc_" + variant),
            S.load_module(pack / "code" / "replay_math.py", "rm_" + variant),
            S.load_module(pack / "code" / "refit_fivefold.py", "rf_" + variant))


def load_kernels(variant, leaky=False):
    """training/kernels.py with numpy stand-ins for scipy.linalg / scipy.stats / sklearn (only while importing)."""
    pack = S.build_pack(variant)
    with mock.patch.dict(sys.modules, S.kernel_stand_ins(leaky)):
        return S.load_module(pack / "code" / "training" / "kernels.py", f"kern_{variant}_{int(leaky)}")


def load_family_bias(variant):
    return S.load_module(S.build_pack(variant) / "code" / "training" / "family_bias.py", "fb_" + variant)


def choose_inputs(seed=11, n=90, units=30):
    """Fictional inputs of kernels._choose: n entities in n/units-sized groups, 80% exact fictional log2 MICs."""
    rng = np.random.default_rng(seed)
    unit = np.repeat([f"u{i}" for i in range(units)], n // units)
    emb = [rng.normal(size=(n, d)) for d in (12, 8, 6)]
    phys = rng.normal(size=(n, 28))
    exact = rng.random(n) < 0.8
    value = np.round(rng.normal(size=n) * 2, 1)
    return emb, phys, value.copy(), np.where(exact, value, value + 1.0), exact, unit, np.arange(72)


def zero_quota_layout():
    """Fold 1 has 10 candidates in 10 families, fold 2 has one: for k=1 Hamilton gives [1, 0, 0, 0, 0]."""
    rng = np.random.default_rng(5)
    fold = np.array([1] * 10 + [2])
    family = np.arange(11)
    window = np.ones(11, bool)
    scores = rng.normal(size=11)
    ties = np.array([hashlib.sha256(f"budget-v1-{i + 1}".encode()).hexdigest() for i in range(11)])
    return fold, family, window, scores, ties


def normal_layout(seed):
    """Fictional layout shaped like the original one: window counts 71/61/67/64/51, families never cross folds."""
    rng = np.random.default_rng(seed)
    counts = [71, 61, 67, 64, 51]
    fold, family, window, fam = [], [], [], 0
    for f, c in enumerate(counts, 1):
        left = c
        while left:
            size = min(left, int(rng.integers(1, 4)))
            fold += [f] * size
            family += [fam] * size
            window += [True] * size
            fam += 1
            left -= size
    extra = 176
    fold += list(rng.integers(1, 6, extra))
    family += list(range(fam, fam + extra))
    window += [False] * extra
    scores = np.round(rng.normal(size=len(fold)), 2)                 # rounding makes score ties on purpose
    ties = np.array([hashlib.sha256(f"budget-v1-{i + 1}".encode()).hexdigest() for i in range(len(fold))])
    return np.array(fold), np.array(family), np.array(window), scores, ties


RUNNER = r'''
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import _support as S
S.install_stat_stubs()
class GK:                                   # test-only GroupKFold stand-in: groups dealt round-robin to 5 folds
    def __init__(self, n): self.n = n
    def split(self, x, groups=None):
        order = {g: i % 5 for i, g in enumerate(dict.fromkeys(groups))}
        fold = np.array([order[g] for g in groups])
        for f in range(5):
            yield np.flatnonzero(fold != f), np.flatnonzero(fold == f)
import importlib
importlib.import_module("sklearn.model_selection").GroupKFold = GK   # works with the test stub and with a real sklearn
rm = S.load_module(sys.argv[2], "rm_O")
fb = S.load_module(sys.argv[3], "fb_O")
from unittest import mock
import test_f210 as T
with mock.patch.dict(sys.modules, S.kernel_stand_ins(leaky=True)):
    kn = S.load_module(sys.argv[4], "kn_O")
def probe(label, fn):
    try:
        fn()
    except ValueError:
        print(label, "ValueError")
    except Exception as exc:
        print(label, type(exc).__name__)
    else:
        print(label, "NO_ERROR")
rng = np.random.default_rng(1)
feats = [rng.normal(size=(30, d)) for d in (4, 3, 2, 2)]
groups = np.repeat(np.arange(5), 6)                         # only 5 families (< 8)
probe("few_families", lambda: rm.train_part(feats, groups, np.arange(30), rng.normal(size=30), rng.normal(size=30), 1))
probe("few_families_family_bias", lambda: fb.train_part(feats, groups, np.arange(30), rng.normal(size=30), rng.normal(size=30), 1))
probe("inner_fold_leak", lambda: kn._choose(*T.choose_inputs()))
rows = [{"unit": f"u{i}", "len": "12", "seq": f"S{i}"} for i in range(40)]
probe("fold_counts", lambda: rm.group_folds(rows, None))
'''


class Repro(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rc, cls.rm, cls.rf = load_replay(S.VARIANT)

    def test_zero_quota_fold_selects_zero_rows(self):
        fold, family, window, scores, ties = zero_quota_layout()
        self.assertEqual(self.rm._hamilton(1, [10, 1, 0, 0, 0], [10, 1, 0, 0, 0]), [1, 0, 0, 0, 0])
        out = self.rc.chosen(1, fold, family, window, scores, ties)
        self.assertEqual(len(out), 1)
        self.assertEqual(fold[out[0]], 1)                      # the single seat is in fold 1, nothing from fold 2
        out2 = self.rc.chosen(2, fold, family, window, scores, ties)
        self.assertEqual(sorted(fold[out2]), [1, 1])
        self.assertEqual(len(set(family[out2])), 2)

    def test_nonfinite_refit_or_archive_is_an_error(self):
        good = np.linspace(0, 1, 6)
        self.assertEqual(self.rc.refit_difference("k", good, good.copy()), 0.0)
        nan_values = good.copy()
        nan_values[2] = np.nan
        with self.assertRaises(ValueError):
            self.rc.refit_difference("k", nan_values, good.copy())
        nan_archive = good.copy()
        nan_archive[3] = np.nan
        with self.assertRaises(ValueError):
            self.rc.refit_difference("k", good, nan_archive)
        with self.assertRaises(ValueError):
            self.rc.refit_difference("k", good, good + 1e-6)

    def test_verify_reference_does_not_treat_nan_as_equal(self):
        results, header = [], ["assignment", "experiment", "score", "spearman_window", "hits16_50"]
        for i in range(92):
            results.append(dict(assignment="original", experiment="current", score=f"s{i}",
                                spearman_window=0.1 + i / 1000, hits16_50=i % 40))
        folder = Path(S._TMP) / f"vr_{S.VARIANT}"
        (folder / "replay").mkdir(parents=True, exist_ok=True)

        def write(rows):
            with open(folder / "replay" / "core_comparison.tsv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=header, delimiter="\t", lineterminator="\n")
                w.writeheader()
                w.writerows(rows)

        self.rc.ROOT = folder
        write(results)
        self.rc.verify_reference(results)                       # finite rows: passes
        with_nan = [dict(r) for r in results]
        with_nan[7]["spearman_window"] = float("nan")
        write(with_nan)                                          # archive says nan, replay produced nan
        with self.assertRaises(AssertionError):
            self.rc.verify_reference(with_nan)

    def test_single_fold_archive_check(self):
        n, wanted = 10, np.zeros(10, bool)
        wanted[[2, 5]] = True
        expected = np.linspace(0, 1, n)
        computed = np.full(n, np.nan)
        computed[wanted] = expected[wanted] + np.array([0.001, -0.002])
        diff = self.rf.archive_difference("rank", computed, expected, wanted)
        np.testing.assert_array_equal(diff, np.abs(computed[wanted] - expected[wanted]))
        bad_ref = expected.copy()
        bad_ref[5] = np.nan                                      # archive NaN on a requested entity
        with self.assertRaises(RuntimeError):
            self.rf.archive_difference("rank", computed, bad_ref, wanted)
        bad_comp = computed.copy()
        bad_comp[2] = np.nan                                     # requested entity not scored
        with self.assertRaises(RuntimeError):
            self.rf.archive_difference("rank", bad_comp, expected, wanted)
        extra = computed.copy()
        extra[0] = 0.5                                           # an entity outside the fold was scored
        with self.assertRaises(RuntimeError):
            self.rf.archive_difference("rank", extra, expected, wanted)

    def test_no_assert_statements_left_in_replay_math(self):
        tree = ast.parse((S.TREES[S.VARIANT] / "code" / "replay_math.py").read_text(encoding="utf-8"))
        self.assertEqual([n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)], [])

    def test_no_assert_statements_left_on_the_refit_path(self):
        """refit_fivefold.py loads training/kernels.py (via export.train_heads -> _choose) and training/family_bias.py
        (train_part); an `assert` in either disappears under python -O."""
        for name in ("training/family_bias.py", "training/kernels.py"):
            tree = ast.parse((S.TREES[S.VARIANT] / "code" / name).read_text(encoding="utf-8"))
            self.assertEqual([n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)], [], name)

    def test_inner_fold_leak_raises_value_error(self):
        k = load_kernels(S.VARIANT, leaky=True)
        with self.assertRaises(ValueError) as ctx:
            k._choose(*choose_inputs())
        self.assertIn("inner folds", str(ctx.exception))

    def test_family_bias_needs_eight_families(self):
        fb = load_family_bias(S.VARIANT)
        rng = np.random.default_rng(1)
        feats = [rng.normal(size=(30, d)) for d in (4, 3, 2, 2)]
        with self.assertRaises(ValueError):
            fb.train_part(feats, np.repeat(np.arange(5), 6), np.arange(30), rng.normal(size=30), rng.normal(size=30), 1)

    def test_guards_survive_python_O(self):
        runner = Path(S._TMP) / "run_O.py"
        runner.write_text(RUNNER, encoding="utf-8")
        code = S.build_pack(S.VARIANT) / "code"
        scripts = [code / "replay_math.py", code / "training" / "family_bias.py", code / "training" / "kernels.py"]
        done = subprocess.run([sys.executable, "-O", "-B", str(runner), str(Path(__file__).resolve().parent), *map(str, scripts)],
                              capture_output=True, text=True, encoding="utf-8")
        out = done.stdout.split("\n")
        self.assertIn("few_families ValueError", out, done.stderr)
        self.assertIn("fold_counts ValueError", out)
        self.assertIn("few_families_family_bias ValueError", out)      # refit_fivefold's own train_part (twin of replay_math's)
        self.assertIn("inner_fold_leak ValueError", out)               # kernels._choose, reached via export.train_heads

    def test_predict_rejects_wrong_view_count(self):
        rng = np.random.default_rng(2)
        feats = [rng.normal(size=(60, d)) for d in (6, 5, 4, 3)]
        fam = np.repeat(np.arange(12), 5)
        cache, _ = self.rm.train_part(feats, fam, np.arange(60), rng.normal(size=60), rng.normal(size=60), 3)
        views = [f[:7] for f in feats]
        delta, _ = self.rm.predict(cache, views)
        self.assertEqual(len(delta), 7)
        for wrong in (views[:3], views + [views[0]]):
            with self.assertRaises(ValueError):
                self.rm.predict(cache, wrong)


class Regression(unittest.TestCase):
    """Valid inputs: baseline and fixed produce identical outputs (max abs diff 0.0)."""

    @classmethod
    def setUpClass(cls):
        cls.b = load_replay("base")
        cls.f = load_replay("fixed")

    def test_chosen_identical_on_normal_layouts(self):
        for seed in (1, 2, 3, 4):
            fold, family, window, scores, ties = normal_layout(seed)
            for k in (50, 100):
                self.assertEqual(self.b[0].chosen(k, fold, family, window, scores, ties),
                                 self.f[0].chosen(k, fold, family, window, scores, ties), (seed, k))

    def test_hamilton_identical(self):
        rng = np.random.default_rng(8)
        for _ in range(300):
            caps = [int(c) for c in rng.integers(0, 60, 5)]
            weights = [int(rng.integers(0, 90)) if c else 0 for c in caps]
            total = int(rng.integers(0, sum(caps) + 1))
            try:
                a = self.b[1]._hamilton(total, weights, caps)
            except ValueError:
                with self.assertRaises(ValueError):
                    self.f[1]._hamilton(total, weights, caps)
                continue
            self.assertEqual(a, self.f[1]._hamilton(total, weights, caps))

    def test_train_part_predict_relocate_group_folds_identical(self):
        rng = np.random.default_rng(3)
        feats = [rng.normal(size=(80, d)) for d in (6, 5, 4, 3)]
        fam = np.repeat(np.arange(16), 5)
        scores, active = rng.normal(size=80), rng.normal(size=80)
        out = []
        for _, rm, _ in (self.b, self.f):
            cache, info = rm.train_part(feats, fam, np.arange(80), scores, active, 20261204)
            delta, shuffled = rm.predict(cache, [f[:20] for f in feats])
            out.append((cache, info, delta, shuffled))
        np.testing.assert_array_equal(out[0][2], out[1][2])
        np.testing.assert_array_equal(out[0][3], out[1][3])
        self.assertEqual(out[0][1], out[1][1])
        for (c0, s0, p0), (c1, s1, p1) in zip(out[0][0][0], out[1][0][0]):
            for x, y in ((c0, c1), (s0, s1), (p0, p1)):
                np.testing.assert_array_equal(x, y)
        old = rng.integers(1, 6, 60)
        comp = np.repeat(np.arange(20), 3)
        for x, y in zip(self.b[1].relocate(old, comp), self.f[1].relocate(old, comp)):
            np.testing.assert_array_equal(x, y)
        rows = [{"unit": f"u{i // 2}", "len": str(10 + i % 10), "seq": f"S{i}"} for i in range(60)]
        np.testing.assert_array_equal(self.b[1].group_folds(rows, 260401), self.f[1].group_folds(rows, 260401))

    def test_stat_stubs_do_not_shadow_an_already_imported_package(self):
        """Test infrastructure: a real (already imported) scipy / sklearn must survive install_stat_stubs()."""
        import types
        fake = {"scipy": types.ModuleType("scipy"), "sklearn": types.ModuleType("sklearn")}
        with mock.patch.dict(sys.modules, fake):
            S.install_stat_stubs()
            self.assertIs(sys.modules["scipy"], fake["scipy"])
            self.assertIs(sys.modules["sklearn"], fake["sklearn"])

    def test_family_bias_train_part_and_predict_identical(self):
        rng = np.random.default_rng(6)
        feats = [rng.normal(size=(80, d)) for d in (6, 5, 4, 3)]
        fam = np.repeat(np.arange(16), 5)
        scores, active = rng.normal(size=80), rng.normal(size=80)
        out = []
        for variant in ("base", "fixed"):
            fb = load_family_bias(variant)
            cache, info = fb.train_part(feats, fam, np.arange(80), scores, active, 20261204)
            out.append((cache, info, fb.predict(cache, [f[:20] for f in feats])))
        self.assertEqual(out[0][1], out[1][1])
        for x, y in zip(out[0][2], out[1][2]):
            np.testing.assert_array_equal(x, y)                                     # max abs diff 0.0
        for (c0, s0, p0), (c1, s1, p1) in zip(out[0][0][0], out[1][0][0]):
            for x, y in ((c0, c1), (s0, s1), (p0, p1)):
                np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(out[0][0][1], out[1][0][1])
        np.testing.assert_array_equal(out[0][0][2], out[1][0][2])

    def test_choose_identical_on_valid_inner_folds(self):
        kb, kf = load_kernels("base"), load_kernels("fixed")
        for seed in (11, 12, 13):
            args = choose_inputs(seed)
            a, b = kb._choose(*args), kf._choose(*args)
            self.assertEqual(a, b, seed)                    # chosen penalties, per-penalty Spearman grid, diagnostics: exact
            self.assertTrue(all(np.isfinite(list(g.values())).all() for g in a[1].values()))

    def test_leak_guard_fires_in_both_trees_only_the_exception_type_differs(self):
        """With a splitter that leaks a unit across the inner folds the baseline raised AssertionError (and nothing
        at all under python -O); the fixed copy raises ValueError."""
        with self.assertRaises(AssertionError):
            load_kernels("base", leaky=True)._choose(*choose_inputs())
        with self.assertRaises(ValueError):
            load_kernels("fixed", leaky=True)._choose(*choose_inputs())

    def test_difference_helpers_match_the_old_inline_arithmetic(self):
        rng = np.random.default_rng(4)
        values = rng.normal(size=490)
        archived = values + rng.normal(scale=1e-14, size=490)
        old = float(np.max(np.abs(values - archived)))
        self.assertEqual(self.f[0].refit_difference("k", values, archived), old)
        use = np.isfinite(values)
        np.testing.assert_array_equal(self.f[2].archive_difference("rank", values, archived, np.ones(490, bool)),
                                      np.abs(values[use] - archived[use]))

    def test_doc_numpy_semantics_motivating_the_helpers(self):
        """DOCUMENTATION ONLY, no shipped code is exercised (the replaced inline expressions lived inside main(), which
        is not run here): it shows with inline arrays why the helpers exist, namely that NaN > tolerance is False and
        that np.isfinite() silently drops NaN rows. The baseline-failing tests for the helpers fail there only because
        refit_difference / archive_difference do not exist."""
        values, archived = np.array([0.1, 0.2, np.nan]), np.array([0.1, 0.2, 0.3])
        self.assertFalse(float(np.max(np.abs(values - archived))) > 1e-12)
        computed, expected = np.array([0.1, np.nan, 0.3]), np.array([0.1, 9.9, np.nan])
        use = np.isfinite(computed)
        difference = np.abs(computed[use] - expected[use])
        self.assertFalse(difference.max() > .01)

    def test_verify_reference_accepts_same_finite_results(self):
        results = [dict(assignment="original", experiment="current", score=f"s{i}", spearman_window=0.1 + i / 1000,
                        hits16_50=i % 40) for i in range(92)]
        header = list(results[0])
        for tag, (rc, _, _) in (("base", self.b), ("fixed", self.f)):
            folder = Path(S._TMP) / f"vr_ok_{tag}"
            (folder / "replay").mkdir(parents=True, exist_ok=True)
            with open(folder / "replay" / "core_comparison.tsv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=header, delimiter="\t", lineterminator="\n")
                w.writeheader()
                w.writerows(results)
            rc.ROOT = folder
            rc.verify_reference(results)


if __name__ == "__main__":
    unittest.main(verbosity=2)
