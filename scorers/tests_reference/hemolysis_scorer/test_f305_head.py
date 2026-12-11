"""F-305: (a) score_esmc_head.head_scores must raise on an unknown c_term instead of silently using the neutral value;
(b) the small model files (head npz, fingerprint npz, MODEL_INFO.json) must be checked against pinned SHA-256 values and the head's arrays
against what MODEL_INFO.json says about them, before the head is used (load_head / score).
Fictional fixtures only (random head, fixed seed); numpy only; torch / esm are never imported (they are imported lazily inside Embedder).
The real ESM-C encoder, the 2.3 GB snapshot and a real run of score() are NOT available here.
H3_VARIANT=baseline -> the repro tests must FAIL;  H3_VARIANT=next (default) -> everything passes.
"""
import contextlib
import hashlib
import io
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import h3pack_loader as L

HEAD_NAME, FP_NAME, INFO_NAME = "h3_esmc_head_v1.npz", "esmc_fingerprint.npz", "MODEL_INFO.json"
REVIEW_MODEL = Path(os.environ.get("H3_REVIEW_MODEL", "review_model_not_set"))   # read-only source of the real small files


def fixture_head(seed=305, dim=1153):
    rng = np.random.RandomState(seed)
    return {"mean": rng.randn(dim), "scale": rng.uniform(0.3, 2.0, dim), "coef": rng.randn(dim) * 0.05, "intercept": rng.randn(1),
            "c_term_neutral": np.array(0.7176781002638523), "C": np.array(0.01)}


def fixture_info(head):
    return {"name": "fixture", "training": {"c_term_amide_training_mean": float(head["c_term_neutral"])},
            "arrays": {"mean": 1153, "scale": 1153, "coef": 1153, "intercept": 1, "c_term_neutral": "scalar", "C": "scalar"}}


def write_model_dir(d, head=None, info=None, with_fp=True):
    """Write fixture head / fingerprint / MODEL_INFO into d and return the pins {name: sha256}."""
    d = Path(d)
    head = fixture_head() if head is None else head
    info = fixture_info(head) if info is None else info
    np.savez(d / HEAD_NAME, **head)
    if with_fp:
        np.savez(d / FP_NAME, seqs=np.array(["ACDEFGHIKLMNPQR"] * 3), vectors=np.zeros((3, 1152), dtype=np.float32))
    (d / INFO_NAME).write_text(json.dumps(info, indent=1), encoding="utf-8")
    return {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in ((HEAD_NAME, FP_NAME, INFO_NAME) if with_fp else (HEAD_NAME, INFO_NAME))}


class HeadScoresCTerm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.E = L.under_test()["score_esmc_head"]
        cls.head = fixture_head()
        cls.emb = np.random.RandomState(1).randn(5, 1152).astype(np.float32)

    def test_unknown_c_term_raises(self):
        with self.assertRaises(ValueError) as cm:
            self.E.head_scores(self.emb[:1], ["AMD"], self.head)
        self.assertIn("AMD", str(cm.exception))

    def test_one_bad_value_among_valid_ones_raises(self):
        with self.assertRaises(ValueError):
            self.E.head_scores(self.emb, ["amide", "free", "unknown", "Amide", "free"], self.head)

    def test_non_string_values_raise(self):
        for bad in (None, 1, float("nan"), ["amide"]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.E.head_scores(self.emb[:2], ["amide", bad], self.head)

    def test_valid_values_still_work(self):
        s, flag = self.E.head_scores(self.emb, ["amide", "free", "unknown", "amide", "unknown"], self.head)
        self.assertEqual(s.shape, (5,))
        self.assertEqual(list(flag), [1.0, 0.0, 0.7176781002638523, 1.0, 0.7176781002638523])


class HeadScoresEquivalence(unittest.TestCase):
    def test_bitwise_identical_to_baseline_on_valid_inputs(self):
        B, N = L.load("baseline")["score_esmc_head"], L.load("next")["score_esmc_head"]
        rng = random.Random(3051)
        for case in range(50):
            head = fixture_head(seed=case)
            n = rng.randint(1, 40)
            emb = np.random.RandomState(100 + case).randn(n, 1152).astype(np.float32)
            cts = [rng.choice(["amide", "free", "unknown"]) for _ in range(n)]
            sb, fb = B.head_scores(emb, cts, head)
            sn, fn = N.head_scores(emb, cts, head)
            self.assertEqual(float(np.max(np.abs(sb - sn))), 0.0)
            self.assertTrue(np.array_equal(sb, sn) and np.array_equal(fb, fn) and sb.dtype == sn.dtype)
            self.assertEqual(sb.tobytes(), sn.tobytes())


class ModelFileCheck(unittest.TestCase):
    """load_head() with the head file replaced / altered while MODEL_INFO.json and the ESM-C snapshot checks would still pass."""

    @classmethod
    def setUpClass(cls):
        cls.E = L.under_test()["score_esmc_head"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.pins = write_model_dir(self.d)

    def tearDown(self):
        self.tmp.cleanup()

    def patched(self):
        """Point the module at the fixture model dir (and, where the code has pins, at the fixture pins)."""
        ps = [mock.patch.object(self.E, "HEAD_PATH", self.d / HEAD_NAME), mock.patch.object(self.E, "INFO_PATH", self.d / INFO_NAME),
              mock.patch.object(self.E, "FP_PATH", self.d / FP_NAME)]
        if hasattr(self.E, "MODEL_FILES_SHA256"):
            ps.append(mock.patch.object(self.E, "MODEL_FILES_SHA256", self.pins))
        return ps

    def load(self):
        ps = self.patched()
        for p in ps:
            p.start()
        try:
            return self.E.load_head()
        finally:
            for p in ps:
                p.stop()

    # ---- control: the untouched fixture loads and is returned unchanged ----
    def test_untouched_model_files_load(self):
        h = self.load()
        ref = fixture_head()
        self.assertEqual(sorted(h), sorted(ref))
        for k in ref:
            self.assertEqual(h[k].tobytes(), np.asarray(ref[k]).tobytes(), k)

    # ---- the reported defect ----
    def test_replaced_head_with_same_keys_and_shapes_is_refused(self):
        other = fixture_head(seed=999)                       # another head (e.g. an older one): same keys, same shapes
        np.savez(self.d / HEAD_NAME, **other)
        with self.assertRaises(SystemExit) as cm:
            self.load()
        self.assertIn(HEAD_NAME, str(cm.exception.code))

    def test_one_flipped_byte_in_the_head_file_is_refused(self):
        b = bytearray((self.d / HEAD_NAME).read_bytes())
        b[len(b) // 2] ^= 0x01
        (self.d / HEAD_NAME).write_bytes(bytes(b))
        with self.assertRaises(SystemExit):
            self.load()

    def test_edited_model_info_is_refused(self):
        info = json.loads((self.d / INFO_NAME).read_text(encoding="utf-8"))
        info["training"]["c_term_amide_training_mean"] = 0.5
        (self.d / INFO_NAME).write_text(json.dumps(info, indent=1), encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.load()

    def test_replaced_fingerprint_file_is_refused(self):
        np.savez(self.d / FP_NAME, seqs=np.array(["ACDEFGHIKLMNPQR"] * 3), vectors=np.ones((3, 1152), dtype=np.float32))
        with self.assertRaises(SystemExit):
            self.load()

    def test_missing_file_is_refused(self):
        (self.d / FP_NAME).unlink()
        with self.assertRaises(SystemExit):
            self.load()

    # ---- cross-check head <-> MODEL_INFO even when the pins were (re)generated for the altered files ----
    def test_head_arrays_that_contradict_model_info_are_refused_even_with_matching_pins(self):
        if not hasattr(self.E, "check_model_files"):
            self.fail("no check_model_files in the code under test")
        bad_head = fixture_head()
        bad_head["c_term_neutral"] = np.array(0.25)            # head says 0.25, MODEL_INFO says the training mean 0.7177
        bad_head["coef"] = bad_head["coef"][:-1]               # wrong length
        pins = write_model_dir(self.d, head=bad_head, info=fixture_info(fixture_head()))
        problems = self.E.check_model_files(model_dir=self.d, pins=pins)
        text = "\n".join(problems)
        self.assertIn("coef", text)
        self.assertIn("c_term_neutral", text)

    def test_consistent_files_have_no_problems(self):
        if not hasattr(self.E, "check_model_files"):
            self.fail("no check_model_files in the code under test")
        self.assertEqual(self.E.check_model_files(model_dir=self.d, pins=self.pins), [])


class FakeEmbedder:
    """Stand-in for the ESM-C encoder (needs torch + 2.3 GB weights): a deterministic random vector per sequence. Only the DOWNSTREAM logic of score() is exercised."""
    instances = 0

    def __init__(self, esmc_dir, device="auto"):
        FakeEmbedder.instances += 1
        self.dev = "cpu"

    def embed(self, seqs, batch=16):
        out = np.zeros((len(seqs), 1152), dtype=np.float32)
        for i, q in enumerate(seqs):
            out[i] = np.random.RandomState(int(hashlib.sha256(q.encode()).hexdigest()[:8], 16)).randn(1152)
        return out


def run_score(var, model_dir, pins, rows):
    E = L.load(var)["score_esmc_head"]
    ps = [mock.patch.object(E, "HEAD_PATH", Path(model_dir) / HEAD_NAME), mock.patch.object(E, "Embedder", FakeEmbedder),
          mock.patch.object(E, "fingerprint_ok", lambda emb, thr=0.9999: (1.0, True))]
    if hasattr(E, "MODEL_FILES_SHA256"):
        ps.append(mock.patch.object(E, "MODEL_FILES_SHA256", pins))
    for p in ps:
        p.start()
    try:
        return E.score(rows, "unused", "cpu", 16, True, quiet=True, checked=True)
    finally:
        for p in ps:
            p.stop()


class ScoreWithFakeEncoder(unittest.TestCase):
    """score() with the encoder replaced: results identical to the baseline on valid input; a replaced head stops the run before the encoder is even created."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.pins = write_model_dir(self.d)
        rng = random.Random(3052)
        self.rows = []
        for i in range(30):
            q = "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(rng.randint(8, 30)))
            self.rows.append({"id": f"r{i}", "sequence": q, "c_term": rng.choice(["amide", "free", "unknown"])})
        self.rows += [dict(self.rows[3], id="dup_same"), dict(self.rows[4], id="dup_other_cterm", c_term="free" if self.rows[4]["c_term"] != "free" else "amide")]

    def tearDown(self):
        self.tmp.cleanup()

    def test_scores_identical_to_baseline(self):
        sb, fb, mb = run_score("baseline", self.d, self.pins, self.rows)
        sn, fn, mn = run_score("next", self.d, self.pins, self.rows)
        self.assertEqual(float(np.max(np.abs(sb - sn))), 0.0)
        self.assertEqual((sb.tobytes(), fb.tobytes()), (sn.tobytes(), fn.tobytes()))
        self.assertEqual(mb, mn)
        self.assertEqual(sn[len(self.rows) - 2], sn[3])      # identical (sequence, c_term) rows: identical score

    def test_replaced_head_stops_before_the_encoder_is_created(self):
        np.savez(self.d / HEAD_NAME, **fixture_head(seed=4242))      # another head, same keys and shapes; pins and MODEL_INFO unchanged
        FakeEmbedder.instances = 0
        with self.assertRaises(SystemExit):
            run_score(L.variant(), self.d, self.pins, self.rows)
        self.assertEqual(FakeEmbedder.instances, 0)


def skipped_line():
    return (f"SKIPPED: test_f305_head.RealSmallFiles (both tests): the review-copy model folder was not found: {REVIEW_MODEL}. "
            "The pinned MODEL_FILES_SHA256 were NOT re-checked against the real head / fingerprint files on this machine "
            "(only against the model/ lines of SHA256SUMS.txt, see PinsMatchManifest).")


class RealSmallFiles(unittest.TestCase):
    """Read-only look at the delivered pack's three small model files (review copy): the pinned hashes and the head<->MODEL_INFO cross-check must accept them.
    Round 2 (verifier nit): when the review copy is not on this machine the class used to be skipped silently (unittest prints only 's' / 'OK (skipped=2)');
    it now prints an explicit SKIPPED line with the reason to stderr and raises SkipTest with the same text."""

    @classmethod
    def setUpClass(cls):
        if not REVIEW_MODEL.is_dir():
            print(skipped_line(), file=sys.stderr, flush=True)
            raise unittest.SkipTest(skipped_line())

    def test_delivered_small_files_pass_the_check(self):
        E = L.under_test()["score_esmc_head"]
        if not hasattr(E, "check_model_files"):
            self.fail("no check_model_files in the code under test")
        self.assertEqual(E.check_model_files(model_dir=REVIEW_MODEL), [])

    def test_delivered_head_with_one_byte_changed_is_refused(self):
        E = L.under_test()["score_esmc_head"]
        if not hasattr(E, "check_model_files"):
            self.fail("no check_model_files in the code under test")
        with tempfile.TemporaryDirectory() as t:
            for n in (HEAD_NAME, FP_NAME, INFO_NAME):
                (Path(t) / n).write_bytes((REVIEW_MODEL / n).read_bytes())
            self.assertEqual(E.check_model_files(model_dir=t), [])
            b = bytearray((Path(t) / HEAD_NAME).read_bytes())
            b[-5] ^= 0x01
            (Path(t) / HEAD_NAME).write_bytes(bytes(b))
            self.assertTrue(any(HEAD_NAME in x for x in E.check_model_files(model_dir=t)))


class PinsMatchManifest(unittest.TestCase):
    """Round 2 (verifier nit): the pins in the code must equal the model/ lines of the pack's SHA256SUMS.txt. Always runs (needs no real file), so a pin that is regenerated
    without the manifest (or the other way round) is caught on any machine."""

    def test_model_pins_equal_the_model_lines_of_sha256sums(self):
        E = L.under_test()["score_esmc_head"]
        if not hasattr(E, "MODEL_FILES_SHA256"):
            self.fail("no MODEL_FILES_SHA256 in the code under test")
        sums = (L.PKG[L.variant()] / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        lines = {}
        for ln in sums:
            if ln.strip():
                h, rel = ln.split("  ", 1)
                if rel.startswith("model/"):
                    lines[rel[len("model/"):]] = h
        self.assertEqual(lines, E.MODEL_FILES_SHA256)

    def test_the_loud_skip_prints_a_skipped_line_when_the_review_copy_is_absent(self):
        here = sys.modules[__name__]
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as t, mock.patch.object(here, "REVIEW_MODEL", Path(t) / "absent-review-copy" / "model"), contextlib.redirect_stderr(buf):
            with self.assertRaises(unittest.SkipTest) as cm:
                RealSmallFiles.setUpClass()
        out = buf.getvalue()
        self.assertTrue(out.startswith("SKIPPED:"), out)
        self.assertIn("absent-review-copy", out)
        self.assertIn("NOT re-checked", out)
        self.assertEqual(out.strip(), str(cm.exception))


if __name__ == "__main__":
    unittest.main()
