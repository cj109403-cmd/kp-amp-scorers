"""F-207: the CLI and model.py must verify the files they run against fingerprints before scoring/output.

Run (numpy only):
    python -B tests/mic/test_f207.py                           # fixed copy: all must pass
    set MIC_VARIANT=base && python -B tests/mic/test_f207.py   # baseline: the Repro tests must FAIL
Tampering happens only in throw-away copies of the temp pack; the real light_model.npz (read-only review copy)
is the only real weight file used and is never modified or committed.
"""
import itertools
import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _support as S  # noqa: E402

SEQS = S.fictional_sequences(5, seed=41)
_COUNTER = itertools.count()


def tampered_copy(variant):
    dest = Path(S._TMP) / f"tamper_{variant}_{next(_COUNTER)}"
    shutil.copytree(S.build_pack(variant), dest)
    return dest


def append_comment(path):
    with open(path, "ab") as f:
        f.write(b"\n# edited after packaging\n")


def light_run(pack, name="in.tsv"):
    p = S.write_tsv(pack / name, ["id", "seq", "form"], [(f"p{i}", s, ("free", "AMD")[i % 2]) for i, s in enumerate(SEQS)])
    return S.run_cli(pack, ["--mode", "light", "--input", p])


class Repro(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.variant = S.VARIANT

    def assertRejected(self, res, what):
        self.assertNotEqual(res.returncode, 0, f"{what}: tampered pack was accepted:\n{res.stdout[:200]}")
        self.assertEqual(res.stdout, "", what)
        self.assertIn(what, res.stderr)

    @S.needs_light
    def test_intact_pack_runs(self):
        res = light_run(tampered_copy(self.variant))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(len(res.stdout.strip().split("\n")), len(SEQS) + 1)

    @S.needs_light
    def test_compatible_but_different_light_weights_rejected(self):
        pack = tampered_copy(self.variant)
        with np.load(pack / "code" / "light_model.npz", allow_pickle=False) as f:
            w = dict(f)
        w["rank_bias"] = np.float64(float(w["rank_bias"]) + 0.5)        # same keys, same shapes, finite outputs
        np.savez(pack / "code" / "light_model.npz", **w)
        self.assertRejected(light_run(pack), "light_model.npz")

    @S.needs_light
    def test_edited_code_files_rejected(self):
        for name in ("peptide_features.py", "synth_qc.py", "offline_encoders.py", "predict_new_peptides.py"):
            pack = tampered_copy(self.variant)
            append_comment(pack / "code" / name)
            self.assertRejected(light_run(pack), name)

    @S.needs_light
    def test_unlisted_file_or_missing_manifest_rejected(self):
        pack = tampered_copy(self.variant)
        man = pack / "SHA256SUMS.txt"
        man.write_text("".join(ln + "\n" for ln in man.read_text(encoding="utf-8").splitlines()
                               if not ln.endswith("code/light_model.npz")), encoding="utf-8", newline="\n")
        self.assertRejected(light_run(pack), "light_model.npz")
        pack = tampered_copy(self.variant)
        (pack / "SHA256SUMS.txt").unlink()
        res = light_run(pack)
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(res.stdout, "")

    def test_model_modules_are_fingerprinted(self):
        for name in ("mean_ranker.py", "family_corrector.py", "calibration.py"):
            pack = tampered_copy(self.variant)
            append_comment(pack / "model" / name)
            model = S.load_model(pack)
            blocks, residues, phys, _, _ = S.fictional_inputs(pack, 6, seed=9)
            with self.assertRaises(ValueError, msg=name) as ctx:
                model.score_many(blocks, residues, phys)
            self.assertIn(name, str(ctx.exception))

    def test_intact_pack_scores(self):
        pack = tampered_copy(self.variant)
        model = S.load_model(pack)
        blocks, residues, phys, _, _ = S.fictional_inputs(pack, 6, seed=9)
        out = model.score_many(blocks, residues, phys)
        self.assertEqual(len(out["p16"]), 6)

    def test_runtime_file_lists_and_manifest_check(self):
        pack = tampered_copy(self.variant)
        cli = S.load_cli(pack)
        light, cache, full = (cli.runtime_files(m) for m in ("light", "cache", "full"))
        self.assertIn("code/light_model.npz", light)
        self.assertNotIn("model/model.py", light)
        self.assertIn("model/model.py", cache)
        self.assertIn("cache/residues.npz", cache)
        self.assertIn("model/model.py", full)
        self.assertNotIn("cache/residues.npz", full)
        for names in (light, cache, full):
            for must in ("code/predict_new_peptides.py", "code/peptide_features.py", "code/synth_qc.py", "code/offline_encoders.py"):
                self.assertIn(must, names)
        cli.ROOT = pack
        cli.verify_package(["model/model.py", "code/peptide_features.py"])          # intact: passes
        append_comment(pack / "model" / "model.py")
        with self.assertRaises(ValueError) as ctx:
            cli.verify_package(["model/model.py"])
        self.assertIn("model/model.py", str(ctx.exception))


class Invariants(unittest.TestCase):
    """The shipped fingerprints must describe the files of the tree they ship in."""

    def test_manifest_lines_match_files_present(self):
        tree = S.TREES[S.VARIANT]
        checked = 0
        for line in (tree / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            digest, path = line.split("  ", 1)
            if (tree / path).is_file():
                self.assertEqual(S.sha256(tree / path), digest, path)
                checked += 1
        self.assertGreater(checked, 30)

    def test_model_constants_match_files_present(self):
        tree = S.TREES[S.VARIANT]
        constants = S.load_module(tree / "model" / "model.py", "model_inv").MODEL_SHA256
        for name in ("mean_ranker.py", "family_corrector.py", "calibration.py", "equal_logistic.json"):
            self.assertIn(name, constants)
            self.assertEqual(S.sha256(tree / "model" / name), constants[name], name)


class Regression(unittest.TestCase):
    @S.needs_light
    def test_intact_light_run_identical_to_baseline(self):
        base, fixed = tampered_copy("base"), tampered_copy("fixed")
        old = light_run(base, "reg.tsv").stdout.split("\n")
        res = light_run(fixed, "reg.tsv")
        self.assertEqual(res.returncode, 0, res.stderr)
        new = res.stdout.split("\n")
        self.assertEqual(len(old), len(new))
        for o, n in zip(old, new):
            if o:
                self.assertEqual(o, "\t".join(n.split("\t")[:len(o.split("\t"))]))

    def test_score_many_identical_to_baseline(self):
        base, fixed = S.build_pack("base"), S.build_pack("fixed")
        mb, mf = S.load_model(base), S.load_model(fixed)
        blocks, residues, phys, _, _ = S.fictional_inputs(base, 30, seed=15, spread=1.5)
        a, b = mb.score_many(blocks, residues, phys), mf.score_many(blocks, residues, phys)
        for k in ("rank_score", "threshold_score", "p16"):
            self.assertEqual(float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
