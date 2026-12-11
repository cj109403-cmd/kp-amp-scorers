"""[h3pack][release-prep] SHA256SUMS.txt of the pack under test must describe the pack's files as they are now.
Background (round 2): the first round changed seven pack files (README.md, docs/HEMOPI2.md, five code/*.py) but left SHA256SUMS.txt as it was, so check_install.py step 1
("package files match SHA256SUMS.txt") could not pass on an assembled pack. The checks below mirror that step (same parsing, same sha256_file) without running check_install.main().
Not part of the pack (so not in the manifest): NEXT_VERSION_NOTE.md, doc_addenda/, _handoff_dir/ (working-copy notes / the old hand-off record) and SHA256SUMS.txt itself.
The two model .npz files are not in this working copy (unchanged; they are copied in from the delivered pack when the next version is assembled); their lines stay in the manifest.
H3_VARIANT=next (default) | baseline: the checks hold for both; the stale manifest was a property of the working copy before regeneration.
numpy / stdlib only; no real file is read except, if the review copy is present, the two small model files, which are copied into a temporary folder and nowhere else.
"""
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import h3pack_loader as L
from test_f305_head import REVIEW_MODEL

ABSENT_OK = {"model/h3_esmc_head_v1.npz", "model/esmc_fingerprint.npz"}
NOT_IN_PACK_TOP = {"NEXT_VERSION_NOTE.md", "SHA256SUMS.txt"}
NOT_IN_PACK_DIRS = {"doc_addenda", "_handoff_dir"}


def read_manifest(pkg):
    out = []
    for ln in (Path(pkg) / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            h, rel = ln.split("  ", 1)
            out.append((h, rel))
    return out


def check_install_step1(pkg, C):
    """Line-for-line the logic of check_install.py step 1 (returns the list `bad`)."""
    sums = Path(pkg) / "SHA256SUMS.txt"
    bad = []
    for ln in sums.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            h, rel = ln.split("  ", 1)
            if not (Path(pkg) / rel).is_file() or C.sha256_file(Path(pkg) / rel) != h:
                bad.append(rel)
    return bad


def pack_files(pkg):
    pkg = Path(pkg)
    out = set()
    for p in pkg.rglob("*"):
        if p.is_file():
            rel = p.relative_to(pkg).as_posix()
            if rel in NOT_IN_PACK_TOP or rel.split("/")[0] in NOT_IN_PACK_DIRS or "__pycache__" in rel:
                continue
            out.add(rel)
    return out


class Manifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pkg = L.PKG[L.variant()]
        cls.C = L.under_test()["h3_common"]

    def test_file_format(self):
        raw = (self.pkg / "SHA256SUMS.txt").read_bytes()
        self.assertNotIn(b"\r", raw)
        self.assertTrue(raw.endswith(b"\n"))
        lines = raw.decode("utf-8").splitlines()
        for ln in lines:
            self.assertRegex(ln, r"^[0-9a-f]{64}  [^ ]+$")
        rels = [ln.split("  ", 1)[1] for ln in lines]
        self.assertEqual(rels, sorted(rels))
        self.assertEqual(len(rels), len(set(rels)))

    def test_it_lists_exactly_the_pack_files(self):
        listed = {rel for _, rel in read_manifest(self.pkg)}
        self.assertEqual(listed, pack_files(self.pkg) | ABSENT_OK, "a file was added/removed without regenerating SHA256SUMS.txt")

    def test_check_install_step1_fails_only_for_the_two_model_files_that_are_not_in_the_working_copy(self):
        bad = check_install_step1(self.pkg, self.C)
        self.assertLessEqual(set(bad), ABSENT_OK, f"files that differ from SHA256SUMS.txt: {sorted(set(bad) - ABSENT_OK)}")
        for rel in set(bad):
            self.assertFalse((self.pkg / rel).exists(), rel)            # 'bad' because absent, never because the bytes differ

    def test_the_mirror_is_faithful_to_check_install(self):
        src = (self.pkg / "code" / "check_install.py").read_text(encoding="utf-8")
        for needle in ('sums = PKG / "SHA256SUMS.txt"', 'h, rel = ln.split("  ", 1)', 'if not (PKG / rel).is_file() or C.sha256_file(PKG / rel) != h:'):
            self.assertIn(needle, src)

    def test_the_model_lines_are_the_pinned_hashes(self):
        E = L.under_test()["score_esmc_head"]
        if not hasattr(E, "MODEL_FILES_SHA256"):
            self.skipTest("this variant has no pinned model hashes (baseline)")
        lines = {rel[len("model/"):]: h for h, rel in read_manifest(self.pkg) if rel.startswith("model/")}
        self.assertEqual(lines, E.MODEL_FILES_SHA256)


class AssembledCopy(unittest.TestCase):
    """Assemble the pack the way the hand-over does (working-copy files + the two unchanged model .npz from the delivered pack) in a TEMPORARY folder and run the step-1 logic on it."""

    @classmethod
    def setUpClass(cls):
        if not (REVIEW_MODEL / "h3_esmc_head_v1.npz").is_file() or not (REVIEW_MODEL / "esmc_fingerprint.npz").is_file():
            msg = (f"SKIPPED: test_release_manifest.AssembledCopy: the review-copy model folder (or its .npz files) was not found: {REVIEW_MODEL}. "
                   "The manifest was NOT checked against an assembled copy on this machine (the other manifest tests still ran).")
            print(msg, file=sys.stderr, flush=True)
            raise unittest.SkipTest(msg)

    def test_step1_passes_and_the_model_check_agrees(self):
        pkg = L.PKG[L.variant()]
        C = L.under_test()["h3_common"]
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "pack"
            for _, rel in read_manifest(pkg):
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                src = pkg / rel
                if not src.is_file():                       # the two model .npz: from the delivered pack (read-only source, copied into the temp folder only)
                    src = REVIEW_MODEL / rel[len("model/"):]
                shutil.copyfile(src, dst)
            shutil.copyfile(pkg / "SHA256SUMS.txt", root / "SHA256SUMS.txt")
            self.assertEqual(check_install_step1(root, C), [])
            E = L.under_test()["score_esmc_head"]
            if hasattr(E, "check_model_files"):
                self.assertEqual(E.check_model_files(model_dir=root / "model"), [])


if __name__ == "__main__":
    unittest.main()
