"""Shared helpers for the mic-area tests.  numpy only; fictional data only; nothing is written
outside a throw-away temp directory.

Two trees are compared:
  BASE_TREE  new_versions/_baseline/mic_predictor      (never edited)
  WORK_TREE  new_versions/mic_predictor_next           (the fixed working copy)

`MIC_VARIANT=base|fixed` (default fixed) selects which tree the *repro* tests exercise, so the
same test file can be run against the baseline (must FAIL) and against the fix (must PASS).
Regression tests load both trees side by side and ignore MIC_VARIANT.

A throw-away "pack" is assembled in a temp dir: the tree's tracked files + fictional full-mode
weights generated here (seeded) + the real light_model.npz read from the read-only review copy
(only for light-mode before/after comparisons; never copied anywhere permanent, never committed).
Set MIC_REVIEW_PACK to relocate the review copy; light-mode tests are skipped if it is absent.
"""
import atexit
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NEW_VERSIONS = HERE.parents[1]
BASE_TREE = NEW_VERSIONS / "_baseline" / "mic_predictor"
WORK_TREE = NEW_VERSIONS / "mic_predictor_next"
REVIEW_PACK = Path(os.environ.get(
    "MIC_REVIEW_PACK", "review_pack_not_set"))
VARIANT = os.environ.get("MIC_VARIANT", "fixed")
TREES = {"base": BASE_TREE, "fixed": WORK_TREE}
AA = "ACDEFGHIKLMNPQRSTVWY"
HAVE_LIGHT = (REVIEW_PACK / "code" / "light_model.npz").is_file()
needs_light = unittest.skipUnless(HAVE_LIGHT, "review copy with light_model.npz not available")

_TMP = tempfile.mkdtemp(prefix="mic_tests_")
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)
_PACKS = {}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- module loading
def load_module(path, name):
    """Import one file under a unique module name (no sys.modules clash between variants)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_cli(pack):
    """Import code/predict_new_peptides.py of a pack (its sibling imports resolve inside that pack)."""
    for stale in ("peptide_features", "offline_encoders"):
        sys.modules.pop(stale, None)
    saved = list(sys.path)
    try:
        module = load_module(pack / "code" / "predict_new_peptides.py", "cli_" + pack.name)
    finally:
        sys.path[:] = saved
        for stale in ("peptide_features", "offline_encoders"):
            sys.modules.pop(stale, None)
    return module


def load_features(pack):
    return load_module(pack / "code" / "peptide_features.py", "pf_" + pack.name)


# --------------------------------------------------------------------------- fictional data
def fictional_sequences(n, seed=20261209, lo=10, hi=20):
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < n:
        s = "".join(rng.choice(list(AA), int(rng.integers(lo, hi + 1))))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def fake_weights(seed=7, families=12, ref_n=490):
    """Fictional full-mode weights with the real key names/shapes; references are the empirical
    score distribution of a fictional reference population (so in-range / beyond-range cases exist)."""
    rng = np.random.default_rng(seed)
    dims = {"esmc": 1152, "pepbert": 320, "prott5": 1024, "phys": 28}
    mean_w = {"phys_rank_intercept": np.float64(0.0)}
    thr_w = {"threshold_intercept": np.float64(0.2)}
    for key, d in dims.items():
        mean_w[key + "_mean"] = rng.normal(0, 0.5, d)
        mean_w[key + "_scale"] = rng.uniform(0.5, 1.5, d)
        mean_w[key + "_phys_rank_coef"] = rng.normal(0, 0.05, d)
        thr_w[key + "_threshold_coef"] = rng.normal(0, 0.02, d)
    mean_w["pca_components"] = rng.normal(0, 0.2, (32, 1152)).astype(np.float32)
    mean_w["pca_mean"] = rng.normal(0, 0.5, 1152).astype(np.float32)
    mean_w["pca_scale"] = rng.uniform(0.5, 1.5, 32).astype(np.float32)
    for s in (104729, 130363):
        mean_w[f"s{s}_channel_weight"] = rng.normal(0, 0.1, (16, 36)).astype(np.float32)
        mean_w[f"s{s}_channel_bias"] = rng.normal(0, 0.1, 16).astype(np.float32)
        mean_w[f"s{s}_readout_weight"] = rng.normal(0, 0.1, (1, 17)).astype(np.float32)
        mean_w[f"s{s}_readout_bias"] = rng.normal(0, 0.01, 1).astype(np.float32)
    fam = {"format_version": np.int64(1), "family_residual": rng.normal(0, 0.3, families)}
    for key, d in dims.items():
        fam[key + "_center"] = mean_w[key + "_mean"] + rng.normal(0, 0.05, d)
        fam[key + "_scale"] = mean_w[key + "_scale"].copy()
        fam[key + "_prototypes"] = rng.normal(0, 0.1, (families, d))
    fam["base_reference"] = np.zeros(ref_n)
    thr_w["phys_rank_reference"] = np.zeros(ref_n)
    thr_w["threshold_reference"] = np.zeros(ref_n)
    # fictional reference population -> reference = sorted raw scores (like the real exports)
    mean_api = load_module(BASE_TREE / "model" / "mean_ranker.py", "mean_ranker_ref")
    pop_seq = fictional_sequences(ref_n, seed=seed + 1)
    pf = load_module(BASE_TREE / "code" / "peptide_features.py", "pf_ref")
    phys = np.vstack([pf.describe(s, "free")[0] for s in pop_seq])
    blocks, residues = _blocks_from(rng, pop_seq, mean_w, spread=1.0)
    raw = mean_api.score_numpy(residues, blocks, phys, mean_w)["mean_mean2"]
    traw = np.full(len(phys), float(thr_w["threshold_intercept"]))
    for key, block in zip(dims, [*blocks, phys]):
        traw += ((np.asarray(block, float) - mean_w[key + "_mean"]) / mean_w[key + "_scale"]) @ thr_w[key + "_threshold_coef"]
    fam["base_reference"] = np.sort(raw)
    # The teacher reference is a DIFFERENT distribution from the family base reference (shifted by
    # 0.75 sd; the real files keep separate arrays), so a row can lie beyond one but not the other.
    thr_w["phys_rank_reference"] = np.sort(raw) + 0.75 * raw.std()
    thr_w["threshold_reference"] = np.sort(traw)
    return mean_w, thr_w, fam


def _blocks_from(rng, seqs, mean_w, spread):
    """Fictional pooled blocks + residue matrices; pooled ESM-C = mean of the residue matrix."""
    residues = []
    for s in seqs:
        h = mean_w["esmc_mean"] + spread * mean_w["esmc_scale"] * rng.normal(0, 1, (len(s), 1152))
        residues.append(h.astype(np.float32))
    esmc = np.vstack([h.mean(axis=0) for h in residues]).astype(np.float64)
    pep = mean_w["pepbert_mean"] + spread * mean_w["pepbert_scale"] * rng.normal(0, 1, (len(seqs), 320))
    pro = mean_w["prott5_mean"] + spread * mean_w["prott5_scale"] * rng.normal(0, 1, (len(seqs), 1024))
    return [esmc, pep, pro], residues


_WEIGHTS = {}


def weights():
    if "w" not in _WEIGHTS:
        _WEIGHTS["w"] = fake_weights()
    return _WEIGHTS["w"]


def fictional_inputs(pack, n, seed=1, spread=1.0, forms=("free", "AMD")):
    """Fictional (blocks, residues, phys, seqs, forms) for score_many; spread scales the feature spread."""
    mean_w, _, _ = weights()
    pf = load_features(pack)
    seqs = fictional_sequences(n, seed=seed + 100)
    fms = [forms[i % len(forms)] for i in range(n)]
    phys = np.vstack([pf.describe(s, f)[0] for s, f in zip(seqs, fms)])
    rng = np.random.default_rng(seed)
    blocks, residues = _blocks_from(rng, seqs, mean_w, spread)
    return blocks, residues, phys, seqs, fms


# --------------------------------------------------------------------------- throw-away packs
def build_pack(variant):
    """Assemble (once per process) a throw-away pack for 'base' or 'fixed'. Returns its Path."""
    if variant in _PACKS:
        return _PACKS[variant]
    dest = Path(_TMP) / variant / "pack"
    shutil.copytree(TREES[variant], dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    mean_w, thr_w, fam = weights()
    np.savez(dest / "model" / "mean_scorer.npz", **mean_w)
    np.savez(dest / "model" / "threshold_addon.npz", **thr_w)
    np.savez(dest / "model" / "family_correction.npz", **fam)
    if HAVE_LIGHT:
        shutil.copyfile(REVIEW_PACK / "code" / "light_model.npz", dest / "code" / "light_model.npz")
    _PACKS[variant] = dest
    return dest


def fake_model_hashes(pack):
    """Fingerprints of the fictional weight files in `pack/model` for monkeypatching MODEL_SHA256."""
    return {name: sha256(pack / "model" / name)
            for name in ("mean_scorer.npz", "threshold_addon.npz", "family_correction.npz", "equal_logistic.json")}


def load_model(pack, patch_hashes=True):
    """Import model/model.py of a pack; MODEL_SHA256 is patched to the fictional weights' hashes
    (test only: the shipped constants are the hashes of the real weights)."""
    module = load_module(pack / "model" / "model.py", "model_" + pack.parent.name + str(id(pack)))
    if patch_hashes:
        patched = dict(module.MODEL_SHA256)
        patched.update(fake_model_hashes(pack))
        module.MODEL_SHA256 = patched
    return module


def run_cli(pack, args, expect=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(pack / "code" / "predict_new_peptides.py"), *map(str, args)],
                            capture_output=True, text=True, encoding="utf-8", env=env, cwd=str(pack))
    if expect is not None and result.returncode != expect:
        raise AssertionError(f"exit {result.returncode} (wanted {expect}): {result.stderr}")
    return result



def write_tsv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    return path


def parse_tsv(text):
    lines = text.rstrip("\n").split("\n")
    head = lines[0].split("\t")
    return head, [dict(zip(head, ln.split("\t"))) for ln in lines[1:]]


# --------------------------------------------------------------------------- stubs (tests only)
def rankdata(a):
    """numpy stand-in for scipy.stats.rankdata (average ranks)."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _importable(name):
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False


def kernel_stand_ins(leaky=False):
    """numpy-only stand-ins for what code/training/kernels.py imports (scipy.linalg.eigh, scipy.stats.spearmanr,
    sklearn GroupKFold and StandardScaler), for `mock.patch.dict(sys.modules, kernel_stand_ins())` while that file
    is imported. GroupKFold deals the groups round-robin; with leaky=True one validation row of every fold is also
    left in the training part (a deliberately broken splitter, to trigger the inner-fold leak guard)."""
    import types

    class GroupKFold:
        def __init__(self, n_splits=5):
            self.n = n_splits

        def split(self, x, groups=None):
            groups = np.asarray(groups).tolist()
            slot = {g: i % self.n for i, g in enumerate(dict.fromkeys(groups))}
            fold = np.array([slot[g] for g in groups])
            for f in range(self.n):
                va, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
                yield (np.union1d(tr, va[:1]) if leaky else tr), va

    class StandardScaler:
        def fit(self, x):
            x = np.asarray(x, dtype=float)
            sd = x.std(axis=0)
            self.mean_, self.scale_ = x.mean(axis=0), np.where(sd > 0, sd, 1.0)
            return self

        def transform(self, x):
            return (np.asarray(x, dtype=float) - self.mean_) / self.scale_

    def eigh(a, check_finite=True):
        return np.linalg.eigh(a)

    def spearmanr(a, b):
        return types.SimpleNamespace(statistic=float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]))

    mods = {name: types.ModuleType(name) for name in
            ("scipy", "scipy.linalg", "scipy.stats", "sklearn", "sklearn.model_selection", "sklearn.preprocessing")}
    mods["scipy.linalg"].eigh = eigh
    mods["scipy.stats"].spearmanr, mods["scipy.stats"].rankdata = spearmanr, rankdata
    mods["sklearn.model_selection"].GroupKFold = GroupKFold
    mods["sklearn.preprocessing"].StandardScaler = StandardScaler
    mods["scipy"].linalg, mods["scipy"].stats = mods["scipy.linalg"], mods["scipy.stats"]
    mods["sklearn"].model_selection, mods["sklearn"].preprocessing = mods["sklearn.model_selection"], mods["sklearn.preprocessing"]
    return mods


def install_stat_stubs():
    """Minimal scipy / sklearn stand-ins so replay_math / replay_check can be imported with numpy only.
    The stubs implement just the functions those files call at import or in the tested paths.
    A package that is already imported (a real one, or the stand-in of an earlier call) or that can be imported
    is left alone: a real scipy / sklearn is never shadowed."""
    import types

    class _GroupKFold:                      # only used by group_folds(seed=None); not exercised here
        def __init__(self, n): self.n = n

        def split(self, *a, **k): raise NotImplementedError("stub GroupKFold")

    def _unavailable(*a, **k): raise NotImplementedError("stub: not available without scipy/sklearn")

    scipy = types.ModuleType("scipy")
    stats = types.ModuleType("scipy.stats")
    stats.rankdata, stats.spearmanr = rankdata, _unavailable
    scipy.stats = stats
    sklearn = types.ModuleType("sklearn")
    ms = types.ModuleType("sklearn.model_selection")
    ms.GroupKFold = _GroupKFold
    metrics = types.ModuleType("sklearn.metrics")
    metrics.roc_auc_score = _unavailable
    sklearn.model_selection, sklearn.metrics = ms, metrics
    for package, parts in (("scipy", {"scipy": scipy, "scipy.stats": stats}),
                           ("sklearn", {"sklearn": sklearn, "sklearn.model_selection": ms, "sklearn.metrics": metrics})):
        if package not in sys.modules and not _importable(package):
            sys.modules.update(parts)
