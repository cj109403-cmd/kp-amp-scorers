"""Shared fixtures: fictional peptides, a fictional mini model folder, small helpers.

Nothing here reads project data. Peptides come from a seeded generator over the 20 standard
letters; the model folder holds random bytes (or tiny synthetic tables) written under tmp_path.
"""

import hashlib
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pytest

AA20 = "ACDEFGHIKLMNPQRSTVWY"

# the nine model files that the scorer loads, relative to the model folder
MODEL_FILES = (
    "LORA_CONFIG.json",
    "reference_stats.json",
    "bmf/bmf_v1.npz",
    *(f"lora/lora_s{seed}_e{epoch}.pt" for seed in (101, 102) for epoch in (3, 4, 5)),
)

HF_ENV_NAMES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "TOKENIZERS_PARALLELISM")


@pytest.fixture(autouse=True)
def _restore_hf_environment(monkeypatch):
    """Undo what ``cli.main`` does to the process environment (it sets four variables with setdefault)."""
    for name in HF_ENV_NAMES:
        monkeypatch.setenv(name, "placeholder")  # makes monkeypatch remember "was unset"
        monkeypatch.delenv(name)


@pytest.fixture
def peptides():
    """Factory ``peptides(n, lo=8, hi=50, seed=0)``: n random fictional peptides of length lo..hi."""

    def make(n, lo=8, hi=50, seed=0):
        rng = random.Random(seed)
        return ["".join(rng.choices(AA20, k=rng.randint(lo, hi))) for _ in range(n)]

    return make


@pytest.fixture
def write_file(tmp_path):
    """Factory ``write_file(text, name=None, encoding="utf-8")``: write text as given (no newline translation)."""
    counter = itertools.count(1)

    def write(text, name=None, encoding="utf-8"):
        path = tmp_path / (name or f"file{next(counter)}.txt")
        with open(path, "w", encoding=encoding, newline="") as f:
            f.write(text)
        return path

    return write


@pytest.fixture
def model_files():
    """The nine model file names, relative to the model folder."""
    return MODEL_FILES


@pytest.fixture
def flip_byte():
    """Function that changes one byte in the middle of a file."""

    def flip(path):
        path = Path(path)
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0x01
        path.write_bytes(bytes(data))

    return flip


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def synthetic_bmf_params(n_emb, n_b3, seed=0, dtype="float32"):
    """Arrays shaped like ``model/bmf/bmf_v1.npz`` with random values."""
    rng = np.random.default_rng(seed)
    n = n_emb + n_b3
    return {
        "n_features": np.array(n),
        "scaler_mean": rng.normal(size=n),
        "scaler_scale": rng.uniform(0.5, 2.0, size=n),
        "coef": rng.normal(scale=0.1, size=(1, n)),
        "coef_dtype": np.array(dtype),
        "intercept": rng.normal(size=1),
        "intercept_dtype": np.array(dtype),
    }


@pytest.fixture
def bmf_params():
    """Factory ``bmf_params(n_emb, n_b3, seed=0, dtype="float32")`` for a synthetic BMF parameter dict."""
    return synthetic_bmf_params


@pytest.fixture
def make_pack():
    """Factory ``make_pack(root, seed=101, loadable=False)`` for a fictional mini pack.

    Layout: ``root/SHA256SUMS.txt`` and ``root/model/{LORA_CONFIG.json, reference_stats.json,
    bmf/bmf_v1.npz, lora/lora_s{101,102}_e{3,4,5}.pt}``. By default every model file is random bytes;
    with ``loadable=True`` the three tables are valid (tiny, synthetic) and only the checkpoints are
    random bytes. The manifest also lists two non-model files with bogus hashes, which must be ignored.
    """

    def build(root, seed=101, loadable=False):
        rng = random.Random(seed)
        root = Path(root)
        lines = [f"{'0' * 64}  README.md", f"{'1' * 64}  code/score_e1.py"]
        for rel in MODEL_FILES:
            path = root / "model" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(rng.randbytes(300 + 17 * len(rel)))
            if loadable:
                _write_table(path, rel, seed)
            lines.append(f"{_sha256(path)}  model/{rel}")
        (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return root

    return build


def _write_table(path, rel, seed):
    if rel == "reference_stats.json":
        text = json.dumps({"lora": {"mean": 0.5, "std": 2.0}, "bmf": {"mean": -0.25, "std": 1.5}})
        path.write_text(text, encoding="utf-8")
    elif rel == "LORA_CONFIG.json":
        path.write_text(json.dumps({"lora": {"r": 6, "alpha": 20, "dropout": 0.125}}), encoding="utf-8")
    elif rel == "bmf/bmf_v1.npz":
        with open(path, "wb") as f:
            np.savez(f, **synthetic_bmf_params(6, 4, seed=seed))


@pytest.fixture
def esmc_dir(tmp_path):
    """A fictional ESM-C folder: only a small random model.safetensors (its hash is not the real one)."""
    folder = tmp_path / "esmc"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(random.Random(7).randbytes(2048))
    return folder
