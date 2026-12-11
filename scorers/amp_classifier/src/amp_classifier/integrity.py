"""SHA-256 checks of the frozen model files and of the ESM-C weights."""

import hashlib
from pathlib import Path

# SHA-256 of model.safetensors of ESM-C 600M (HF snapshot 5e366569...), the file E1 was trained with
ESMC_WEIGHTS_SHA256 = "526573c304b7718f9cfd2a8adf79638feb6752eb38056968bf21d9036b7882ce"
MANIFEST_NAME = "SHA256SUMS.txt"
MODEL_PREFIX = "model/"  # manifest lines that describe the model folder start with this


def sha256_file(path: str | Path, chunk_size: int = 1 << 22) -> str:
    """Hex SHA-256 of a file, read in pieces of ``chunk_size`` bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model_files(model_dir: str | Path, required=(), allow_missing_manifest: bool = False) -> str:
    """Check the model folder that is really loaded against the ``model/`` lines of its manifest.

    The manifest is ``SHA256SUMS.txt`` next to the model folder. Returns a one-line report.

    Args:
        model_dir: the folder the model files are loaded from.
        required: paths (relative to ``model_dir``) that the manifest must list.
        allow_missing_manifest: go on without a manifest and return a warning instead of raising.

    Raises:
        ValueError: if the manifest is missing (unless allowed), has no ``model/`` line, does not
            list a required file, or a listed file is missing or differs.
    """
    model_dir = Path(model_dir).resolve()
    manifest = model_dir.parent / MANIFEST_NAME
    if not manifest.is_file():
        if allow_missing_manifest:
            return (
                f"WARNING: no {MANIFEST_NAME} next to the model folder {model_dir}: "
                "the model files were NOT hash-checked"
            )
        raise ValueError(
            f"no {MANIFEST_NAME} next to the model folder {model_dir}: its files cannot be hash-checked "
            f"(keep the folder next to the pack's {MANIFEST_NAME}, or pass --skip-esmc-hash to go on without the check)"
        )
    n_checked, listed = 0, set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split("  ", 1)
        if rel.startswith(MODEL_PREFIX):
            name = rel[len(MODEL_PREFIX) :]
            path = model_dir / name  # the folder that is loaded, not a fixed ../model
            if not path.is_file() or sha256_file(path) != expected:
                raise ValueError("model file missing or changed: " + rel)
            listed.add(name)
            n_checked += 1
    unlisted = [r for r in required if r not in listed]
    if not n_checked or unlisted:
        raise ValueError(f"{MANIFEST_NAME} does not list the model file(s) {unlisted or 'at all (no model/ line)'}")
    return f"{n_checked} model files match {MANIFEST_NAME}"
