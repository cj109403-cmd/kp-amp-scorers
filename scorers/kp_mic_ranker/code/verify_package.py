"""Check package integrity and replay the offline development audits without writing files."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def verify_manifest():
    """ValueError unless the package holds exactly the files listed in SHA256SUMS.txt, with matching SHA-256 values."""
    inventory = ROOT / "SHA256SUMS.txt"
    expected = {}
    for line in inventory.read_text(encoding="utf-8").splitlines():
        digest, path = line.split("  ", 1)
        target = ROOT / path
        if path in expected or Path(path).is_absolute() or target.resolve() != target or not target.is_relative_to(ROOT):
            raise ValueError("Invalid manifest member: " + path)
        expected[path] = digest
    present = set()
    for member in ROOT.rglob("*"):
        if member.is_symlink():
            raise ValueError("Unexpected link: " + str(member))
        if member.is_file() and member != inventory:
            present.add(member.relative_to(ROOT).as_posix())
    if present != set(expected):
        raise ValueError(f"Package membership changed: {sorted(present ^ set(expected))}")
    for path, expected_digest in expected.items():
        with (ROOT / path).open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected_digest:
            raise ValueError("SHA-256 mismatch: " + path)
    print(f"Verified all {len(expected)} manifest entries.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Also retrain all five strict development folds on CPU")
    args = parser.parse_args()
    verify_manifest()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    scripts = ["code/replay_check.py", "model/verify_deployment.py",
               "checks/verify_predictor.py", "code/fit_light_model.py"]
    if args.refit:
        scripts.append("code/refit_fivefold.py")
    for script in scripts:
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, "-I", "-B", str(ROOT / script)], cwd=ROOT, env=env, check=True)
    verify_manifest()


if __name__ == "__main__":
    main()
