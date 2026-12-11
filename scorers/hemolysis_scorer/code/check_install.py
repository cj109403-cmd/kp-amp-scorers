#!/usr/bin/env python3
"""Checks a new machine: package file hashes, ESM-C snapshot hashes, HemoPI2 file hashes, library versions, then scores the example and compares with example_expected_output.tsv.
Exit code 0 only if every check passed (version differences from docs/ENV.json are WARN only).
  python code/check_install.py --esmc-dir /path/ESMC-600M --hemopi2-dir /path/containing/Model [--hemopi2-python /path/to/hemopi2-env/bin/python] [--device auto|cpu|cuda]
"""
import argparse
import importlib.metadata as md
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(HERE))
import h3_common as C  # noqa: E402
import score_hemopi2 as HP  # noqa: E402  (imports only the standard library, numpy and h3_common)

SHOW_LAST_LINES = 14  # lines of the example run that are echoed
results = []


def rec(status, msg):
    """Records and prints one check result; status is PASS, WARN or FAIL."""
    results.append(status)
    print(f"[{status}] {msg}")


def rec_problems(bad, ok_msg, fail_msg):
    """PASS with ok_msg if the list of problems is empty, else FAIL with fail_msg."""
    rec("PASS" if not bad else "FAIL", ok_msg if not bad else fail_msg)


def main():
    C.safe_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--esmc-dir", required=True)
    ap.add_argument("--hemopi2-dir", required=True)
    ap.add_argument("--hemopi2-python")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-hash-check", action="store_true", help="skip hashing the 2.3 GB model.safetensors")
    a = ap.parse_args()
    env = json.loads((PKG / "docs" / "ENV.json").read_text(encoding="utf-8"))
    # 1 package files
    sums = PKG / "SHA256SUMS.txt"
    if sums.is_file():
        bad = []
        for ln in sums.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                h, rel = ln.split("  ", 1)
                if not (PKG / rel).is_file() or C.sha256_file(PKG / rel) != h:
                    bad.append(rel)
        rec_problems(bad, "package files match SHA256SUMS.txt", f"package files differ from SHA256SUMS.txt: {bad}")
    else:
        rec("FAIL", "SHA256SUMS.txt not found")
    # 2 python + libraries (this interpreter = the ESM-C environment)
    tested = env["esmc_environment"]
    rec("PASS" if sys.version.split()[0] == tested["python"] else "WARN", f"python {sys.version.split()[0]} (tested: {tested['python']})")
    for p in ("torch", "esm", "tokenizers", "safetensors", "numpy"):
        try:
            v = md.version(p)
        except md.PackageNotFoundError:
            rec("FAIL", f"{p} is not installed in this environment (tested: {tested[p]})")
            continue
        rec("PASS" if v == tested[p] else "WARN", f"{p} {v} (tested: {tested[p]})")
    try:
        import torch
        rec("PASS", f"device: {'cuda ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu only (works, slower)'}")
    except Exception as e:  # noqa: BLE001
        rec("FAIL", f"torch cannot be imported: {e}")
    # 3 ESM-C snapshot
    import score_esmc_head as E
    bad = E.check_esmc_dir(a.esmc_dir, a.no_hash_check)
    rec_problems(bad, "ESM-C snapshot files match the pinned hashes" + (" (model.safetensors: size only, hash skipped)" if a.no_hash_check else ""), f"ESM-C snapshot: {bad}")
    bad = E.check_model_files()
    rec_problems(bad, "model/ files (head, fingerprint, MODEL_INFO.json) match the pinned hashes and agree with each other", f"model/ files: {bad}")
    # 4 HemoPI2 files and environment
    bad = HP.check_assets(Path(a.hemopi2_dir).resolve())
    rec_problems(bad, "HemoPI2 files match the pinned hashes", f"HemoPI2 files: {bad}")
    hp_py = a.hemopi2_python or sys.executable
    want = env["hemopi2_environment"]
    try:
        r = subprocess.run([hp_py, "-I", "-c", "import sklearn, numpy, pandas; print(sklearn.__version__, numpy.__version__, pandas.__version__)"], capture_output=True, text=True)
    except OSError as e:
        rec("FAIL", f"cannot run the HemoPI2 python '{hp_py}': {e}")
    else:
        if r.returncode:
            rec("FAIL", f"HemoPI2 python ({hp_py}) cannot import scikit-learn/numpy/pandas: {r.stderr.strip()[-200:]}")
        else:
            parts = r.stdout.split()
            if len(parts) != 3:
                rec("FAIL", f"HemoPI2 python ({hp_py}) did not report the three library versions; output: {r.stdout.strip()[:120]!r}")
            else:
                sk, npv, pdv = parts
                rec("PASS" if sk == want["scikit-learn"] else "FAIL", f"HemoPI2 python: scikit-learn {sk} (required {want['scikit-learn']}), numpy {npv} (tested {want['numpy']}), pandas {pdv} (tested {want['pandas']})")
    # 5 example
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "check_output.tsv"
        cmd = [sys.executable, "-I", str(HERE / "score_both.py"), "--input", str(PKG / "example_input.tsv"), "--esmc-dir", a.esmc_dir, "--hemopi2-dir", a.hemopi2_dir,
               "--out", str(out), "--compare", str(PKG / "example_expected_output.tsv"), "--device", a.device]
        if a.hemopi2_python:
            cmd += ["--hemopi2-python", a.hemopi2_python]
        cmd += ["--no-hash-check"]  # the 2.3 GB file was hashed in step 3 above (unless --no-hash-check was given here); its size is still checked
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as e:
            rec("FAIL", f"example run could not be started: {e}")
        else:
            lines = [ln for ln in (r.stdout + r.stderr).splitlines() if not ln.startswith("ESMC:") and "warn" not in ln.lower()]
            print("\n".join("    " + ln for ln in lines[-SHOW_LAST_LINES:]))
            good = r.returncode == 0 and "COMPARE OK" in r.stdout and "(partial)" not in r.stdout
            rec("PASS" if good else "FAIL", "example scored with both models; scores, rank columns, length, c_term and note match example_expected_output.tsv" if good else "example run or comparison failed (see lines above)")
    nf = results.count("FAIL")
    print(f"\n{results.count('PASS')} passed, {results.count('WARN')} warnings, {nf} failed")
    print("ALL CHECKS PASSED" if nf == 0 else "CHECKS FAILED")
    sys.exit(0 if nf == 0 else 1)


if __name__ == "__main__":
    main()
