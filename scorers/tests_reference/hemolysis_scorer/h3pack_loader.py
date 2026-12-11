"""Test helper (h3pack area): import the pure-Python modules of the #3 pack from either the BASELINE copy or the NEXT working copy,
side by side, without module-name collisions. numpy only; no torch / sklearn / pandas is imported by these four modules at import time
(torch / esm / sklearn / pandas are imported lazily inside functions we never call), so NO stub modules are needed for h3pack tests.

Run:   python -B -m unittest discover -s <this dir> -p "test_*.py"
Select the code under test with the environment variable H3_VARIANT = next (default) | baseline.
"""
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # ...\new_versions
CODE = {
    "baseline": ROOT / "_baseline" / "h3_hemolysis_scorer" / "code",
    "next": ROOT / "h3_hemolysis_scorer_next" / "code",
}
PKG = {k: v.parent for k, v in CODE.items()}
NAMES = ("h3_common", "score_hemopi2", "score_both", "score_esmc_head", "check_install")
_cache = {}


def variant():
    v = os.environ.get("H3_VARIANT", "next")
    if v not in CODE:
        raise SystemExit(f"H3_VARIANT must be one of {sorted(CODE)}")
    return v


def load(var):
    """Returns a dict name -> module for the given variant ('baseline' or 'next'); each variant is imported once, in isolation."""
    if var in _cache:
        return _cache[var]
    code = str(CODE[var])
    saved = {n: sys.modules.pop(n, None) for n in NAMES}
    sys.path.insert(0, code)
    mods = {}
    try:
        for n in NAMES:
            if n == "check_install":      # its top level only imports stdlib + h3_common + score_hemopi2; main() is never called
                continue
            mods[n] = importlib.import_module(n)
    finally:
        try:
            sys.path.remove(code)
        except ValueError:
            pass
        for n in NAMES:
            sys.modules.pop(n, None)
        for n, m in saved.items():
            if m is not None:
                sys.modules[n] = m
    for n, m in mods.items():
        assert Path(m.__file__).resolve().parent == Path(code).resolve(), (n, m.__file__)
    _cache[var] = mods
    return mods


def under_test():
    return load(variant())
