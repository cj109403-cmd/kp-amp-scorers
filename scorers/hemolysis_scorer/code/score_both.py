#!/usr/bin/env python3
"""Two hemolysis-risk scores per peptide: (1) ESM-C 600M + linear head (this package), (2) HemoPI2 random forest (the author's released model, not included).

Output columns: id, sequence, length, c_term_used, esmc_head_score, hemopi2_score, esmc_rank_pct, hemopi2_rank_pct, note.
  esmc_head_score : logit of the linear head; higher = more hemolytic-like; not a probability.
  hemopi2_score   : HemoPI2 RF probability of the hemolytic class (unrounded; takes values on a 0.005 grid).
  *_rank_pct      : average rank / n inside THIS input file (smallest possible value 1/n = lowest risk in the file, 1 = highest). Changes with the batch; NA for fewer than 10 peptides.
There is no pass line and the two scores are not combined. Lower scores = lower predicted hemolysis risk. Identical sequences get identical scores.
FASTA input has no C-terminus column: every peptide is read as c_term = unknown (use a TSV/CSV with a c_term column to give amide / free).

Run in an environment that has torch + esm (see docs/ENV.json). HemoPI2 needs scikit-learn 1.3.1: if that is a different environment pass --hemopi2-python.
  python code/score_both.py --input example_input.tsv --esmc-dir /path/ESMC-600M --hemopi2-dir /path/containing/Model --hemopi2-python /path/to/hemopi2-env/bin/python --out my_output.tsv --compare example_expected_output.tsv
Order: input check, HemoPI2 (quick; fails early on a wrong folder or environment), ESM-C folder check, ESM-C scoring. The output file and <out>.meta.json must not exist yet.
Options: --skip-esmc / --skip-hemopi2 run one score only; --hemopi2-scores FILE reuses an output file of code/score_hemopi2.py (ids, sequences identical to this input's, finite values in 0-1).
"""
import argparse
import csv
import datetime
import importlib.metadata as md
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import h3_common as C  # noqa: E402
import score_hemopi2 as HP  # noqa: E402  (imports only the standard library and h3_common at import time)

NA = "NA"
RANK_MIN_N = 10  # the rank-percentile columns need at least this many peptides in the input
COLS = ["id", "sequence", "length", "c_term_used", "esmc_head_score", "hemopi2_score", "esmc_rank_pct", "hemopi2_rank_pct", "note"]


def preflight_hemopi2(a):
    """Checks the HemoPI2 folder (pinned hashes), --hemopi2-tmp-dir and the scikit-learn version of the HemoPI2 python before any scoring; returns that python (default: this interpreter) or exits with one message."""
    bad = HP.check_assets(Path(a.hemopi2_dir).resolve())
    if bad:
        sys.exit("HemoPI2 files do not match the pinned release (docs/HEMOPI2.md):\n  " + "\n  ".join(bad))
    if a.hemopi2_tmp_dir and not Path(a.hemopi2_tmp_dir).is_dir():
        sys.exit(f"--hemopi2-tmp-dir does not exist: {a.hemopi2_tmp_dir}")
    py = a.hemopi2_python or sys.executable
    try:
        r = subprocess.run([py, "-I", "-c", "import sklearn; print(sklearn.__version__)"], capture_output=True, text=True)
    except OSError as e:
        sys.exit(f"cannot run --hemopi2-python '{py}': {e}")
    if r.returncode:
        sys.exit(f"--hemopi2-python '{py}' cannot import scikit-learn: {r.stderr.strip()[-200:]}")
    if r.stdout.strip() != HP.SKLEARN:
        sys.exit(f"--hemopi2-python '{py}' has scikit-learn {r.stdout.strip()}, {HP.SKLEARN} is required (docs/HEMOPI2.md)")
    return py


def run_hemopi2(rows, a, py):
    """Runs score_hemopi2.py in the HemoPI2 python on a temporary copy of the input and returns {id: raw score} (read back and checked by read_hemopi2)."""
    with tempfile.TemporaryDirectory(dir=a.hemopi2_tmp_dir) as tmp:
        t = Path(tmp)
        with open(t / "in.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("id\tsequence\n" + "".join(f"{r['id']}\t{r['sequence']}\n" for r in rows))
        cmd = [py, "-I", str(HERE / "score_hemopi2.py"), "--input", str(t / "in.tsv"), "--output", str(t / "out.tsv"), "--hemopi2-dir", a.hemopi2_dir]
        if a.hemopi2_tmp_dir:
            cmd += ["--tmp-dir", a.hemopi2_tmp_dir]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as e:
            sys.exit(f"cannot run the HemoPI2 step: {e}")
        if p.returncode:
            sys.exit("HemoPI2 step failed:\n" + (p.stdout + p.stderr)[-1500:])
        print(p.stdout.strip())
        return read_hemopi2(t / "out.tsv", {r["id"]: r["sequence"] for r in rows})


def read_hemopi2(path, seqs):
    """id -> raw score from an output file of score_hemopi2.py; seqs = {id: sequence} of THIS input.
    Checks the header (sequence column present, no duplicate names), ids (exact set, no duplicates), sequences (identical to this input's) and values (finite, 0-1)."""
    ids = set(seqs)
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f, delimiter="\t")
            fields = rd.fieldnames or []
            if len(set(fields)) != len(fields):
                sys.exit("HemoPI2 scores: the header has duplicate column names")
            if "sequence" not in fields:
                sys.exit("HemoPI2 scores: the file has no 'sequence' column (written by an older score_hemopi2.py?), so it cannot be checked against this input; run code/score_hemopi2.py of this version on the input again")
            recs = list(rd)
        got, got_seq = {}, {}
        for r in recs:
            if r["id"] in got:
                sys.exit(f"HemoPI2 scores: duplicate id {r['id']}")
            v = float(r["raw_score"])
            if not (math.isfinite(v) and 0.0 <= v <= 1.0):
                sys.exit(f"HemoPI2 scores: value {v} for id {r['id']} is not a finite number between 0 and 1")
            got[r["id"]] = v
            got_seq[r["id"]] = r["sequence"]
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"cannot read the HemoPI2 scores ({type(e).__name__}: {e}); expected a TSV with the columns id, raw_score and sequence")
    if set(got) != ids:
        sys.exit(f"HemoPI2 scores do not match the input ids ({len(set(got) - ids)} extra, {len(ids - set(got))} missing)")
    diff = [i for i in seqs if got_seq[i] != seqs[i]]
    if diff:
        sys.exit(f"HemoPI2 scores were computed for other sequences than this input ({len(diff)} of {len(seqs)} ids differ, e.g. {', '.join(diff[:3])}); they do not belong to this input")
    return got


def load_expected(path):
    """Read and validate the --compare file BEFORE any scoring."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            recs = list(csv.DictReader(f, delimiter="\t"))
        exp = {r["id"]: r for r in recs}
        for r in recs:
            for col in COLS:
                _ = r[col]  # only to raise KeyError (caught below) if the expected file lacks a column
            if any(v is None for v in r.values()):  # DictReader fills the cells a short row lacks with None; compare() would crash on float(None) after the output was written
                raise ValueError(f"the row for id '{r['id']}' has fewer cells than the header")
        if len(exp) != len(recs) or not recs:
            raise ValueError("empty or duplicate ids")
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"cannot use the --compare file ({type(e).__name__}: {e}); it must be a TSV with the columns {', '.join(COLS)}")
    return exp


def compare(out_rows, exp, tol_e, tol_h, tol_r):
    """Compares the output rows with the --compare table {id: row}: id set, then the text columns sequence / length / c_term_used / note exactly, then each score and rank column within its tolerance.
    Prints one line per column and COMPARE OK / COMPARE FAILED; a column that is NA throughout on one side is skipped (partial pass); NaN/Inf and NA on one side only fail. Returns True if everything passed."""
    got = {r["id"]: r for r in out_rows}
    if set(got) != set(exp):
        print("COMPARE FAILED: id sets differ")
        return False
    ok, skipped = True, []
    for col in ("sequence", "length", "c_term_used", "note"):
        diff = [i for i in got if str(got[i][col]) != str(exp[i][col])]
        print(f"compare {col}: {len(got) - len(diff)} of {len(got)} equal" + (f" (differs for: {', '.join(diff[:5])}{' ...' if len(diff) > 5 else ''})" if diff else ""))
        ok &= not diff
    for col, tol in (("esmc_head_score", tol_e), ("hemopi2_score", tol_h), ("esmc_rank_pct", tol_r), ("hemopi2_rank_pct", tol_r)):
        if all(got[i][col] == NA for i in got) or all(exp[i][col] == NA for i in got):  # a whole column missing on one side (--skip-esmc / --skip-hemopi2): explicit partial pass
            skipped.append(col)
            continue
        one_sided = [i for i in got if (got[i][col] == NA) != (exp[i][col] == NA)]
        if one_sided:
            print(f"compare {col}: NA on one side only for {len(one_sided)} peptide(s), e.g. {', '.join(one_sided[:5])}")
            ok = False
        try:
            pairs = [(i, abs(float(got[i][col]) - float(exp[i][col]))) for i in got if got[i][col] != NA and exp[i][col] != NA]
        except ValueError:
            print(f"compare {col}: the expected file has a value that is not a number")
            ok = False
            continue
        d = [x for _, x in pairs]
        nonfinite = [i for i, x in pairs if not math.isfinite(x)]
        if nonfinite:  # max() would silently skip a NaN that is not first
            print(f"compare {col}: {len(nonfinite)} peptide(s) with a NaN/Inf value or difference, e.g. {', '.join(nonfinite[:5])}")
            ok = False
            continue
        if not d:
            continue
        print(f"compare {col}: {len(d)} peptides, max |difference| {max(d):.3g} (tolerance {tol})")
        ok &= max(d) <= tol
    if skipped:
        print(f"not compared (NA in the output or in the expected file): {', '.join(skipped)}")
    print(("COMPARE OK" + (" (partial)" if skipped else "")) if ok else "COMPARE FAILED")
    return ok


def probe_writable(out):
    """Fail early (one line) if the output folder cannot be written."""
    try:
        with tempfile.NamedTemporaryFile(dir=out.resolve().parent, prefix=".write_test_"):
            pass
    except OSError as e:
        sys.exit(f"cannot write in the output folder {out.resolve().parent}: {e}")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--esmc-dir")
    ap.add_argument("--hemopi2-dir")
    ap.add_argument("--hemopi2-python", help="python of the environment with scikit-learn 1.3.1 (default: this interpreter)")
    ap.add_argument("--hemopi2-tmp-dir")
    ap.add_argument("--hemopi2-scores", help="output file of code/score_hemopi2.py to reuse")
    ap.add_argument("--skip-esmc", action="store_true")
    ap.add_argument("--skip-hemopi2", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--batch-size", type=int, default=C.DEFAULT_BATCH_SIZE, help="peptides per ESM-C forward pass; memory grows with it (default %(default)s)")
    ap.add_argument("--no-hash-check", action="store_true", help="skip the 2.3 GB hash of model.safetensors (its size and the small files are still checked)")
    ap.add_argument("--fingerprint-threshold", type=float, default=C.DEFAULT_FP_THRESHOLD)
    ap.add_argument("--compare", help="expected output TSV to compare with")
    ap.add_argument("--tol-esmc", type=float, default=1e-3)
    ap.add_argument("--tol-hemopi2", type=float, default=0.0051, help="one tree vote of the 200-tree forest is 0.005")
    ap.add_argument("--tol-rank", type=float, default=0.1, help="rank percentiles: a one-vote change can move a peptide inside a tie group by a few positions")
    return ap.parse_args()


def check_output_paths(out, meta_path):
    """Exit with one line if an output file already exists or the output folder does not exist."""
    try:
        for p in (out, meta_path):
            if p.exists():
                sys.exit(f"refusing to overwrite {p} (use a new --out name)")
        if not out.resolve().parent.is_dir():
            sys.exit(f"output folder does not exist: {out.resolve().parent}")
    except OSError as e:
        sys.exit(f"cannot use the output path: {e}")


def _fmt(values, i, spec):
    """values[i] formatted with spec; NA if that score / rank column was not computed (values is None)."""
    return format(float(values[i]), spec) if values is not None else NA


def build_out_rows(rows, s_e, s_h):
    """The output records (every value already as text) in input order; s_e / s_h = ESM-C head / HemoPI2 scores in input order, None if that score was skipped."""
    n = len(rows)
    # ranks are taken on the numbers as printed (6 decimals), so peptides that print the same score tie
    rank_e = C.rank_pct(np.round(s_e, 6)) if (s_e is not None and n >= RANK_MIN_N) else None
    rank_h = C.rank_pct(np.round(s_h, 6)) if (s_h is not None and n >= RANK_MIN_N) else None
    out_rows = []
    for i, r in enumerate(rows):
        note = C.length_note(len(r["sequence"]))
        notes = [note] if note else []
        if n < RANK_MIN_N:
            notes.append(f"rank columns need at least {RANK_MIN_N} peptides")
        out_rows.append({"id": r["id"], "sequence": r["sequence"], "length": len(r["sequence"]), "c_term_used": r["c_term"],
                         "esmc_head_score": _fmt(s_e, i, ".6f"), "hemopi2_score": _fmt(s_h, i, ".6f"),
                         "esmc_rank_pct": _fmt(rank_e, i, ".4f"), "hemopi2_rank_pct": _fmt(rank_h, i, ".4f"),
                         "note": "; ".join(notes)})
    return out_rows


def write_outputs(out, meta_path, out_rows, meta):
    """Write the score table (TSV, LF) and the .meta.json next to it; exit with one line if that fails."""
    try:
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(out_rows)
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    except OSError as e:
        sys.exit(f"cannot write the output: {e}")


def main():
    C.safe_stdout()
    a = parse_args()
    if a.skip_esmc and a.skip_hemopi2:
        sys.exit("--skip-esmc and --skip-hemopi2 together would score nothing")
    if a.batch_size < 1:
        sys.exit("--batch-size must be at least 1")
    out = Path(a.out)
    meta_path = Path(str(out) + ".meta.json")
    check_output_paths(out, meta_path)
    probe_writable(out)
    exp = load_expected(a.compare) if a.compare else None
    try:
        rows = C.read_input(a.input)
    except (ValueError, OSError) as e:
        sys.exit(f"input error: {e}")
    n = len(rows)
    meta = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "n": n, "python": sys.version.split()[0], "numpy": np.__version__,
            "input_sha256": C.sha256_file(a.input)}
    seqs = {r["id"]: r["sequence"] for r in rows}
    s_e = s_h = None
    # 1 HemoPI2 (quick; fails early on a wrong folder or environment)
    if not a.skip_hemopi2:
        if a.hemopi2_scores:
            hp = read_hemopi2(a.hemopi2_scores, seqs)
            meta["hemopi2_scores_file_sha256"] = C.sha256_file(a.hemopi2_scores)
        else:
            if not a.hemopi2_dir:
                sys.exit("--hemopi2-dir is required (or --skip-hemopi2, or --hemopi2-scores)")
            py = preflight_hemopi2(a)
            hp = run_hemopi2(rows, a, py)
            meta["hemopi2_commit"] = HP.COMMIT
        s_h = np.array([hp[r["id"]] for r in rows])
    # 2 ESM-C head
    if not a.skip_esmc:
        if not a.esmc_dir:
            sys.exit("--esmc-dir is required (or --skip-esmc)")
        import score_esmc_head as E
        E.require_device(a.device)
        bad = E.check_esmc_dir(a.esmc_dir, a.no_hash_check)
        if bad:
            sys.exit("ESM-C folder does not match the pinned snapshot (docs/ESMC_SOURCE.md):\n  " + "\n  ".join(bad))
        s_e, _flag, m = E.score(rows, a.esmc_dir, a.device, a.batch_size, a.no_hash_check, fp_threshold=a.fingerprint_threshold, checked=True)
        meta.update(m)
        import torch
        meta["torch"] = torch.__version__
        for pkg in ("esm", "tokenizers", "safetensors"):
            try:
                meta[pkg] = md.version(pkg)
            except Exception:  # noqa: BLE001  (a missing version string must never cost a finished scoring run)
                pass
    out_rows = build_out_rows(rows, s_e, s_h)
    write_outputs(out, meta_path, out_rows, meta)
    print(f"wrote {out} ({n} peptides)")
    if exp is not None and not compare(out_rows, exp, a.tol_esmc, a.tol_hemopi2, a.tol_rank):
        sys.exit(1)


if __name__ == "__main__":
    main()
