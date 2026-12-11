#!/usr/bin/env python3
"""selfcheck.py -- re-derive numbers of the exam from the shipped files, in a CLEAN temporary copy. No model is run, nothing external is needed.

PURPOSE   Show that the shipped scripts + shipped score files reproduce the shipped results.
USAGE     python3 -I -B selfcheck/selfcheck.py [--quick] [--keep]
            (default)  the exact published run: 2,000 bootstrap draws for the main tables and the vote analysis; every number incl. the 95% intervals must match; about 1-2 minutes
            --quick    point estimates only (bootstrap reduced to 20 draws); about 1 minute
            --keep             do not delete the temporary folder (its path is printed)
INPUT     the pack itself.  Needs python >= 3.9, numpy, pandas.
OUTPUT    a PASS/FAIL line per check and a final summary; exit code 0 only if every check passed.  The pack folder itself is never modified.
CHECKS    C0 SHA256SUMS of the pack | C1 s2_classify.py rebuilds seq_status.tsv | C2 s3b rebuilds pos_table.tsv | C3 s3_inputs_v2.py rebuilds eval_master.tsv and the FASTA inputs
          C4 s5 'calib' reproduces the calibration thresholds | C5 s5 'run main' reproduces metrics_main_{hard,easy}.tsv / diffs / diag_charge
          C6 s6_tables_v2.py rebuilds REPORT_TABLES_v2.md from the shipped metrics | C7 e1_vote.py reproduces vote_results.tsv
          C8 l4_substring.py / l3b_extra.py / l2b_auroc.py reproduce the leak-audit AUROC tables
"""
import os, sys, shutil, hashlib, subprocess, tempfile, time
import numpy as np, pandas as pd

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL = "--quick" not in sys.argv; KEEP = "--keep" in sys.argv
NB = "2000" if FULL else "20"
W = tempfile.mkdtemp(prefix="e1pack_selfcheck_")
RES = []
def say(*a): print(*a, flush=True)
def rec(name, ok, note=""): RES.append((name, ok, note)); say(("PASS  " if ok else "FAIL  ") + name + (("  -- " + note) if note else ""))
def sha(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()
def cp(rel):
    s, d = os.path.join(PACK, rel), os.path.join(W, rel)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    if os.path.isdir(s): shutil.copytree(s, d, dirs_exist_ok=True)
    else: shutil.copy2(s, d)
def run(args, env_extra=None, quiet=True):
    env = dict(os.environ); env.update(IVV_BASE=W); env.update(env_extra or {})
    r = subprocess.run([sys.executable, "-I", "-B"] + args, env=env, cwd=W, capture_output=True, text=True)
    if r.returncode: say(r.stdout[-1500:], r.stderr[-1500:])
    return r
def same_bytes(a, b): return os.path.exists(a) and os.path.exists(b) and open(a, "rb").read() == open(b, "rb").read()
def same_table(a, b, tol=1e-9):
    x, y = pd.read_csv(a, sep="\t", dtype=str, keep_default_na=False), pd.read_csv(b, sep="\t", dtype=str, keep_default_na=False)
    if list(x.columns) != list(y.columns) or len(x) != len(y): return False, "shape/columns differ"
    bad = 0
    for c in x.columns:
        for u, v in zip(x[c], y[c]):
            if u == v: continue
            try:
                if abs(float(u) - float(v)) <= tol * max(1.0, abs(float(v))): continue
            except ValueError: pass
            bad += 1
    return bad == 0, f"{bad} differing cells"
t0 = time.time()
say(f"pack: {PACK}\nwork: {W}\nmode: {'full' if FULL else 'quick'}\n")

# C0 pack integrity
bad, n = [], 0
sums = os.path.join(PACK, "SHA256SUMS.txt")
if os.path.exists(sums):
    for line in open(sums, encoding="utf-8"):
        if not line.strip(): continue
        h, rel = line.rstrip("\n").split("  ", 1); n += 1
        p = os.path.join(PACK, rel)
        if not os.path.exists(p) or sha(p) != h: bad.append(rel)
    rec("C0 SHA256SUMS.txt matches the files", not bad, f"{n} files checked" + (f"; changed/missing: {bad[:5]}" if bad else ""))
else: rec("C0 SHA256SUMS.txt matches the files", False, "SHA256SUMS.txt not found")

# working copy (no leftovers of derived files: they are rebuilt below)
for rel in ("scripts", "out/pos/records_merged.tsv", "out/pos/pos_table.tsv", "out/iso/isolation_v2.tsv", "out/neg", "out/scores", "out/analysis", "leak_audit_20261211/out", "ensemble_vote_20261211/scripts", "ensemble_vote_20261211/out", "leak_audit_20261211/scripts"): cp(rel)
cp("out/eval_master.tsv"); os.makedirs(W + "/out/pos", exist_ok=True)

# C1 s2_classify: seq_status from records_merged
shutil.copy2(W + "/out/pos/pos_table.tsv", W + "/_pos_table_shipped.tsv")
r = run(["scripts/s2_classify.py"])
rec("C1 s2_classify.py rebuilds seq_status.tsv byte-for-byte", r.returncode == 0 and same_bytes(W + "/out/pos/seq_status.tsv", os.path.join(PACK, "out/pos/seq_status.tsv")), "181 / 131 / 28 at T=32 are in the console summary" if r.returncode == 0 else "script failed")
# C2 pos_table
os.makedirs(W + "/out/iso", exist_ok=True)
r = run(["scripts/s3b_make_pos_table.py"])
rec("C2 s3b_make_pos_table.py rebuilds pos_table.tsv byte-for-byte", r.returncode == 0 and same_bytes(W + "/out/pos/pos_table.tsv", os.path.join(PACK, "out/pos/pos_table.tsv")))
# C3 s3_inputs_v2: eval_master + FASTA
os.remove(W + "/out/eval_master.tsv"); shutil.rmtree(W + "/out/scores/inputs", ignore_errors=True)
r = run(["scripts/s3_inputs_v2.py"])
ok = r.returncode == 0 and same_bytes(W + "/out/eval_master.tsv", os.path.join(PACK, "out/eval_master.tsv")) and same_bytes(W + "/out/scores/inputs/all.fasta", os.path.join(PACK, "out/scores/inputs/all.fasta"))
rec("C3 s3_inputs_v2.py rebuilds eval_master.tsv (4,967 rows) and all.fasta byte-for-byte", ok, "" if ok else (r.stdout[-300:] + r.stderr[-300:]))
# C4/C5 statistics
shutil.rmtree(W + "/out/analysis"); os.makedirs(W + "/out/analysis")
r = run(["scripts/s5_analysis_v2.py", "calib"], {"IVV_NB_MAIN": NB})
rec("C4 s5 calib reproduces calibration_thresholds.tsv", r.returncode == 0 and same_table(W + "/out/analysis/calibration_thresholds.tsv", PACK + "/out/analysis/calibration_thresholds.tsv", 1e-12)[0])
t1 = time.time(); r = run(["scripts/s5_analysis_v2.py", "run", "main"], {"IVV_NB_MAIN": NB})
if r.returncode:
    rec("C5 s5 run main", False, "script failed")
else:
    for cfg in ("main_hard", "main_easy", "diag_charge"):
        a, b = W + f"/out/analysis/metrics_{cfg}.tsv", PACK + f"/out/analysis/metrics_{cfg}.tsv"
        x, y = pd.read_csv(a, sep="\t"), pd.read_csv(b, sep="\t")
        cols = ["point"] + (["lo", "hi"] if FULL else [])
        d = max(float(np.nanmax(np.abs(x[c].values - y[c].values))) for c in cols) if len(x) == len(y) else float("inf")
        e1 = x[(x.model == "E1") & (x.metric == "auroc")].point.iloc[0]
        rec(f"C5 s5 run main -> metrics_{cfg}.tsv ({'point + 95% interval' if FULL else 'point estimates'})", d <= 1e-9, f"max |difference| {d:.2g}; E1 AUROC {e1:.4f}")
    if FULL:
        for cfg in ("main_hard", "main_easy", "diag_charge"):
            ok, note = same_table(W + f"/out/analysis/diffs_{cfg}.tsv", PACK + f"/out/analysis/diffs_{cfg}.tsv", 1e-9); rec(f"C5 diffs_{cfg}.tsv (E1 minus peers, paired)", ok, note)
say(f"   (s5 main took {time.time()-t1:.0f} s)")
# C6 tables (formatting) from the shipped metrics
shutil.rmtree(W + "/out/analysis"); shutil.copytree(PACK + "/out/analysis", W + "/out/analysis"); os.remove(W + "/out/analysis/REPORT_TABLES_v2.md")
r = run(["scripts/s6_tables_v2.py"])
rec("C6 s6_tables_v2.py rebuilds REPORT_TABLES_v2.md byte-for-byte", r.returncode == 0 and same_bytes(W + "/out/analysis/REPORT_TABLES_v2.md", PACK + "/out/analysis/REPORT_TABLES_v2.md"))
# C7 ensemble vote
shutil.rmtree(W + "/ensemble_vote_20261211/out"); os.makedirs(W + "/ensemble_vote_20261211/out")
t1 = time.time(); r = run(["ensemble_vote_20261211/scripts/e1_vote.py"], {"EV_NB": NB})
if r.returncode: rec("C7 e1_vote.py", False, "script failed")
else:
    a, b = pd.read_csv(W + "/ensemble_vote_20261211/out/vote_results.tsv", sep="\t"), pd.read_csv(PACK + "/ensemble_vote_20261211/out/vote_results.tsv", sep="\t")
    pc = ["recall", "fpr", "prec10", "f1_10", "prec1", "f1_1"] + ([c for c in b.columns if c.endswith("_lo") or c.endswith("_hi") or c.startswith("d_")] if FULL else [])
    d = max(float(np.nanmax(np.abs(a[c].values.astype(float) - b[c].values.astype(float)))) for c in pc)
    rec(f"C7 e1_vote.py reproduces vote_results.tsv ({'points + intervals' if FULL else 'point estimates'}, {len(b)} rows)", d <= 1e-9, f"max |difference| {d:.2g}")
say(f"   (vote analysis took {time.time()-t1:.0f} s)")

# C8 leak-audit recomputations (AUROC after removing near relatives / same-paper / substring relatives); intervals use a fixed 1,000 draws in these scripts
import glob
LO = "leak_audit_20261211/out/"
for script, pat in (("l4_substring", "auroc_substring_*.tsv"), ("l3b_extra", "auroc_extra*.tsv"), ("l2b_auroc", "auroc_*removal.tsv")):
    want = sorted(os.path.basename(f) for f in glob.glob(os.path.join(PACK, LO, pat)))
    for f in want:
        if os.path.exists(os.path.join(W, LO, f)): os.remove(os.path.join(W, LO, f))
    t1 = time.time(); r = run([f"leak_audit_20261211/scripts/{script}.py"])
    if r.returncode or not want: rec(f"C8 {script}.py", False, "script failed or no reference files"); continue
    res = [same_table(os.path.join(W, LO, f), os.path.join(PACK, LO, f), 1e-9) for f in want if os.path.exists(os.path.join(W, LO, f))]
    ok = len(res) == len(want) and all(o for o, _ in res)
    rec(f"C8 {script}.py reproduces {len(want)} result table(s) of the leak audit (points + intervals)", ok, f"{time.time()-t1:.0f} s")

npass = sum(ok for _, ok, _ in RES)
say(f"\nSUMMARY: {npass}/{len(RES)} checks passed in {time.time()-t0:.0f} s ({'full' if FULL else 'quick'} mode)")
if not KEEP: shutil.rmtree(W, ignore_errors=True)
else: say("kept:", W)
sys.exit(0 if npass == len(RES) else 1)
