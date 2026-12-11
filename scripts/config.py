# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Shared paths, the registered (hash-checked) input files, and helpers stop() / check_input() / read_fasta(); imported by s2_negatives_v2.py and s3_inputs_v2.py.
# Inputs  : environment variables IVV_KP, IVV_BASE, IVV_ND, IVV_RAW, IVV_PACKS (all optional); the registered input files are only opened when check_input() is called.
# Outputs : none; stop() writes out/STOP_<stage>.txt and exits.
# Runs from this pack alone: yes (it is a library; the files it points to are external, see docs/HOW_TO_GET_DATA.md)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 784e4259dc21e49c
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""Shared paths, registered hashes and small helpers for indep_val_v2 (adapted from indep_val_v1 config.py: BASE and the INPUTS list only) (all scripts import this).
Paths can be overridden through environment variables so the scripts can be dry-run elsewhere (IVV_*); on the evaluation machine nothing is set."""
import os, hashlib, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the pack folder
KP = os.environ.get("IVV_KP", os.path.join(ROOT, "external"))   # root of the external inputs that are NOT shipped (docs/HOW_TO_GET_DATA.md)
BASE = os.environ.get("IVV_BASE", ROOT)
ND = os.environ.get("IVV_ND", KP + "/newdata_eval_v1")          # earlier evaluation of the same 245 sequences (READ ONLY)
RAW = os.environ.get("IVV_RAW", KP + "/data_raw/")
PACKS = os.environ.get("IVV_PACKS", KP)

# registered input files (sha256).  A file whose hash differs is NOT used (stop T3).
INPUTS = {
    "uniprot":  (RAW + "uniprot/20261201/uniprot_neg_reviewed.tsv", "2e15a2b97f2883b7c93f5c2580fe07c7571f06281857dc27307cff8a338e772d"),
    "ref_td":   (KP + "/ref_sequences.txt", "a0f0ba5dafce94c6ba71d965cdecd092b832a84667cd4b33f4629f3c433baaad"),
    "e1_dev":   (PACKS + "/e1_pack/data/dev_table.tsv", "41ae0eb6e9fcd9e3850abacaf58ed37a2cb245eee3f8010647fc3b8d29aa9f7c"),
}
STD = set("ACDEFGHIKLMNPQRSTVWY")
SEED = 20261210
E1_TSTAR = -0.9550818800926208           # reference_stats.json key tstar_selection_scale (selection-fold scale; NOT validated on the frozen ruler)
E1_FPR5_GIVEN, E1_FPR1_GIVEN = 0.30, 0.79  # from the earlier threshold check (selection folds 0-3, DBAASP-inactive peptides as negatives; approximate)


def sha_file(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def stop(code, msg, tag="STOP"):
    print(f"{tag}: {msg}", flush=True)
    os.makedirs(BASE + "/out", exist_ok=True)
    with open(BASE + f"/out/STOP_{os.environ.get('IVV_STAGE','x')}.txt", "w") as fh:
        fh.write(msg + "\n")
    sys.exit(code)


def check_input(key):
    path, want = INPUTS[key]
    if not os.path.exists(path):
        stop(2, f"registered input missing: {key} -> {path}")
    got = sha_file(path)
    if got != want:
        stop(2, f"registered input {key} has a different hash: {got} (expected {want})")
    return path


def read_fasta(p):
    ids, seqs = [], []
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            ids.append(line[1:].split()[0]); seqs.append("")
        else:
            seqs[-1] += line
    return ids, seqs
