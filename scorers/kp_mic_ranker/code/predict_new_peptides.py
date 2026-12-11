"""Predict relative activity, probability of MIC <=16 µM and synthesis flags for 10–20 aa peptides."""
import argparse
import csv
import hashlib
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

# Both transformer loaders always run offline and on CPU, including when invoked as standalone scripts.
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE))
from peptide_features import describe, from_file, light_predict
from offline_encoders import DEFAULTS, encode_cpu

DATA_SHA = "e29b962173aa44a8d434402b2ae0ae0c836649af8b0441e3b55b14eddf6490d5"
FEATURES_SHA = "5e2e3e59ebc02bec92b9daab167c280d8d1dfc41faaea5b14dcf2ed44812ab53"

SCORE_FORMAT = ".12g"  # every printed score keeps 12 significant digits
SCORE_KEYS = ("rank_score", "threshold_score", "p16", "raw_rank_score", "raw_threshold_score")
OUTPUT_COLUMNS = ("id", "seq", "form", "length", "mode", "model", "relative_rank_score",
                  "threshold_score", "prob_mic_le_16uM", "synth_review", "synth_flags",
                  "raw_rank_score", "raw_threshold_score", "beyond_reference")


def fingerprint(path, expected):
    """Raise ValueError unless the SHA-256 of the file equals expected."""
    with path.open("rb") as f:
        value = hashlib.file_digest(f, "sha256").hexdigest()
    if value != expected:
        raise ValueError(f"Fingerprint mismatch for {path.name}")


def runtime_files(mode):
    """Package files this run executes or reads that carry no fingerprint of their own."""
    names = ["code/predict_new_peptides.py", "code/peptide_features.py", "code/synth_qc.py", "code/offline_encoders.py"]
    if mode == "light":
        names.append("code/light_model.npz")
    else:
        names.append("model/model.py")  # model.py fingerprints its own weights, calibration and the three modules it loads
        if mode == "cache":
            names.append("cache/residues.npz")
    return names


def verify_package(names):
    """Refuse to score unless every named file matches its SHA256SUMS.txt entry."""
    listed = {}
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, path = line.split("  ", 1)
            listed[path] = digest
    for name in names:
        if name not in listed:
            raise ValueError(f"{name} is not listed in SHA256SUMS.txt")
        try:
            fingerprint(ROOT / name, listed[name])
        except ValueError:
            raise ValueError(f"{name} does not match SHA256SUMS.txt; run code/verify_package.py") from None


def cached(sequences):
    """Pooled features of the three encoders and ESM-C residue matrices for sequences held by the shipped cache.

    A sequence needs an entry in cache/residues.npz and a row in data/dev_entities.tsv (the row number addresses its
    pooled features in cache/features.npz); otherwise ValueError names the sequences that are missing."""
    table = ROOT / "data" / "dev_entities.tsv"
    pools = ROOT / "cache" / "features.npz"
    fingerprint(table, DATA_SHA)
    fingerprint(pools, FEATURES_SHA)
    with table.open(encoding="utf-8-sig", newline="") as handle:
        dev_sequences = [r["seq"] for r in csv.DictReader(handle, delimiter="\t")]
    first_row = {}
    for i, seq in enumerate(dev_sequences):
        first_row.setdefault(seq, i)
    with np.load(ROOT / "cache" / "residues.npz", allow_pickle=False) as f:
        keys, offsets = f["seqs"].tolist(), f["offsets"]
        index = {seq: i for i, seq in enumerate(keys)}
        missing = list(dict.fromkeys(s for s in sequences if s not in index or s not in first_row))
        if missing:
            raise ValueError("No complete three-model cache for " + ", ".join(missing) +
                             ". Use --mode full with local snapshots or --mode light.")
        states = f["states"]
        if (len(index) != len(keys) or offsets.shape != (len(keys) + 1,)
                or offsets[0] != 0 or offsets[-1] != len(states)
                or not np.array_equal(np.diff(offsets), list(map(len, keys)))):
            raise ValueError("Residue cache lengths do not match sequence keys")
        residues = [states[offsets[index[s]]:offsets[index[s] + 1]] for s in sequences]
    ix = [first_row[s] for s in sequences]
    with np.load(pools, allow_pickle=False) as f:
        blocks = [f[k][ix] for k in ("esmc", "pepbert", "prott5")]
    return blocks, residues


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="UTF-8 TSV with seq, form and optional id columns.")
    group.add_argument("--sequence", help="Single uppercase canonical sequence.")
    p.add_argument("--form", choices=("free", "AMD"), help="Required for --sequence. For TSV use the form column.")
    p.add_argument("--mode", required=True, choices=("cache", "light", "full"))
    p.add_argument("--output", type=Path, help="Create new UTF-8 TSV, or omit to write to standard output.")
    p.add_argument("--batch-size", type=int, default=4, help="CPU extraction batch size for full mode.")
    for k, path in DEFAULTS.items():
        p.add_argument("--" + k + "-snapshot", type=Path, default=path)
    return p.parse_args()


def inputs(args):
    """Rows (id, seq, form) from --sequence or from the --input TSV; a blank id becomes query_<row number>, ids must be unique."""
    if args.sequence is not None:
        if args.form is None:
            raise ValueError("Supply --form free or --form AMD for the single sequence")
        return [("query_1", args.sequence, args.form)]
    if args.form is not None:
        raise ValueError("--form applies to --sequence; include form in the TSV instead")
    with args.input.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        names = reader.fieldnames or []
        repeated_names = [n for n in ("id", "seq", "form") if names.count(n) > 1]
        if repeated_names:
            raise ValueError("Input TSV has duplicate column names: " + ", ".join(repeated_names))
        if not {"seq", "form"} <= set(names):
            raise ValueError("Input TSV must have seq and form columns; id is optional")
        rows = [(r.get("id") or f"query_{n}", r["seq"], r["form"]) for n, r in enumerate(reader, 1)]
    if not rows:
        raise ValueError("Input TSV has no peptides")
    seen, repeated = set(), {}  # repeated: dict used as an ordered set, in the order the repeats are detected
    for label, _, _ in rows:
        if label in seen:
            repeated[label] = None
        seen.add(label)
    if repeated:
        raise ValueError("Duplicate id in input TSV (a blank id becomes query_<row number>): " + ", ".join(list(repeated)[:5]))
    return rows


def featurize(rows):
    """Physicochemical feature matrix and synthesis-QC record of every row; a row outside 10–20 aa is refused."""
    features, infos = [], []
    for label, seq, form in rows:
        x, qc = describe(seq, form)
        if not qc["in_window"]:
            raise ValueError(f"{label}: supported scoring window is 10–20 aa, received {len(seq)}")
        features.append(x)
        infos.append(qc)
    return np.vstack(features), infos


def score_rows(args, seqs, phys):
    """Run the selected mode. Returns the score dict (keys of score_many / light_predict) and the model name for the table."""
    if args.mode == "light":
        with np.load(CODE / "light_model.npz", allow_pickle=False) as weights:
            pred = light_predict(phys, weights)
        print("Note: light-mode scores are not on the scale of cache/full scores; "
              "do not rank or sort outputs of different modes in one table.", file=sys.stderr)
        return pred, "phys28_linear"
    if args.mode == "cache":
        blocks, residues = cached(seqs)
    else:
        snapshots = {k: getattr(args, k + "_snapshot") for k in DEFAULTS}
        blocks, residues = encode_cpu(seqs, snapshots, args.batch_size)
    scorer = from_file(ROOT / "model" / "model.py")
    return scorer.score_many(blocks, residues, phys), "three_encoder_family8"


def check_scores(pred, n_rows):
    """Refuse score columns that are mis-shaped or not finite, and probabilities outside [0, 1]."""
    for key in SCORE_KEYS:
        if np.shape(pred[key]) != (n_rows,) or not np.isfinite(pred[key]).all():
            raise ValueError("Invalid score column: " + key)
    if np.any((pred["p16"] < 0) | (pred["p16"] > 1)):
        raise ValueError("Invalid probability from threshold model")


def write_table(handle, rows, infos, pred, mode, model):
    """Write OUTPUT_COLUMNS as a tab-separated table, one line per input row in input order."""
    def score(key, i):
        return format(float(pred[key][i]), SCORE_FORMAT)

    writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
    writer.writerow(OUTPUT_COLUMNS)
    for i, (label, seq, form) in enumerate(rows):
        flags = infos[i]["flags"]
        writer.writerow((label, seq, form, len(seq), mode, model,
                         score("rank_score", i), score("threshold_score", i), score("p16", i),
                         int(bool(flags)), json.dumps(flags, ensure_ascii=False, separators=(",", ":")),
                         score("raw_rank_score", i), score("raw_threshold_score", i),
                         int(bool(pred["beyond_reference"][i]))))


def main():
    args = parse_args()
    verify_package(runtime_files(args.mode))
    rows = inputs(args)
    phys, infos = featurize(rows)
    pred, model = score_rows(args, [seq for _, seq, _ in rows], phys)
    check_scores(pred, len(rows))
    dest = args.output.open("x", encoding="utf-8", newline="") if args.output else nullcontext(sys.stdout)
    with dest as f:
        write_table(f, rows, infos, pred, args.mode, model)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from None
