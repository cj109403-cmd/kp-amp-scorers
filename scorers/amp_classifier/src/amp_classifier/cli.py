r"""Command line: score peptides with the frozen E1 head.

    score-e1 --input example_input.fasta --out my_output.tsv --model-dir model \
             --esmc-dir /path/to/ESMC-600M-snapshot [--compare example_expected_output.tsv]

Input is a FASTA file or a TSV/CSV table. Output is a new TSV (an existing file is never overwritten)
plus ``<out>.meta.json``. See the README for the model, the output columns and the limits.
"""

import argparse
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from amp_classifier.compare import compare_with
from amp_classifier.features import b3_features
from amp_classifier.inputs import LEN_MIN, check_input, read_input
from amp_classifier.integrity import ESMC_WEIGHTS_SHA256, sha256_file, verify_model_files
from amp_classifier.scoring import SEEDS, SNAP_EPOCHS, bmf_decision, e1_score, mean_snapshot_logits

LEN_PAM_MAX = 25  # the metric (PAM) was evaluated on 8-25 aa only
MIN_FREE_GPU_GIB = 6  # a warning is printed when less GPU memory than this is free
OUT_COLUMNS = ("id", "sequence", "length", "E1", "LoRA_snapshot", "BMF", "note")
NOTE_OK = "ok"
NOTE_LONG = f"length > {LEN_PAM_MAX}: outside the {LEN_MIN}-{LEN_PAM_MAX} aa range on which the metric was evaluated"
RECORDED_PACKAGES = ("torch", "esm", "transformers", "peft", "numpy", "biopython", "safetensors")
META_NOTE = (
    "E1 is read on the frozen reference ruler; it is not a probability; thresholds are not validated on this ruler"
)


def positive_int(text: str) -> int:
    """Argument type of ``--batch``: a whole number of at least 1.

    Raises:
        argparse.ArgumentTypeError: for anything else; ``argparse`` turns it into a usage message and exit status 2.
    """
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of ``score-e1``."""
    parser = argparse.ArgumentParser(prog="score-e1", description="Score peptides with the frozen E1 head.")
    parser.add_argument("--input", required=True, help="FASTA or TSV/CSV (columns id/row_id and sequence)")
    parser.add_argument("--out", required=True, help="output TSV (must not exist)")
    parser.add_argument("--model-dir", required=True, help="the model/ folder of this package")
    parser.add_argument(
        "--esmc-dir",
        required=True,
        help="folder with the ESM-C 600M files (config.json, model.safetensors, tokenizer files)",
    )
    parser.add_argument(
        "--order",
        default="sorted",
        choices=["sorted", "given"],
        help="batch order: sorted by (length, sequence) [default; independent of row order] or the file order",
    )
    parser.add_argument("--batch", type=positive_int, default=32, help="sequences per GPU batch, at least 1")
    parser.add_argument(
        "--skip-esmc-hash",
        action="store_true",
        help="do not hash model.safetensors (2.3 GB); also lets the run go on (with a WARNING) "
        "when there is no SHA256SUMS.txt next to --model-dir",
    )
    parser.add_argument("--compare", default=None, help="an expected-output TSV to compare E1 with")
    parser.add_argument("--tol", type=float, default=0.05, help="max |dE1| that still counts as a match for --compare")
    return parser


def fail(message: str, code: int = 2) -> None:
    """Print ``message`` and leave with exit status ``code`` (2: the input or the set-up cannot be used)."""
    print(message)
    sys.exit(code)


def load_frozen_tables(model_dir: Path) -> tuple[dict, dict, dict]:
    """Reference ruler, LoRA hyper-parameters and BMF arrays from the model folder."""
    with open(model_dir / "reference_stats.json", encoding="utf-8") as f:
        ruler = json.load(f)
    with open(model_dir / "LORA_CONFIG.json", encoding="utf-8") as f:
        lora_config = json.load(f)["lora"]
    with np.load(model_dir / "bmf" / "bmf_v1.npz", allow_pickle=False) as npz:
        bmf_params = {key: npz[key] for key in npz.files}
    return ruler, lora_config, bmf_params


def write_scores(path, ids, seqs, e1, lora, bmf) -> None:
    """Write the output table to a new file (mode "x": never overwrites).

    The scores are written with ``repr(float)``, i.e. without loss.
    """
    with open(path, "x", encoding="utf-8", newline="") as f:
        f.write("\t".join(OUT_COLUMNS) + "\n")
        for i, s, x, lo, b in zip(ids, seqs, e1, lora, bmf, strict=True):
            note = NOTE_OK if len(s) <= LEN_PAM_MAX else NOTE_LONG
            f.write(f"{i}\t{s}\t{len(s)}\t{float(x)!r}\t{float(lo)!r}\t{float(b)!r}\t{note}\n")


def package_versions(names=RECORDED_PACKAGES) -> dict:
    """Installed version of each package, or None if it is not installed. Goes into the meta.json."""
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def score_on_gpu(seqs, esmc_dir, model_dir, lora_config, bmf_params, ruler, order, batch):
    """Run the two heads on the GPU. Returns E1, the LoRA snapshot logit and the BMF logit, each ``[n]``."""
    from amp_classifier import esmc

    b3 = b3_features(seqs)
    embedder = esmc.Embedder(esmc_dir)
    embedding = embedder.embed(seqs, order=order, batch=batch)
    embedder.close()  # frees the encoder's GPU memory before the LoRA model is built
    del embedder
    bmf = np.asarray(bmf_decision(bmf_params, embedding, b3), dtype=np.float64)
    scorer = esmc.LoraScorer(esmc_dir, int(lora_config["r"]), lora_config["alpha"], lora_config["dropout"])
    logits = {}
    for seed in SEEDS:
        for epoch in SNAP_EPOCHS:
            scorer.load(model_dir / "lora" / f"lora_s{seed}_e{epoch}.pt")
            logits[(seed, epoch)] = scorer.logits(seqs, order=order, batch=batch)
    lora = mean_snapshot_logits(logits)
    return e1_score(lora, bmf, ruler), lora, bmf


def require_gpu() -> str:
    """Print the GPU line and return the GPU name; leave with status 2 if there is no CUDA device."""
    import torch

    if not torch.cuda.is_available():
        fail("CUDA is not available: this scorer needs a GPU")
    free, total = torch.cuda.mem_get_info()
    name = torch.cuda.get_device_name(0)
    print(f"GPU {name}, {free / 2**30:.1f} of {total / 2**30:.1f} GiB free; torch {torch.__version__}")
    if free < MIN_FREE_GPU_GIB * 2**30:
        print(f"warning: less than {MIN_FREE_GPU_GIB} GiB GPU memory free")
    return name


def main(argv=None) -> None:
    """Score the peptides named on the command line (see the module docstring)."""
    args = build_parser().parse_args(argv)
    # keep Hugging Face libraries from touching the network; must be set before torch / esm are imported
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    out = Path(args.out)
    meta_path = Path(str(out) + ".meta.json")
    if out.exists() or meta_path.exists():
        fail("refusing to overwrite " + str(out))
    folder = out.resolve().parent
    if not folder.is_dir():
        fail(f"the folder of --out does not exist: {folder}")
    try:
        ids, seqs = read_input(args.input)
        check_input(ids, seqs)
    except Exception as e:
        fail(f"input error: {e}")

    if args.compare and not Path(args.compare).is_file():
        fail(f"--compare file not found: {args.compare}")
    model_dir = Path(args.model_dir)
    needed = [model_dir / "bmf" / "bmf_v1.npz", model_dir / "reference_stats.json", model_dir / "LORA_CONFIG.json"]
    needed += [model_dir / "lora" / f"lora_s{seed}_e{epoch}.pt" for seed in SEEDS for epoch in SNAP_EPOCHS]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        fail(f"model folder incomplete, missing: {missing}")
    esmc_dir = Path(args.esmc_dir)
    weights = esmc_dir / "model.safetensors"
    if not weights.is_file():
        fail("no model.safetensors in --esmc-dir " + str(esmc_dir))
    required = [p.relative_to(model_dir).as_posix() for p in needed]
    try:
        print(verify_model_files(model_dir, required, allow_missing_manifest=args.skip_esmc_hash))
    except ValueError as e:
        fail(f"model check failed: {e}")
    if not args.skip_esmc_hash:
        digest = sha256_file(weights)
        if digest != ESMC_WEIGHTS_SHA256:
            fail(
                "ESM-C weights hash differs from the one E1 was trained with:\n"
                f"  got  {digest}\n  want {ESMC_WEIGHTS_SHA256}\n"
                "(use --skip-esmc-hash to go on anyway; scores are then not guaranteed)"
            )
        print("ESM-C weights hash matches")

    ruler, lora_config, bmf_params = load_frozen_tables(model_dir)
    gpu = require_gpu()

    start = time.time()
    e1, lora, bmf = score_on_gpu(seqs, esmc_dir, model_dir, lora_config, bmf_params, ruler, args.order, args.batch)
    seconds = time.time() - start

    write_scores(out, ids, seqs, e1, lora, bmf)
    meta = {
        "n": len(ids),
        "order": args.order,
        "batch": args.batch,
        "seconds": round(seconds, 1),
        "input_sha256": sha256_file(args.input),
        "esmc_dir": str(esmc_dir),
        "model_dir": str(model_dir),
        "gpu": gpu,
        "python": sys.version.split()[0],
        "versions": package_versions(),
        "note": META_NOTE,
    }
    with open(meta_path, "x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(f"scored {len(ids)} sequences in {seconds:.0f} s -> {out}")
    if args.compare:
        try:
            matches = compare_with(args.compare, ids, list(e1), args.tol, seqs)
        except ValueError as e:  # a repeated id (or a value that is not a number) in the expected table
            print(f"COMPARE FAILED: {e}")
            matches = False
        if not matches:
            sys.exit(3)


if __name__ == "__main__":
    main()
