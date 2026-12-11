#!/usr/bin/env python3
"""Hemolysis-risk score from frozen ESM-C 600M + a linear head (this package, model/h3_esmc_head_v1.npz).

Score = logit of a logistic regression on [mean over residues of ESM-C hidden state 34 (1152 values), c_term_amide flag], standardised with the training mean/scale.
Higher = more hemolytic-like. It is a ranking score, not a probability, and there is no pass line. Label definition: HC50 <= 100 uM on human red blood cells (see README).
The ESM-C weights are NOT part of this package: give the folder of the HF snapshot with --esmc-dir (see docs/ESMC_SOURCE.md). fp32, no autocast, TF32 off.
Identical sequences are embedded once, so identical sequences (same c_term) always get exactly the same score.
Input: FASTA or TSV/CSV (id, sequence, optional c_term = amide/free/unknown). 20 standard amino acids, 6-40 aa (trained on 10-20 aa).
Usage:  python code/score_esmc_head.py --input example_input.tsv --esmc-dir /path/to/ESMC-600M --out esmc_out.tsv
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

for _k, _v in dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", CUDA_CACHE_DISABLE="1").items():
    os.environ.setdefault(_k, _v)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import h3_common as C  # noqa: E402

PKG = HERE.parent
HEAD_PATH = PKG / "model" / "h3_esmc_head_v1.npz"
INFO_PATH = PKG / "model" / "MODEL_INFO.json"
FP_PATH = PKG / "model" / "esmc_fingerprint.npz"
LAYER = 34  # hidden_states index ("from_end_3" of the 36 transformer blocks)
EMB_DIM = 1152  # width of the ESM-C 600M hidden state
SEED = 20261206  # torch seed set when the model is loaded (the forward pass has no random part)
CTERM_VALUES = ("amide", "free", "unknown")
# SHA-256 of the three small files in model/ (the same values as their lines in SHA256SUMS.txt); check_model_files() compares the files with them at run time.
MODEL_FILES_SHA256 = {
    "h3_esmc_head_v1.npz": "056a6b3fe2bb4ba030b127fe83979fc9c954ccdd741c29f856815bf09ad6833e",
    "esmc_fingerprint.npz": "33b3826f3b351766df79c0915d9264fc3bd6e2bdf4262895901cdacf90c5c281",
    "MODEL_INFO.json": "abdcf04db6638a0b2be5d383a4345250f40703946020c87fe91197974d53ff27",
}


def check_model_files(model_dir=None, pins=None):
    """Returns a list of problems: the head, the fingerprint file and MODEL_INFO.json must have the pinned SHA-256, and the arrays of the head must be the ones MODEL_INFO.json describes
    (names, shapes, finite values, c_term_neutral = training mean of the amide flag)."""
    d = Path(model_dir) if model_dir is not None else HEAD_PATH.parent
    bad = C.check_pinned_files(d, MODEL_FILES_SHA256 if pins is None else pins, prefix="model/")
    if bad:
        return bad
    try:
        info = json.loads((d / "MODEL_INFO.json").read_text(encoding="utf-8"))
        with np.load(d / HEAD_PATH.name, allow_pickle=False) as h:  # closed on exit: an open npz keeps the file locked on Windows
            spec, mean_amide = info["arrays"], info["training"]["c_term_amide_training_mean"]
            if sorted(h.files) != sorted(spec):
                bad.append(f"the head file has the arrays {sorted(h.files)}, MODEL_INFO.json lists {sorted(spec)}")
            for k, v in spec.items():
                if k in h.files:
                    want = () if v == "scalar" else (int(v),)
                    arr = h[k]
                    if arr.shape != want:
                        bad.append(f"head array {k}: shape {arr.shape}, MODEL_INFO.json says {want}")
                    if not np.isfinite(arr).all():
                        bad.append(f"head array {k}: not finite")
            # written as 'not ... <= tol' on purpose: a NaN compares False and so counts as a mismatch
            if "c_term_neutral" in h.files and not abs(float(h["c_term_neutral"]) - float(mean_amide)) <= 1e-12:
                bad.append(f"head c_term_neutral {float(h['c_term_neutral'])!r} differs from c_term_amide_training_mean {mean_amide!r} in MODEL_INFO.json")
    except Exception as e:  # noqa: BLE001
        bad.append(f"cannot cross-check the head with MODEL_INFO.json: {type(e).__name__}: {str(e)[:150]}")
    return bad


def load_head():
    """The arrays of the linear head as a dict (mean, scale, coef, intercept, c_term_neutral); exits with a list of problems if the files in model/ fail check_model_files()."""
    bad = check_model_files()
    if bad:
        sys.exit("the files in model/ do not match the pinned hashes or MODEL_INFO.json (damaged or replaced?):\n  " + "\n  ".join(bad))
    with np.load(HEAD_PATH, allow_pickle=False) as h:
        return {k: h[k] for k in h.files}


def check_esmc_dir(esmc_dir, skip_hash=False):
    """Returns a list of problems. With skip_hash the 2.3 GB file is only checked for its size (the small files are always hashed)."""
    info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
    d = Path(esmc_dir)
    if not d.is_dir():
        return [f"not a folder: {d}"]
    return C.check_pinned_files(d, info["esmc_files_sha256"], sizes=info["esmc_files_bytes"] if skip_hash else None, size_only=("model.safetensors",) if skip_hash else ())


def require_device(device):
    """Exit with one line if CUDA was asked for but is not available."""
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            sys.exit("--device cuda was requested but no usable CUDA GPU was found (use --device cpu or auto)")


class Embedder:
    """ESM-C 600M, mean over residue positions of hidden_states[34]. Identical procedure to the one the head was trained with."""

    def __init__(self, esmc_dir, device="auto"):
        import torch
        from esm.models.esmc import EsmcModel
        from tokenizers import Tokenizer
        self.torch = torch
        torch.manual_seed(SEED)
        torch.set_float32_matmul_precision("highest")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        d = Path(esmc_dir)
        try:
            self.model = EsmcModel.from_pretrained(d, device="cpu", dtype=torch.float32, attn_implementation="sdpa", local_files_only=True)
        except Exception as e:  # noqa: BLE001
            sys.exit(f"the ESM-C model could not be loaded from {d}: {type(e).__name__}: {str(e)[:200]} (damaged or wrong files? run without --no-hash-check)")
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.model.eval().float().to(self.dev)
        self.CLS, self.EOS, self.PAD = (self.tok.token_to_id(t) for t in ("<cls>", "<eos>", "<pad>"))

    def embed(self, seqs, batch=C.DEFAULT_BATCH_SIZE):
        """Float32 array (len(seqs) x EMB_DIM), one row per sequence in the given order. Batches are cut from the sequences sorted by (length, position), so which sequences share a batch
        (and thus the padding) depends on the order of the input; different batches can give an embedding that differs in its last bits (also for different --batch-size values)."""
        torch = self.torch
        order = sorted(range(len(seqs)), key=lambda i: (len(seqs[i]), i))
        out = np.zeros((len(seqs), EMB_DIM), dtype=np.float32)
        with torch.inference_mode():
            for b in range(0, len(order), batch):
                idx = order[b:b + batch]
                data = [[self.CLS, *self.tok.encode(seqs[i], add_special_tokens=False).ids, self.EOS] for i in idx]
                w = max(len(x) for x in data)
                ids = torch.full((len(idx), w), self.PAD, dtype=torch.long, device=self.dev)
                mask = torch.zeros((len(idx), w), dtype=torch.bool, device=self.dev)
                for j, x in enumerate(data):
                    ids[j, :len(x)] = torch.tensor(x, device=self.dev)
                    mask[j, :len(x)] = True
                hs = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=True, return_dict=True).hidden_states
                out[idx] = torch.stack([hs[LAYER][j, 1:1 + len(seqs[i])].mean(0) for j, i in enumerate(idx)]).float().cpu().numpy()
        assert np.isfinite(out).all()
        return out


def fingerprint_ok(emb, thr=C.DEFAULT_FP_THRESHOLD):
    """cosine between this machine's embeddings of 3 fixed synthetic peptides and the reference vectors stored with the package."""
    with np.load(FP_PATH, allow_pickle=False) as fp:
        seqs = [str(s) for s in fp["seqs"]]
        r = fp["vectors"].astype(np.float64)
    e = emb.embed(seqs, batch=3).astype(np.float64)
    cos = [float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))) for a, b in zip(e, r)]
    return min(cos), min(cos) >= thr


def head_scores(E, c_terms, head):
    """Linear head on the embeddings E (n x 1152) with the c_term ('amide' / 'free' / 'unknown') of each row; returns (scores, flags), two float64 arrays of length n.
    flag = 1 for amide, 0 for free, c_term_neutral (the training mean of the flag) for unknown; score = standardised [embedding, flag] @ coef + intercept (a logit, not a probability)."""
    bad = sorted({repr(c) for c in c_terms if c not in CTERM_VALUES})
    if bad:
        raise ValueError(f"head_scores: c_term must be 'amide', 'free' or 'unknown', got {', '.join(bad)}")
    flag = np.array([1.0 if c == "amide" else 0.0 if c == "free" else float(head["c_term_neutral"]) for c in c_terms])
    X = np.hstack([E.astype(np.float64), flag[:, None]])
    z = (X - head["mean"]) / head["scale"]
    return z @ head["coef"] + float(head["intercept"][0]), flag


def score(rows, esmc_dir, device="auto", batch=C.DEFAULT_BATCH_SIZE, skip_hash=False, quiet=False, fp_threshold=C.DEFAULT_FP_THRESHOLD, checked=False):
    """checked=True: the caller has already run check_esmc_dir with the same skip_hash."""
    if not checked:
        bad = check_esmc_dir(esmc_dir, skip_hash)
        if bad:
            sys.exit("ESM-C folder does not match the pinned snapshot (docs/ESMC_SOURCE.md):\n  " + "\n  ".join(bad))
    require_device(device)
    head = load_head()  # also checks the small files in model/; before the 2.3 GB model is loaded, so a replaced head stops the run early
    emb = Embedder(esmc_dir, device)
    cmin, ok = fingerprint_ok(emb, fp_threshold)
    if not quiet:
        print(f"fingerprint: min cosine to the reference vectors {cmin:.12f} on {emb.dev} ({'ok' if ok else 'BELOW ' + str(fp_threshold)})")
    if not ok:
        sys.exit(f"the ESM-C embeddings on this machine do not match the reference (min cosine {cmin:.12f} < {fp_threshold}): library or weights mismatch; see docs/ENV.json. (Only if you know why, lower --fingerprint-threshold.)")
    uniq = list(dict.fromkeys(r["sequence"] for r in rows))  # identical sequences are embedded once, in order of first appearance
    pos = {s: i for i, s in enumerate(uniq)}
    Eu = emb.embed(uniq, batch)
    keys = list(dict.fromkeys((r["sequence"], r["c_term"]) for r in rows))  # one score per distinct (sequence, c_term): identical rows get exactly the same number
    kpos = {k: i for i, k in enumerate(keys)}
    sk, fk = head_scores(Eu[[pos[k[0]] for k in keys]], [k[1] for k in keys], head)
    ix = [kpos[(r["sequence"], r["c_term"])] for r in rows]
    return sk[ix], fk[ix], {"device": emb.dev, "fingerprint_min_cosine": cmin, "unique_sequences": len(uniq)}


def main():
    C.safe_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--esmc-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--batch-size", type=int, default=C.DEFAULT_BATCH_SIZE, help="peptides per forward pass; memory grows with it (default %(default)s)")
    ap.add_argument("--no-hash-check", action="store_true", help="skip the 2.3 GB model.safetensors hash (its size and the small files are still checked)")
    ap.add_argument("--fingerprint-threshold", type=float, default=C.DEFAULT_FP_THRESHOLD, help="minimum cosine of the 3 probe embeddings to the stored reference vectors")
    a = ap.parse_args()
    if a.batch_size < 1:
        sys.exit("--batch-size must be at least 1")
    out = Path(a.out)
    try:
        if out.exists():
            sys.exit(f"refusing to overwrite {out}")
        if not out.resolve().parent.is_dir():
            sys.exit(f"output folder does not exist: {out.resolve().parent}")
    except OSError as e:
        sys.exit(f"cannot use the output path: {e}")
    try:
        rows = C.read_input(a.input)
    except (ValueError, OSError) as e:
        sys.exit(f"input error: {e}")
    s, _flag, meta = score(rows, a.esmc_dir, a.device, a.batch_size, a.no_hash_check, fp_threshold=a.fingerprint_threshold)
    try:
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(("id", "sequence", "length", "c_term_used", "esmc_head_score", "note"))
            for r, sc in zip(rows, s):
                w.writerow((r["id"], r["sequence"], len(r["sequence"]), r["c_term"], format(float(sc), ".6f"), C.length_note(len(r["sequence"]))))
    except OSError as e:
        sys.exit(f"cannot write {out}: {e}")
    print(f"scored {len(rows)} sequences on {meta['device']} -> {out}")


if __name__ == "__main__":
    main()
