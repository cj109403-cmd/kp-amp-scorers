# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : CPU runner for the published APEX 8-model ensemble (per-pathogen MIC in uM); re-implements only the glue code (vocab, one-hot, 10**(6-raw), mean) so that it runs without CUDA.
# Inputs  : --input FASTA --out TSV, or --validate N; the APEX repository (env APEX_DIR or <KP>/data_raw/apexgo/20261201/repo/optimization/apex_oracle).
# Outputs : TSV with id, sequence, length and predicted MIC per pathogen.
# Runs from this pack alone: no (needs the APEX repository and weights)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = f682bef62807a4ef
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""CPU runner for the published APEX pathogen models (8-model ensemble, per-pathogen MIC in uM).

Why a wrapper: the upstream APEX_predict.py calls .cuda() (the WSL env 'apex_env' is CPU-only torch 1.11) and imports
matplotlib through utils.py.  This file re-implements ONLY the glue, byte-for-byte equivalent logic:
  - make_vocab() and onehot_encoding()  copied verbatim from optimization/apex_oracle/utils.py
  - predict_APEX() logic copied from optimization/apex_oracle/APEX_predict.py (10 ** (6 - raw), mean over the 8 models),
    with map_location='cpu' and no .cuda().
Model files are loaded only after the pickle audit (scripts/pickle_audit.py) showed they import nothing but
torch.nn modules, APEX_models classes, collections.OrderedDict and set.

Run (WSL):  <python of the apex_env env> -I run_apex.py --validate N
            <python of the apex_env env> -I run_apex.py --input x.fasta --out y.tsv
"""
import sys, os, glob, argparse, hashlib, math, csv
import numpy as np

APEX_DIR = os.environ.get("APEX_DIR", os.path.join(os.environ.get("KP", "external"), "data_raw/apexgo/20261201/repo/optimization/apex_oracle"))
sys.path.insert(0, APEX_DIR)
import torch  # noqa: E402
from APEX_models import AMP_model, PeptideEmbeddings  # noqa: E402,F401  (classes the pickles refer to)

PATHOGENS = [
    "A. baumannii ATCC 19606", "E. coli ATCC 11775", "E. coli AIG221", "E. coli AIG222", "K. pneumoniae ATCC 13883",
    "P. aeruginosa PA01", "P. aeruginosa PA14", "S. aureus ATCC 12600", "S. aureus (ATCC BAA-1556) - MRSA",
    "vancomycin-resistant E. faecalis ATCC 700802", "vancomycin-resistant E. faecium ATCC 700221",
]
KP_COL = 4
MAX_LEN = 52


# ---- verbatim from utils.py -------------------------------------------------------------------------------
def make_vocab():
    word2idx = {}
    idx2word = {}
    word2idx['0'] = 0
    word2idx['1'] = 1
    word2idx['2'] = 2
    word2idx['A'] = 3
    word2idx['C'] = 4
    word2idx['D'] = 5
    word2idx['E'] = 6
    word2idx['F'] = 7
    word2idx['G'] = 8
    word2idx['H'] = 9
    word2idx['I'] = 10
    word2idx['K'] = 11
    word2idx['L'] = 12
    word2idx['M'] = 13
    word2idx['N'] = 14
    word2idx['P'] = 15
    word2idx['Q'] = 16
    word2idx['R'] = 17
    word2idx['S'] = 18
    word2idx['T'] = 19
    word2idx['V'] = 20
    word2idx['W'] = 21
    word2idx['Y'] = 22
    for key, value in word2idx.items():
        idx2word[value] = key
    return word2idx, idx2word


def onehot_encoding(seq_list_, max_len, word2idx):
    seq_list = [i for i in seq_list_]
    X = np.zeros((len(seq_list), max_len)).astype(int)
    AA_mask = []
    nonAA_mask = []
    for i in range(len(seq_list)):
        if len(seq_list[i]) >= max_len - 2:
            a_seq = '1' + seq_list[i][:max_len - 2].upper() + '2'
        else:
            a_seq = '1' + seq_list[i].upper() + '2'
        if len(a_seq) > max_len:
            iter_num = max_len
        else:
            iter_num = len(a_seq)
        for j in range(iter_num):
            if a_seq[j] not in word2idx:
                continue
            else:
                X[i, j] = word2idx[a_seq[j]]
        tmp = np.zeros(max_len)
        tmp[1:iter_num + 1] = 1
        AA_mask.append(tmp.astype(int))
        nonAA_mask.append((1 - tmp).astype(int))
    return np.array(X)
# -----------------------------------------------------------------------------------------------------------

word2idx, idx2word = make_vocab()


def load_models():
    files = sorted(glob.glob(f"{APEX_DIR}/APEX_pathogen_models/APEX_*"))
    models = []
    for f in files:
        m = torch.load(f, map_location="cpu")
        m.eval()
        models.append(m)
    return files, models


def predict(models, seqs, batch_size=256):
    """returns (n, 11) predicted MIC in uM, mean over the ensemble (mean of MICs, as upstream does)"""
    total = None
    for m in models:
        parts = []
        for i in range(int(math.ceil(len(seqs) / float(batch_size)))):
            batch = seqs[i * batch_size:(i + 1) * batch_size]
            X = torch.LongTensor(onehot_encoding(batch, MAX_LEN, word2idx))
            with torch.no_grad():
                raw = m(X).cpu().detach().numpy()
            parts.append(10 ** (6 - raw))
        pred = np.vstack(parts)
        total = pred if total is None else total + pred
    return total / float(len(models))


def read_fasta(path):
    recs, h, cur = [], None, []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if h is not None:
                recs.append((h, "".join(cur)))
            h, cur = line[1:].split()[0], []
        else:
            cur.append(line)
    if h is not None:
        recs.append((h, "".join(cur)))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", type=int, default=0, help="score the first N rows of init_data/init_seqs.csv and compare with init_data/mean_scores.csv")
    ap.add_argument("--input")
    ap.add_argument("--out")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    files, models = load_models()
    print("models loaded:", len(models), file=sys.stderr)
    for f in files:
        print("  ", os.path.basename(f), hashlib.sha256(open(f, "rb").read()).hexdigest()[:16], file=sys.stderr)
    if a.validate:
        init = [l.strip() for l in open(f"{APEX_DIR}/init_data/init_seqs.csv") if l.strip()][:a.validate]
        ref_mean = np.loadtxt(f"{APEX_DIR}/init_data/mean_scores.csv")[:a.validate]
        ref_gn = np.loadtxt(f"{APEX_DIR}/init_data/gramnegonly_mean_scores.csv")[:a.validate]
        init_t = [x[:150] for x in init]  # upstream trims to 150 chars
        P = predict(models, init_t)
        s_mean = -P.mean(axis=1)
        s_gn = -P[:, :7].mean(axis=1) - 100 * (32 - P[:, 7:]).clip(min=0).sum(axis=1)
        for name, mine, ref in (("mean", s_mean, ref_mean), ("gramnegonly_mean", s_gn, ref_gn)):
            d = np.abs(mine - ref)
            rel = d / np.maximum(1e-9, np.abs(ref))
            from scipy.stats import spearmanr
            print(f"VALIDATE {name}: n={len(ref)} max_abs_diff={d.max():.6g} median_abs_diff={np.median(d):.6g} "
                  f"max_rel_diff={rel.max():.3g} spearman={spearmanr(mine, ref).correlation:.8f}")
        print("lengths of validation seqs: min", min(map(len, init)), "max", max(map(len, init)))
        return
    recs = read_fasta(a.input)
    P = predict(models, [s for _, s in recs])
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "sequence", "length", "apex_Kp13883_MIC_uM", "apex_mean11_MIC_uM", "apex_min11_MIC_uM", "apex_gramneg7_mean_MIC_uM"] + ["MIC_" + p for p in PATHOGENS] + ["note"])
        for (i, s), row in zip(recs, P):
            note = "length>50: upstream truncates to first 50 aa (out of range)" if len(s) > 50 else ""
            w.writerow([i, s, len(s), f"{row[KP_COL]:.6g}", f"{row.mean():.6g}", f"{row.min():.6g}", f"{row[:7].mean():.6g}"] + [f"{x:.6g}" for x in row] + [note])
    print("wrote", a.out, file=sys.stderr)


if __name__ == "__main__":
    main()
