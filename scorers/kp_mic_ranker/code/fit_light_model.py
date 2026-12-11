"""Refit or verify the independent CPU-only 28-feature fallback on A development entities."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE))
from peptide_features import describe, light_predict

DATA_SHA = "e29b962173aa44a8d434402b2ae0ae0c836649af8b0441e3b55b14eddf6490d5"


def fit(x, strength, lab, train):
    """Light-model weights fitted on the rows in train: a ridge rank head on the exact-MIC rows and a logistic class head on
    the rows with a known 16 uM label, each on its own standardised features, plus the sorted rank reference."""
    exact = train & np.isfinite(strength)
    known = train & np.isin(lab, (0, 1))
    weights = {}
    for prefix, ids, target, estimator in (
        ("rank", exact, strength, Ridge(alpha=20.0, solver="svd")),
        ("class", known, lab, LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000, tol=1e-10)),
    ):
        scaler = StandardScaler().fit(x[ids])
        estimator.fit(scaler.transform(x[ids]), target[ids])
        weights.update({prefix + "_mean": scaler.mean_, prefix + "_scale": scaler.scale_,
                        prefix + "_coef": np.asarray(estimator.coef_).reshape(-1),
                        prefix + "_bias": float(np.asarray(estimator.intercept_).item())})
        if prefix == "rank":
            weights["rank_reference"] = np.sort(estimator.predict(scaler.transform(x[ids])))
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Create a new NPZ weight file. Default verifies the included weights.")
    args = parser.parse_args()
    tsv = ROOT / "data" / "dev_entities.tsv"
    if hashlib.sha256(tsv.read_bytes()).hexdigest() != DATA_SHA:
        raise ValueError("Development data fingerprint mismatch")
    with tsv.open(encoding="utf-8-sig", newline="") as handle:
        full = list(csv.DictReader(handle, delimiter="\t"))
    with np.load(ROOT / "replay" / "oof_scores.npz", allow_pickle=False) as f:
        source_row = f["dev_row_1based"]
        fold = f["original__fold"]
        archived = f["phys28"]
    assert np.array_equal(source_row, [i + 1 for i, r in enumerate(full) if r["setting"] == "A"])
    rows = [full[i - 1] for i in source_row]
    x = np.vstack([describe(r["seq"], r["form"])[0] for r in rows])
    np.testing.assert_allclose(x, archived, rtol=1e-12, atol=1e-12)
    win = (x[:, 0] >= 10) & (x[:, 0] <= 20)
    y = np.array([-float(r["lo"]) if r["type"] == "exact" else np.nan for r in rows])
    lab = np.array([int(r["lab16"]) for r in rows])
    exact, known = win & np.isfinite(y), win & np.isin(lab, (0, 1))
    assert (len(rows), win.sum(), exact.sum(), known.sum()) == (490, 314, 186, 305)
    rank, prob, prior = [np.full(len(x), np.nan) for _ in range(3)]
    for f in (1, 2, 3, 4, 5):
        tr, va = win & (fold != f), win & (fold == f)
        pred = light_predict(x[va], fit(x, y, lab, tr))
        rank[va], prob[va] = pred["rank_score"], pred["p16"]
        prior[va] = np.mean(lab[tr & known])
    all_weights = fit(x, y, lab, win)
    if args.export:
        with args.export.open("xb") as dest:
            np.savez(dest, **all_weights)
    else:
        with np.load(CODE / "light_model.npz", allow_pickle=False) as saved:
            assert set(saved.files) == set(all_weights)
            for key, value in all_weights.items():
                np.testing.assert_allclose(value, saved[key], rtol=1e-7, atol=1e-8)
    metrics = dict(coverage="original strict five-fold, A development, length 10..20",
                   exact_n=int(exact.sum()), lab16_n=int(known.sum()),
                   spearman=float(spearmanr(y[exact], rank[exact]).statistic),
                   auroc16=float(roc_auc_score(lab[known], prob[known])),
                   brier16=float(brier_score_loss(lab[known], prob[known])),
                   prevalence_reference_brier=float(brier_score_loss(lab[known], prior[known])))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
