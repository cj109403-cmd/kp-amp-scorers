"""Rebuild the development family graph, fold assignments and ranking metrics on CPU.

Run with no arguments for a read-only audit. The four primary assignments also
refit the eight-family correction from cached pooled features and the protected
inner-fold base scores. The eight additional assignments use recorded OOF
scores for the two accepted scorers. No language-model fitting takes place.
"""
import argparse
import csv
import hashlib
import importlib.util
import os
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ("original", "repeat37", "repeat137", "repeat1037")
EXTRA = tuple(f"extra{seed}" for seed in (260401, 260407, 260411, 260417, 260421, 260429, 260437, 260443))
ARMS = ("current", "screen", "tail_evidence", "helix_view", "local_strong", "token_windows", "assay_neighbors", "absolute_mic")
CASES = ("KIKWLKAMKSIAKFIAKK", "KIKIGLKLATKLSLNNKL", "VRLIVAVRIWRRG")
DATA_SHA = "e29b962173aa44a8d434402b2ae0ae0c836649af8b0441e3b55b14eddf6490d5"
FEATURES_SHA = "5e2e3e59ebc02bec92b9daab167c280d8d1dfc41faaea5b14dcf2ed44812ab53"

def load_sibling(name):
    path = Path(__file__).resolve().with_name(name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

replay_math = load_sibling("replay_math")

def check_hash(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Input hash mismatch for {path.name}")

def in_window(rows):
    """Boolean mask of the rows whose length is inside the 10-20 aa scoring window."""
    return np.array([10 <= int(r["len"]) <= 20 for r in rows])

def budget_ties(ids):
    """Deterministic tie-break key of every development entity in the budget selection (ids = 0-based table rows)."""
    return np.array([hashlib.sha256(f"budget-v1-{i+1}".encode()).hexdigest() for i in ids])

def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))

def repaired_groups(rows):
    """Merge original units joined by any full-length normalized edit similarity >= 0.80."""
    units = [r["unit"] for r in rows]
    union = replay_math.Union(units)
    unit_of_sequence = {}
    for r in rows:
        previous = unit_of_sequence.setdefault(r["seq"], r["unit"])
        union.unite(previous, r["unit"])
    sequences = sorted(unit_of_sequence)
    masks = {s: replay_math.bits(s) for s in sequences}
    for a, b in combinations(sequences, 2):
        max_length = max(len(a), len(b))
        if abs(len(a) - len(b)) <= max_length // 5 and 5 * replay_math.distance(a, b, masks[a]) <= max_length:
            union.unite(unit_of_sequence[a], unit_of_sequence[b])
    groups = {}
    for unit in units:
        groups.setdefault(union.root(unit), []).append(unit)
    canonical = {key: min(members) for key, members in groups.items()}
    result = np.array([canonical[union.root(u)] for u in units])
    if len(set(result)) != 273:
        raise ValueError("Family reconstruction changed")
    return result

def refit_corrections(rep, fold, family, rows, features, arrays):
    """Train only on window-exact outer-training entities with inner-OOF scores."""
    active = np.array([-float(r["lo"]) if r["type"] == "exact" else np.nan for r in rows])
    window = in_window(rows)
    rank, screen = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for f in range(1, 6):
        inner = arrays[f"{rep}__inner_fold_{f}"]
        iquery = np.flatnonzero(fold == f)
        np.testing.assert_array_equal(inner == 0, fold == f)
        if set(inner) != {0, 1, 2, 3} or len(set(zip(inner, family))) != len(set(family)):
            raise ValueError("Inner family boundary breached")
        itrain = np.flatnonzero((fold != f) & window & np.isfinite(active))
        pct = arrays[f"{rep}__mean_pct_{f}"]
        threshold = arrays[f"{rep}__threshold_pct_{f}"]
        parameters, _ = replay_math.train_part(features, family, itrain, pct[itrain], active[itrain], 20261204 + f)
        delta, _ = replay_math.predict(parameters, [x[iquery] for x in features])
        rank[iquery] = pct[iquery] + delta
        screen[iquery] = (pct[iquery] + threshold[iquery]) / 2
    return rank, screen

def chosen(k, fold, family, window, scores, ties):
    """Indices of the k selected entities: seats per fold by Hamilton quota, best score first, one entity per family,
    ties broken by the ties keys."""
    fold_ids = range(1, 6)
    candidates = [np.flatnonzero(window & (fold == f)) for f in fold_ids]
    quota = replay_math._hamilton(k, [len(c) for c in candidates], [len(set(family[c])) for c in candidates])
    out = []
    for cand, seats in zip(candidates, quota):
        if seats == 0:
            continue
        used = set()
        for idx in cand[np.lexsort((ties[cand], -scores[cand]))]:
            if family[idx] in used:
                continue
            used.add(family[idx])
            out.append(idx)
            if len(used) == seats:
                break
        if len(used) != seats:
            raise ValueError("Unfilled fold budget")
    if len(out) != k or len(set(family[out])) != k:
        raise ValueError("Family cap or total budget mismatch")
    return out

def refit_difference(key, values, archived):
    """Largest absolute refit-vs-archive difference; a non-finite value on either side is an error."""
    if not (np.isfinite(values).all() and np.isfinite(archived).all()):
        raise ValueError(f"{key}: non-finite score in the refit or in the archive")
    diff = float(np.max(np.abs(values - archived)))
    if diff > 1e-12:
        raise ValueError(f"{key} refit changed by {diff:.3g}")
    return diff

def one_result(rep, experiment, score_name, scores, fold, family, rows, ties):
    """Replay statistics of one score vector: Spearman and AUROC in the 10-20 aa window, hits at budgets 50 and 100,
    ranks of the strong entities and of the three named cases."""
    if len(scores) != len(rows) or not np.isfinite(scores).all():
        raise ValueError("Missing entity score")
    window = in_window(rows)
    exact = window & np.array([r["type"] == "exact" for r in rows])
    labels = np.array([int(r["lab16"]) for r in rows])
    lab4 = np.array([int(r["lab4"]) for r in rows])
    known = window & (labels >= 0)
    if (sum(window), sum(exact), sum(known), sum(labels[known] == 1), sum(lab4[exact] == 1)) != (314, 186, 305, 110, 26):
        raise ValueError("Endpoint population mismatch")
    target = [-float(row["lo"]) for row, valid in zip(rows, exact) if valid]
    ranks = rankdata(-scores[exact])
    strong = ranks[lab4[exact] == 1]
    budget = {k: chosen(k, fold, family, window, scores, ties) for k in (50, 100)}
    stats = dict(assignment=rep, experiment=experiment, score=score_name,
                 spearman_window=float(spearmanr(target, scores[exact]).statistic),
                 auroc16_window=float(roc_auc_score(labels[known], scores[known])),
                 hits16_50=int(sum(labels[budget[50]] == 1)), hits16_100=int(sum(labels[budget[100]] == 1)),
                 hits4_50=int(sum(lab4[budget[50]] == 1)), hits4_100=int(sum(lab4[budget[100]] == 1)),
                 median_rank_26=float(np.median(strong)), strong_in_back_half=int(sum(strong > 93)))
    window_sequences = [r["seq"] for r, ok in zip(rows, exact) if ok]
    for seq in CASES:
        if window_sequences.count(seq) != 1:
            raise ValueError("Ambiguous case")
        stats["rank_" + seq] = float(ranks[window_sequences.index(seq)])
    return stats

def verify_reference(results):
    """Compare the 92 primary results with replay/core_comparison.tsv (numbers to 1e-12, names exactly)."""
    reference = read_tsv(ROOT / "replay" / "core_comparison.tsv")
    if len(results) != 92 or len(reference) != len(results):
        raise ValueError("The four reference assignments should have 92 comparisons")
    for actual, expected in zip(results, reference):
        for name, val in actual.items():
            if isinstance(val, str):
                if expected[name] != val:
                    raise ValueError("Reference score name changed")
            else:
                np.testing.assert_allclose(val, float(expected[name]), rtol=0, atol=1e-12, equal_nan=False, err_msg=name)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", metavar="NEW_TSV", help="Write all 108 result rows to a new file")
    parser.add_argument("--all", action="store_true", help="Print all comparisons and assignments")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        raise ValueError("This audit requires CPU mode")
    dev = ROOT / "data" / "dev_entities.tsv"
    pooled = ROOT / "cache" / "features.npz"
    check_hash(dev, DATA_SHA)
    check_hash(pooled, FEATURES_SHA)
    data = read_tsv(dev)
    ids = [i for i, row in enumerate(data) if row["setting"] == "A"]
    rows = [data[i] for i in ids]
    if len(data) != 1633 or len(ids) != 490:
        raise ValueError("Development entity count changed")
    family = repaired_groups(rows)
    seqs = np.array([r["seq"] for r in rows])
    ties = budget_ties(ids)
    results = []
    errors = []
    with np.load(ROOT / "replay" / "oof_scores.npz", allow_pickle=False) as cache, np.load(pooled, allow_pickle=False) as matrix:
        np.testing.assert_array_equal(cache["dev_row_1based"], np.array(ids) + 1)
        features = [matrix[k][ids].astype(float) for k in ("esmc", "pepbert", "prott5")] + [cache["phys28"]]
        for rep in (*PRIMARY, *EXTRA):
            fold = cache[rep + "__fold"]
            seed = None if rep == "original" else int(rep.removeprefix("repeat").removeprefix("extra"))
            new_fold, _, _ = replay_math.relocate(replay_math.group_folds(rows, seed), family)
            np.testing.assert_array_equal(new_fold, fold)
            if len(set(zip(fold, family))) != len(set(family)) or len(set(zip(fold, seqs))) != len(set(seqs)):
                raise ValueError("Ungrouped family or repeated sequence")
            rebuilt = {}
            if rep in PRIMARY:
                rank, screen = refit_corrections(rep, fold, family, rows, features, cache)
                rebuilt = {"current__corrected": rank, "screen__residue_threshold_equal": screen}
                for key, values in rebuilt.items():
                    errors.append(refit_difference(key, values, cache[rep + "__" + key]))
            for exp in ARMS:
                prefix = f"{rep}__{exp}__"
                for key in (k for k in cache.files if k.startswith(prefix)):
                    name = key[len(prefix):]
                    # Budget ties use the versioned float64 scores after verifying numerical agreement.
                    results.append(one_result(rep, exp, name, cache[key], fold, family, rows, ties))
    verify_reference([r for r in results if r["assignment"] in PRIMARY])
    if len(results) != 108:
        raise ValueError("Incomplete development replay")
    print("assignment / experiment / score / Spearman / AUROC / hits@50 / hits@100")
    for row in results:
        if args.all or row["assignment"] == "original" and row["experiment"] in ("current", "screen"):
            print("{assignment} {experiment} {score} {spearman_window:.4f} {auroc16_window:.4f} {hits16_50} {hits16_100}".format(**row))
    for exp in ("current", "screen"):
        subset = [r for r in results if r["assignment"] in EXTRA and r["experiment"] == exp]
        averages = [np.mean([r[col] for r in subset]) for col in ("spearman_window", "auroc16_window", "hits16_50", "hits16_100")]
        print("eight-family-assignment mean", exp, "{:.4f} {:.4f} {:.2f} {:.2f}".format(*averages))
    print(f"Rebuilt 12 family-isolated assignments; maximum difference across the 20 primary-fold model reconstructions: {max(errors):.3g}.")
    print("Passed 92 original comparisons and replayed 16 additional observations.")
    if args.export:
        with Path(args.export).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)

if __name__ == "__main__":
    main()
