"""Refit the original strict five-fold ranker and screening score on CPU from frozen features."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def archive_difference(name, computed, expected, wanted):
    """|computed - expected| over exactly the wanted rows. Every wanted row must be scored and archived (finite),
    and no other row may be scored, so a missing or NaN value on either side cannot slip past the tolerance."""
    if not np.array_equal(np.isfinite(computed), wanted) or not np.isfinite(expected[wanted]).all():
        raise RuntimeError(f"{name}: refit or archive is not finite on exactly the requested entities")
    return np.abs(computed[wanted] - expected[wanted])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, 6), help="Limit the audit to one outer fold")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Set CUDA_VISIBLE_DEVICES= for CPU reproduction")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    kernels = module(CODE / "training/kernels.py")
    export = module(CODE / "training/export.py")
    api = module(CODE / "training/mean_training.py")
    bias = module(CODE / "training/family_bias.py")
    rank = module(CODE / "training/midrank.py").robust_midrank
    audit = module(CODE / "replay_check.py")
    qc = module(CODE / "synth_qc.py")
    dev = ROOT / "data/dev_entities.tsv"
    pooled = ROOT / "cache/features.npz"
    audit.check_hash(dev, audit.DATA_SHA)
    audit.check_hash(pooled, audit.FEATURES_SHA)
    data = audit.read_tsv(dev)
    ids = [i for i, row in enumerate(data) if row["setting"] == "A"]
    rows = [data[i] for i in ids]
    family = audit.repaired_groups(rows)
    rows = [dict(row, unit=key) for row, key in zip(rows, family)]
    lengths = np.array([int(r["len"]) for r in rows])
    amidated = np.array([r["form"] == "AMD" for r in rows])
    phy = []
    for row in rows:
        seq = row["seq"]
        desc = qc.assess_peptide(seq, row["form"])["metrics"]
        phy.append([len(seq), np.log(len(seq)), *[seq.count(a) / len(seq) for a in "ACDEFGHIKLMNPQRSTVWY"],
                    desc["charge_ph7"], desc["charge_ph7"] / len(seq), -desc["mean_hydropathy"],
                    desc["hydrophobic_moment_100"], desc["hydrophobic_fraction"], float(row["form"] == "AMD")])
    phys = np.array(phy)
    with np.load(pooled, allow_pickle=False) as bundle:
        emb = [bundle[k][ids].astype(np.float64) for k in ("esmc", "pepbert", "prott5")]
    with np.load(ROOT / "cache/residues.npz", allow_pickle=False) as bundle:
        seqs, offsets, states = bundle["seqs"], bundle["offsets"], bundle["states"]
    lookup = {s: i for i, s in enumerate(seqs)}
    mapping = np.array([lookup[r["seq"]] for r in rows])
    raw = np.zeros((len(seqs), max(lengths), states.shape[1]), dtype=np.float32)
    for i, s in enumerate(seqs):
        raw[i, :len(s)] = states[offsets[i]:offsets[i + 1]]
    del states
    with np.load(ROOT / "replay/refit_layout.npz", allow_pickle=False) as bundle:
        outer, inner = bundle["outer"], bundle["inner"]
        np.testing.assert_array_equal(bundle["family"], family)
    window_exact = np.array([r["type"] == "exact" and 10 <= int(r["len"]) <= 20 for r in rows])
    views = [*emb, phys]
    estimates = {name: np.full(len(rows), np.nan) for name in ("rank", "screen")}
    refkeys = {"rank": "original__current__corrected", "screen": "original__screen__residue_threshold_equal"}

    def fit(train, valid):
        if set(family[train]) & set(family[valid]):
            raise ValueError("Family crosses a fitting boundary")
        pack = api.make_teacher(rows, emb, phys, train, valid, lambda: None)
        scores, _, _ = api.fit_head(raw, mapping, lengths, amidated, pack, device="cpu")
        wt, _ = export.train_heads(kernels, rows, emb, phys, train)
        threshold = export.predict([e[valid] for e in emb], phys[valid], wt)["threshold"]
        return rank(wt["phys_rank_reference"], scores["mean_mean2"]), rank(wt["threshold_reference"], threshold)

    for f in ([args.fold] if args.fold else range(1, 6)):
        tr, va = np.flatnonzero(outer != f), np.flatnonzero(outer == f)
        split = inner[f - 1]
        np.testing.assert_array_equal(split == 0, outer == f)
        training_pct = np.full(len(rows), np.nan)
        for j in range(1, 4):
            selected = tr[split[tr] == j]
            training_pct[selected], _ = fit(tr[split[tr] != j], selected)
        base, threshold = fit(tr, va)
        eligible = tr[window_exact[tr]]
        targets = -np.array([float(rows[i]["lo"]) for i in eligible])
        cache, _ = bias.train_part(views, family, eligible, training_pct[eligible], targets, 20261204 + f)
        delta, _ = bias.predict(cache, [v[va] for v in views])
        estimates["rank"][va] = base + delta
        estimates["screen"][va] = (base + threshold) / 2
        print(f"Completed four independent fits for outer fold {f}", flush=True)
    ties = audit.budget_ties(ids)
    # Archive access occurs after fitting. Scores here are audit references only.
    with np.load(ROOT / "replay/oof_scores.npz", allow_pickle=False) as reference:
        np.testing.assert_array_equal(outer, reference["original__fold"])
        np.testing.assert_allclose(phys, reference["phys28"], rtol=0, atol=1e-13)
        for name, computed in estimates.items():
            use = outer == args.fold if args.fold else np.ones(len(rows), bool)
            expected = reference[refkeys[name]]
            difference = archive_difference(name, computed, expected, use)
            result = {"method": name, "entity_count": int(use.sum()), "max_score_difference": float(difference.max()),
                      "mean_score_difference": float(difference.mean())}
            if not args.fold:
                stats = audit.one_result("original", name, name, computed, outer, family, rows, ties)
                result.update({k: stats[k] for k in ("spearman_window","auroc16_window","hits16_50","hits16_100")})
                archived = audit.one_result("original", name, name, expected, outer, family, rows, ties)
                for k in ("spearman_window", "auroc16_window"):
                    if abs(stats[k] - archived[k]) > .003:
                        raise RuntimeError("CPU refit outside original benchmark tolerance: " + k)
            print(json.dumps(result), flush=True)
            if difference.max() > .01:
                raise RuntimeError("CPU refit scores exceed the prespecified 0.01 absolute tolerance")


if __name__ == "__main__":
    main()
