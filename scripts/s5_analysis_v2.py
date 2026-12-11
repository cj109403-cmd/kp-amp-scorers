"""Stage 5 of the indep_val_v2 exam: all statistics.

Purpose : calibration thresholds from the calibration windows; AUROC, AUPRC, recall at fixed
          false-positive rate, precision, F1; paper-level cluster bootstrap; paired
          E1-minus-peer differences.  Definitions: PREREG_indepval_v2.md sections 3-6.
Inputs  : out/eval_master.tsv, out/scores/*_all.tsv
          ("anchor" also needs the v1 scores under $KP/indep_val_v1, see docs/HOW_TO_GET_DATA.md)
Outputs : out/analysis/calibration_thresholds.tsv, metrics_<config>.tsv, diffs_<config>.tsv,
          anchor_insitu.tsv
Usage   : python3 -I -B s5_analysis_v2.py anchor                  in-situ anchor against v1 scores (stop T8)
          python3 -I -B s5_analysis_v2.py calib                   calibration thresholds only
          python3 -I -B s5_analysis_v2.py run <group>             main | sens_a | sens_b | sens_c | sens_d
Needs   : numpy, pandas.  `run main` (2,000 bootstrap draws) takes about a minute.
Pack    : original sha256 7257f5eb62d078f5; changes are listed in docs/PROVENANCE.md and docs/REFACTOR_REPORT.md.
"""
import os, sys, math, time
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the pack folder
KP = os.environ.get("KP", os.path.join(ROOT, "external"))             # third-party data, see HOW_TO_GET_DATA.md
B = os.environ.get("IVV_BASE", ROOT)
V1 = KP + "/indep_val_v1"
S_DIR = B + "/out/scores/"
OUT = B + "/out/analysis/"
os.makedirs(OUT, exist_ok=True)

SEED = 20261211
E1_TSTAR = -0.9550818800926208          # E1's own default line (library value, not validated on this ruler)
NB_MAIN = int(os.environ.get("IVV_NB_MAIN", 2000))   # bootstrap draws: main group / sensitivity groups
NB_SENS = int(os.environ.get("IVV_NB_SENS", 1000))

t0 = time.time()
def say(*a):
    print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ data
M = pd.read_csv(B + "/out/eval_master.tsv", sep="\t", dtype=str, keep_default_na=False)
M["length"] = M.length.astype(int)
M["charge"] = M.seq.map(lambda s: s.count("K") + s.count("R") - s.count("D") - s.count("E"))

def read_scores(fname, cols):
    """One peer's score file as numbers indexed by id; None if the file is absent."""
    path = S_DIR + fname
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).set_index("id")
    return d[cols].apply(pd.to_numeric, errors="coerce")

SC = pd.DataFrame(index=M.id)   # one column per model (ranking score), plus "<model>__dec" where the decision score differs
RANK, DEC = {}, {}              # model -> column of SC used for ranking / for thresholding

def add_model(model, df, col, dec=None, flip=False):
    """flip=True for scores where smaller means more active (APEX predicts a MIC)."""
    if df is None:
        say("model not available:", model)
        return
    SC[model] = (-df[col] if flip else df[col]).reindex(SC.index).values
    RANK[model] = model
    if dec is None:
        DEC[model] = model
    else:
        SC[model + "__dec"] = df[dec].reindex(SC.index).values
        DEC[model] = model + "__dec"

add_model("E1", read_scores("e1_all.tsv", ["E1"]), "E1")
add_model("amPEPpy", read_scores("ampeppy_all.tsv", ["ampeppy_prob_AMP"]), "ampeppy_prob_AMP")
add_model("Macrel", read_scores("macrel_all.tsv", ["macrel_prob_AMP"]), "macrel_prob_AMP")
add_model("AMPlify", read_scores("amplify_all.tsv", ["amplify_log_score", "amplify_prob"]), "amplify_log_score", dec="amplify_prob")
add_model("AMP Scanner v2", read_scores("ampscanner_all.tsv", ["ampscanner_prob"]), "ampscanner_prob")
add_model("ampir", read_scores("ampir_all.tsv", ["ampir_prob_mature"]), "ampir_prob_mature")
add_model("APEX (Kp, MIC predictor)", read_scores("apex_all.tsv", ["apex_Kp13883_MIC_uM"]), "apex_Kp13883_MIC_uM", flip=True)
SC["Net charge"] = M.set_index("id").charge.reindex(SC.index).values.astype(float)
RANK["Net charge"] = DEC["Net charge"] = "Net charge"
MODELS = list(RANK)

# each model's own default line ("D"); the same calls for every peer as in the preregistration
DEFAULT_THR = {"E1": E1_TSTAR, "amPEPpy": 0.5, "Macrel": 0.5, "AMPlify": 0.5, "AMP Scanner v2": 0.5,
               "ampir": 0.5, "APEX (Kp, MIC predictor)": -32.0, "Net charge": 3.0}
# E1 lines taken from the earlier threshold check (5% and 1% false-positive rate), fixed in advance
GIVEN = {"E1": {"G5": 0.30, "G1": 0.79}}


# ------------------------------------------------------------------ anchor (stop T8)
def anchor():
    """Re-score sequences that were already scored in v1 and require the same numbers (within tolerance)."""
    old = pd.read_csv(V1 + "/out/eval_master.tsv", sep="\t", dtype=str)
    old_seq = dict(zip(old.id, old.seq))
    new_seq = dict(zip(M.id, M.seq))
    lit_seqs = set(M[M.set.str.startswith("lit_")].seq)
    # (label, file, v1 column, v2 column, "abs"/"rel" deviation, tolerance)
    spec = [("E1", "e1_all.tsv", "E1", "E1", "abs", 0.05),
            ("APEX", "apex_all.tsv", "apex_Kp13883_MIC_uM", "apex_Kp13883_MIC_uM", "rel", 1e-3),
            ("amPEPpy", "ampeppy_all.tsv", "ampeppy_prob_AMP", "ampeppy_prob_AMP", "abs", 2e-6),
            ("Macrel", "macrel_all.tsv", "macrel_prob_AMP", "macrel_prob_AMP", "abs", 2e-6),
            ("AMPlify prob", "amplify_all.tsv", "amplify_prob", "amplify_prob", "abs", 1e-5),
            ("AMPlify log", "amplify_all.tsv", "amplify_log_score", "amplify_log_score", "abs", 1e-3),
            ("AMP Scanner v2", "ampscanner_all.tsv", "ampscanner_prob", "ampscanner_prob", "abs", 1e-5),
            ("ampir", "ampir_all.tsv", "ampir_prob_mature", "ampir_prob_mature", "abs", 1e-6)]
    rows, n_fail = [], 0
    for name, fname, c_old, c_new, kind, tol in spec:
        p_old, p_new = V1 + "/out/scores/" + fname, S_DIR + fname
        if not (os.path.exists(p_old) and os.path.exists(p_new)):
            rows.append(dict(model=name, n=0, max_dev=np.nan, tol=tol, status="FILE_MISSING"))
            continue
        o = pd.read_csv(p_old, sep="\t", dtype=str, keep_default_na=False)
        n = pd.read_csv(p_new, sep="\t", dtype=str, keep_default_na=False)
        o["seq"] = o.id.map(old_seq)
        n["seq"] = n.id.map(new_seq)
        o = o.drop_duplicates("seq").set_index("seq")
        n = n.drop_duplicates("seq").set_index("seq")
        keys = sorted(set(o.index) & set(n.index) & lit_seqs)
        a = pd.to_numeric(o.loc[keys, c_old], errors="coerce").values
        b = pd.to_numeric(n.loc[keys, c_new], errors="coerce").values
        nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
        ok = ~(np.isnan(a) | np.isnan(b))
        dev = np.abs(a[ok] - b[ok]) / (np.abs(a[ok]) + 1e-12) if kind == "rel" else np.abs(a[ok] - b[ok])
        max_dev = float(dev.max()) if len(dev) else np.nan
        status = "OK" if (len(keys) >= 100 and nan_mismatch == 0 and max_dev <= tol) else "EXCEEDS"
        n_fail += status != "OK"
        rows.append(dict(model=name, n=len(keys), max_dev=max_dev, tol=tol, nan_mismatch=nan_mismatch, status=status))
    A = pd.DataFrame(rows)
    A.to_csv(OUT + "anchor_insitu.tsv", sep="\t", index=False)
    print(A.to_string(index=False))
    if n_fail and not os.environ.get("IVV_IGNORE_ANCHOR"):
        open(B + "/out/STOP_anchor_T8.txt", "w").write("in-situ anchor out of tolerance\n" + A.to_string(index=False))
        say("STOP T8")
        sys.exit(3)
    say("anchor ok" if not n_fail else "anchor exceeded but ignored (test)")


# ------------------------------------------------------------------ metrics
def ranks_avg(x):
    """1-based ranks, ties get the average rank."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    new_value = np.concatenate(([True], xs[1:] != xs[:-1]))
    group = np.cumsum(new_value) - 1
    starts = np.flatnonzero(new_value)
    ends = np.append(starts[1:], len(xs))
    avg = (starts + ends - 1) / 2 + 1
    r = np.empty(len(x))
    r[order] = avg[group]
    return r

def auroc(pos, neg):
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return np.nan
    r = ranks_avg(np.concatenate([pos, neg]))
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def auprc(pos, neg):
    """Average precision (step-wise area under the precision-recall curve; tied scores count together)."""
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return np.nan
    s = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(n1), np.zeros(n0)])
    o = np.argsort(-s, kind="mergesort")
    s, y = s[o], y[o]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    last_of_tie = np.flatnonzero(np.append(s[1:] != s[:-1], True))
    precision = tp[last_of_tie] / (tp[last_of_tie] + fp[last_of_tie])
    recall = tp[last_of_tie] / n1
    return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))

def recall_at_fpr(pos, neg, alpha):
    """Share of positives scoring strictly above the (1-alpha) quantile of the negatives."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    k = int(math.floor(alpha * len(neg) + 1e-9))
    thr = np.sort(neg)[::-1][k] if k < len(neg) else -np.inf
    return float(np.mean(pos > thr))

def f1(prec, rec):
    return 2 * prec * rec / (prec + rec) if (prec == prec and prec + rec > 0) else np.nan

def op_metrics(dec_pos, dec_neg, thr, kind):
    """Recall, false-positive rate, precision at 1:1 and 10:1 negatives:positives, and F1 for both.
    kind 'ge': call positive if score >= thr; 'gt': if score > thr."""
    if len(dec_pos) == 0 or len(dec_neg) == 0:
        return [np.nan] * 6
    call = (lambda x: x >= thr) if kind == "ge" else (lambda x: x > thr)
    recall = float(np.mean(call(dec_pos)))
    fpr = float(np.mean(call(dec_neg)))
    prec_1 = recall / (recall + fpr) if recall + fpr > 0 else np.nan
    prec_10 = recall / (recall + 10 * fpr) if recall + 10 * fpr > 0 else np.nan
    return [recall, fpr, prec_1, prec_10, f1(prec_1, recall), f1(prec_10, recall)]

OPS = ["D", "C5", "C1", "G5", "G1"]     # default line, calibrated 5% / 1% lines, E1's given 5% / 1% lines
OP_METRICS = ["recall", "fpr", "prec_1to1", "prec_10to1", "f1_1to1", "f1_10to1"]
METRIC_NAMES = ["auroc", "auprc", "rec_fpr1", "rec_fpr5", "prevalence"] + [f"{op}:{k}" for op in OPS for k in OP_METRICS]


# ------------------------------------------------------------------ calibration
def calibration():
    """Lines at 5% and 1% false-positive rate from the calibration windows (easy negatives only)."""
    cal_ids = M[M.set == "cal_easy"].id.values
    rows, TH = [], {}
    for m in MODELS:
        s = SC.loc[cal_ids, RANK[m]].values.astype(float)
        s = s[~np.isnan(s)]
        TH[m] = {"D": (DEFAULT_THR[m], "ge")}
        for label, q in (("C5", 0.95), ("C1", 0.99)):
            if len(s) < 100:
                rows.append(dict(model=m, op=label, n_cal=len(s), thr=np.nan, tie_share=np.nan, status="TOO_FEW"))
                continue
            thr = float(np.quantile(s, q, method="higher"))
            tie_share = float(np.mean(s == thr))
            status = "degenerate" if tie_share > 0.02 else "ok"      # a line sitting on a big tie is not a line
            rows.append(dict(model=m, op=label, n_cal=len(s), thr=thr, tie_share=tie_share, status=status))
            if status == "ok":
                TH[m][label] = (thr, "gt")
        for label, thr in GIVEN.get(m, {}).items():
            TH[m][label] = (thr, "ge")
    C = pd.DataFrame(rows)
    C.to_csv(OUT + "calibration_thresholds.tsv", sep="\t", index=False)
    return TH, C


# ------------------------------------------------------------------ configurations
# positives: Kp MIC <= 32 uM and isolated from E1's training table; E1_fail == "0" means it was scored
P0 = (M.set == "lit_pos32") & (M.E1_fail == "0")
H1 = (M.set == "lit_inactive32") & (M.E1_fail == "0")      # hard negatives from the literature
H2 = (M.set == "pub_hard_H2") & (M.E1_fail == "0")         # hard negatives from GRAMPA
EASY = M.set == "eval_easy"
CHG = M.set == "eval_hard"                                  # charge-matched windows (diagnostic only)

def peer_ok(model):
    """Rows kept for the 'peer isolated from its own training set' sensitivity runs."""
    col = {"amPEPpy": "peer_amPEPpy", "AMPlify": "peer_AMPlify", "AMP Scanner v2": "peer_AMPScannerV2"}.get(model)
    return (M[col] == "0") if col else pd.Series(True, index=M.index)

def cfg(name, group, pos, kind, neg_extra=None, hard_sel="H1H2", only_models=None, nb=NB_SENS):
    """pos: boolean Series (restricted to P0 here).  kind: easy | hard | charge.
    Easy and charge-matched negatives follow their positive (matched_pos); hard negatives are a fixed pool."""
    pos = pos & P0
    if kind in ("easy", "charge"):
        pos_seqs = set(M[pos].seq)
        neg = (EASY if kind == "easy" else CHG) & M.matched_pos.isin(pos_seqs)
    else:
        neg = {"H1H2": H1 | H2, "H1": H1, "H2": H2}[hard_sel]
    if neg_extra is not None:
        neg = neg & neg_extra
    return dict(name=name, group=group, kind=kind, pos=pos, neg=neg, only=only_models, nb=nb)

def build_configs():
    cfgs = []
    papers_by_size = M[P0].paper.value_counts().index
    top1, top2 = papers_by_size[:1].tolist(), papers_by_size[:2].tolist()
    for kind in ("easy", "hard"):
        cfgs.append(cfg(f"main_{kind}", "main", P0, kind, nb=NB_MAIN))
    cfgs.append(cfg("diag_charge", "main", P0, "charge", nb=NB_MAIN))
    for kind in ("easy", "hard"):
        hard = kind == "hard"
        # sens_a: how positives are defined / which papers dominate
        cfgs += [cfg(f"S1_T16_{kind}", "sens_a", M.status16 == "pos", kind),
                 cfg(f"S2_no_top1_{kind}", "sens_a", ~M.paper.isin(top1), kind, neg_extra=~M.paper.isin(top1) if hard else None),
                 cfg(f"S2_no_top2_{kind}", "sens_a", ~M.paper.isin(top2), kind, neg_extra=~M.paper.isin(top2) if hard else None),
                 cfg(f"S3_no_near_{kind}", "sens_a", M.E1_near == "0", kind, neg_extra=(M.E1_near == "0") if hard else None)]
        # sens_b: by source batch / audit status / publicly isolated hard negatives
        cfgs += [cfg(f"S4_batch1_{kind}", "sens_b", M.batches == "1", kind),
                 cfg(f"S4_batch2_{kind}", "sens_b", M.batches == "2", kind),
                 cfg(f"S5_b2audited_{kind}", "sens_b", (M.batches == "1") | (M.all_b2_audited_ok == "1"), kind),
                 cfg(f"S8_pubiso_{kind}", "sens_b", M.tierB_fail == "0", kind,
                             neg_extra=(M.tierB_fail == "0") if hard else None, hard_sel="H1")]
        # sens_c: by length band
        for lo, hi in ((8, 12), (13, 18), (19, 25)):
            in_band = M.length.between(lo, hi)
            cfgs.append(cfg(f"S9_len{lo}_{hi}_{kind}", "sens_c", in_band, kind, neg_extra=in_band if hard else None))
    # sens_d: hard-negative sources, and peers restricted to rows isolated from their own training data
    cfgs += [cfg("S6_H1only_hard", "sens_d", P0, "hard", hard_sel="H1"),
             cfg("S6_H2only_hard", "sens_d", P0, "hard", hard_sel="H2"),
             cfg("S6_strong_hard", "sens_d", P0, "hard", neg_extra=(M.strong32 == "1"))]
    for m in ("amPEPpy", "AMPlify", "AMP Scanner v2"):
        ok = peer_ok(m)
        for kind in ("easy", "hard"):
            cfgs.append(cfg(f"S7_{m.replace(' ', '')}_own_isolated_{kind}", "sens_d", ok, kind,
                                    neg_extra=ok, only_models=["E1", m, "Net charge"]))
    return cfgs


# ------------------------------------------------------------------ one configuration
def evaluate(config, TH):
    """Point estimates, paper-level bootstrap intervals, and paired E1-minus-peer differences."""
    rng = np.random.default_rng(SEED + sum(map(ord, config["name"])))     # a different but fixed stream per configuration
    pos_idx, neg_idx = np.flatnonzero(config["pos"].values), np.flatnonzero(config["neg"].values)
    if len(pos_idx) < 10 or len(neg_idx) < 10:
        say("skip (too few):", config["name"], len(pos_idx), len(neg_idx))
        return None, None

    # Resampling units.  Positives: whole papers.  Easy / charge-matched negatives travel with their
    # positive's paper; hard negatives are resampled on their own (literature ones by paper, public ones singly).
    pos_paper, neg_paper = M.paper.values[pos_idx], M.paper.values[neg_idx]
    pos_clusters = {p: np.flatnonzero(pos_paper == p) for p in np.unique(pos_paper)}
    follows_positive = config["kind"] in ("easy", "charge")
    if follows_positive:
        neg_clusters = {p: np.flatnonzero(neg_paper == p) for p in pos_clusters}
    else:
        unit = np.where(M.role.values[neg_idx] == "pub_hard", M.id.values[neg_idx], neg_paper)
        neg_clusters = {u: np.flatnonzero(unit == u) for u in np.unique(unit)}
    pos_keys, neg_keys = list(pos_clusters), list(neg_clusters)

    models = [m for m in (config["only"] or MODELS) if m in MODELS]
    scores = {m: (SC[RANK[m]].values[pos_idx].astype(float), SC[RANK[m]].values[neg_idx].astype(float),
                  SC[DEC[m]].values[pos_idx].astype(float), SC[DEC[m]].values[neg_idx].astype(float)) for m in models}

    def stats(m, ip, jn):
        """All metrics of model m on positives ip / negatives jn (indices into this configuration)."""
        rank_p, rank_n, dec_p, dec_n = scores[m]
        a, b = rank_p[ip], rank_n[jn]
        da, db = dec_p[ip], dec_n[jn]
        have_a, have_b = ~np.isnan(a), ~np.isnan(b)          # a peer may have failed on some sequences
        a, da, b, db = a[have_a], da[have_a], b[have_b], db[have_b]
        row = [auroc(a, b), auprc(a, b), recall_at_fpr(a, b, 0.01), recall_at_fpr(a, b, 0.05), len(a) / max(len(a) + len(b), 1)]
        for op in OPS:
            if op in TH[m]:
                thr, kind = TH[m][op]
                x, y = (da, db) if op == "D" else (a, b)
                row += op_metrics(x, y, thr, kind)
            else:
                row += [np.nan] * 6
        return np.array(row, float)

    all_pos, all_neg = np.arange(len(pos_idx)), np.arange(len(neg_idx))
    point = {m: stats(m, all_pos, all_neg) for m in models}
    nrep = config["nb"]
    boot = {m: np.empty((nrep, len(METRIC_NAMES))) for m in models}
    peers = [m for m in models if m != "E1"] if "E1" in models else []
    boot_diff = {m: np.empty((nrep, 2)) for m in peers}       # columns: AUROC difference, recall@5% difference

    for r in range(nrep):
        drawn = rng.integers(0, len(pos_keys), len(pos_keys))
        ip = np.concatenate([pos_clusters[pos_keys[i]] for i in drawn])
        if follows_positive:
            jn = np.concatenate([neg_clusters[pos_keys[i]] for i in drawn])
        else:
            drawn_neg = rng.integers(0, len(neg_keys), len(neg_keys))
            jn = np.concatenate([neg_clusters[neg_keys[i]] for i in drawn_neg])
        for m in models:
            boot[m][r] = stats(m, ip, jn)
        for m in peers:
            p1, n1 = scores["E1"][0], scores["E1"][1]
            pm, nm = scores[m][0], scores[m][1]
            ok_p, ok_n = ~np.isnan(pm[ip]), ~np.isnan(nm[jn])      # compare on the rows the peer could score
            e_pos, e_neg = p1[ip][ok_p], n1[jn][ok_n]
            m_pos, m_neg = pm[ip][ok_p], nm[jn][ok_n]
            boot_diff[m][r] = [auroc(e_pos, e_neg) - auroc(m_pos, m_neg),
                               recall_at_fpr(e_pos, e_neg, 0.05) - recall_at_fpr(m_pos, m_neg, 0.05)]

    n_pos_papers, n_neg_clusters = len(pos_keys), len(neg_keys)
    rows = []
    for m in models:
        n_pos_valid = int((~np.isnan(scores[m][0])).sum())
        n_neg_valid = int((~np.isnan(scores[m][1])).sum())
        for j, metric in enumerate(METRIC_NAMES):
            col = boot[m][:, j]
            lo, hi = (np.nan, np.nan) if np.all(np.isnan(col)) else np.nanpercentile(col, [2.5, 97.5])
            rows.append(dict(config=config["name"], model=m, metric=metric, point=point[m][j], lo=lo, hi=hi,
                             n_pos=n_pos_valid, n_neg=n_neg_valid, pos_papers=n_pos_papers,
                             neg_clusters=n_neg_clusters, nboot=nrep))
    diff_rows = []
    for m in peers:
        p1, n1 = scores["E1"][0], scores["E1"][1]
        pm, nm = scores[m][0], scores[m][1]
        ok_p, ok_n = ~np.isnan(pm), ~np.isnan(nm)
        for j, metric in enumerate(("d_auroc", "d_rec_fpr5")):
            lo, hi = np.nanpercentile(boot_diff[m][:, j], [2.5, 97.5])
            if j == 0:
                point_diff = auroc(p1[ok_p], n1[ok_n]) - auroc(pm[ok_p], nm[ok_n])
            else:
                point_diff = recall_at_fpr(p1[ok_p], n1[ok_n], 0.05) - recall_at_fpr(pm[ok_p], nm[ok_n], 0.05)
            verdict = "E1 better" if lo > 0 else ("E1 worse" if hi < 0 else "cannot separate")
            diff_rows.append(dict(config=config["name"], vs=m, metric=metric, point=point_diff, lo=lo, hi=hi,
                                  verdict=verdict, n_pos=int(ok_p.sum()), n_neg=int(ok_n.sum())))
    return rows, diff_rows

def run(group):
    if os.path.exists(B + "/out/STOP_anchor_T8.txt"):
        say("anchor STOP file exists; not running")
        sys.exit(3)
    TH, C = calibration()
    print(C.to_string(index=False))
    for config in (c for c in build_configs() if c["group"] == group):
        rows, diff_rows = evaluate(config, TH)
        if rows is None:
            continue
        pd.DataFrame(rows).to_csv(OUT + f"metrics_{config['name']}.tsv", sep="\t", index=False)
        pd.DataFrame(diff_rows).to_csv(OUT + f"diffs_{config['name']}.tsv", sep="\t", index=False)
        say("done", config["name"], "pos", int(config["pos"].sum()), "neg", int(config["neg"].sum()))

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "anchor":
        anchor()
    elif cmd == "calib":
        print(calibration()[1].to_string(index=False))
    elif cmd == "run":
        run(sys.argv[2])
    else:
        print(__doc__)
