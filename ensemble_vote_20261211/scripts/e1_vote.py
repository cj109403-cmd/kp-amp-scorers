# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Multi-model voting analysis exactly as docs/PREREG_ensemble_vote.md (frozen): four majority / intersection rules over E1, ampir, Macrel, AMPlify and AMP Scanner v2 at the calibrated 5% and 1% lines, paired against E1 alone; plus one exploratory block marked post hoc.
# Inputs  : out/eval_master.tsv, out/scores/*_all.tsv, leak_audit_20261211/out/sim_e1_*.tsv (best_id column); env EV_NB sets the number of bootstrap draws (default 2000).
# Outputs : ensemble_vote_20261211/out/vote_results.tsv, vote_exploratory_E1C1_vs_ensembleC5.tsv, s5copy/calibration_thresholds.tsv.
# Runs from this pack alone: yes (numpy + pandas; a few minutes at 2,000 draws)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = bb4ce64632560505
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""ensemble voting analysis, exactly as PREREG_ensemble_vote.md (frozen).  Reuses the frozen indep_val_v2 data loader and calibration (imported unchanged; its outputs redirected)."""
import os, sys, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the pack folder
KP = os.environ.get("KP", os.path.join(ROOT, "external")); B = os.environ.get("IVV_BASE", ROOT); EV = B + "/ensemble_vote_20261211"; LA = B + "/leak_audit_20261211"; O = EV + "/out/"; os.makedirs(O + "s5copy", exist_ok=True)
sys.path.insert(0, B + "/scripts"); sys.argv = ["x", "none"]
import s5_analysis_v2 as S
S.OUT = O + "s5copy/"; TH, CAL = S.calibration(); M = S.M; SC = S.SC
NB = int(os.environ.get("EV_NB", 2000)); SEED = 20261211; t0 = time.time()
VOT = ["E1", "ampir", "Macrel", "AMPlify", "AMP Scanner v2"]
def calls(line):
    d = {}
    for m in VOT:
        thr, kind = TH[m][line]; assert kind == "gt"
        s = SC[S.RANK[m]].values.astype(float); d[m] = np.where(np.isnan(s), np.nan, (s > thr).astype(float))
    return pd.DataFrame(d)
def vote(df, members, need):           # need: 'maj' or 'all'
    x = df[members]; avail = x.notna().sum(1); yes = x.sum(1)
    return ((yes > avail / 2) if need == "maj" else (yes == len(members))).astype(float).values
RULES = {"E1 单独": (["E1"], "all"), "R1 E1+ampir+Macrel 三选二": (["E1", "ampir", "Macrel"], "maj"), "R2 E1+ampir+Macrel 全部赞成": (["E1", "ampir", "Macrel"], "all"),
         "R3 E1 且 ampir": (["E1", "ampir"], "all"), "R4 五模型多数": (VOT, "maj")}
CALL = {}
for line in ("C5", "C1"):
    df = calls(line); assert df[["E1", "ampir", "Macrel"]].notna().all().all()
    for r, (mem, need) in RULES.items(): CALL[(r, line)] = vote(df, mem, need)
KEYS = list(CALL); CM = np.column_stack([CALL[k] for k in KEYS]); E1i = {line: KEYS.index(("E1 单独", line)) for line in ("C5", "C1")}
# near-relative mask from the leak audit (global-alignment identity to E1 training table >= 0.6 -> removed)
E = pd.concat([pd.read_csv(LA + f"/out/sim_e1_{q}.tsv", sep="\t") for q in ("lit", "easy", "chg")]).drop_duplicates("qid").set_index("qid")
nw = M.id.map(E.best_id).astype(float); clean = ~(nw >= 0.6); T = pd.Series(True, index=M.index)
SETS = [("难阴性(H1+H2)", "hard", "H1H2", T), ("易阴性", "easy", "H1H2", T), ("只 H1(Kp上测过 71)", "hard", "H1", T),
        ("难阴性·剔近亲", "hard", "H1H2", clean), ("易阴性·剔近亲", "easy", "H1H2", clean), ("只 H1·剔近亲", "hard", "H1", clean)]
def metr(cp, cn):
    R = cp.mean(0); f = cn.mean(0)
    with np.errstate(all="ignore"):
        p1 = R / (R + f); p10 = R / (R + 10 * f); f1a = 2 * p1 * R / (p1 + R); f1b = 2 * p10 * R / (p10 + R)
    return np.stack([R, f, p10, f1b, p1, f1a])        # 6 x K
NAMES = ["recall", "fpr", "prec10", "f1_10", "prec1", "f1_1"]
allrows = []; EXPL = []
for title, kind, sel, mk in SETS:
    c = S.cfg(title, "x", mk, kind, neg_extra=mk, hard_sel=sel); pi, ni = np.flatnonzero(c["pos"].values), np.flatnonzero(c["neg"].values)
    pp, npap = M.paper.values[pi], M.paper.values[ni]; pclu = {p: np.flatnonzero(pp == p) for p in np.unique(pp)}
    if kind == "easy": nclu = {p: np.flatnonzero(npap == p) for p in pclu}
    else: nid = np.where(M.role.values[ni] == "pub_hard", M.id.values[ni], npap); nclu = {p: np.flatnonzero(nid == p) for p in np.unique(nid)}
    pk, nk = list(pclu), list(nclu); Cp, Cn = CM[pi], CM[ni]; pt = metr(Cp, Cn)
    rng = np.random.default_rng(SEED + sum(map(ord, title))); reps = np.empty((NB, 6, len(KEYS)))
    for r in range(NB):
        d = rng.integers(0, len(pk), len(pk)); ip = np.concatenate([pclu[pk[i]] for i in d])
        jn = np.concatenate([nclu[pk[i]] for i in d]) if kind == "easy" else np.concatenate([nclu[nk[i]] for i in rng.integers(0, len(nk), len(nk))])
        reps[r] = metr(Cp[ip], Cn[jn])
    for j, (rule, line) in enumerate(KEYS):
        row = dict(set=title, rule=rule, line=line, n_pos=len(pi), n_neg=len(ni), papers=len(pk))
        for q, nm in enumerate(NAMES):
            lo, hi = np.nanpercentile(reps[:, q, j], [2.5, 97.5]); row[nm] = pt[q, j]; row[nm + "_lo"] = lo; row[nm + "_hi"] = hi
        if rule != "E1 单独":
            e = E1i[line]
            for q, nm in enumerate(NAMES[:4]):
                dd = reps[:, q, j] - reps[:, q, e]; lo, hi = np.nanpercentile(dd, [2.5, 97.5]); row["d_" + nm] = pt[q, j] - pt[q, e]; row["d_" + nm + "_lo"] = lo; row["d_" + nm + "_hi"] = hi
                row["v_" + nm] = "高于E1" if lo > 0 else ("低于E1" if hi < 0 else "分不出")
        allrows.append(row)
    # EXPLORATORY (post hoc, not in the preregistration): E1 alone at the stricter C1 line vs each ensemble at C5 (similar recall)
    e1c1 = KEYS.index(("E1 单独", "C1"))
    for rule in [r for r in RULES if r != "E1 单独"]:
        j = KEYS.index((rule, "C5"))
        for q, nm in ((0, "recall"), (1, "fpr"), (2, "prec10"), (3, "f1_10")):
            dd = reps[:, q, e1c1] - reps[:, q, j]; lo, hi = np.nanpercentile(dd, [2.5, 97.5])
            EXPL.append(dict(set=title, vs=rule + "@C5", metric=nm, e1_c1=pt[q, e1c1], ens_c5=pt[q, j], diff=pt[q, e1c1] - pt[q, j], lo=lo, hi=hi))
    print(f"[{time.time()-t0:4.0f}s] {title}: {len(pi)}/{len(ni)}/{len(pk)}", flush=True)
R = pd.DataFrame(allrows); R.to_csv(O + "vote_results.tsv", sep="\t", index=False)
pd.DataFrame(EXPL).to_csv(O + "vote_exploratory_E1C1_vs_ensembleC5.tsv", sep="\t", index=False)
print("done; rows", len(R))
