# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Builds the easy negatives (random 8-25 aa windows of Swiss-Prot proteins, 10 per positive), the charge-matched diagnostic windows (10 per positive) and the calibration windows (15 per positive); every window is checked against all reference libraries. (The name 'Stage 2 (indep_val_v1)' in its docstring is a leftover: this is the v2 copy.)
# Inputs  : out/pos/pos_table.tsv, out/neg/hard_public_H2.tsv; external: the Swiss-Prot table (sha256 in config.py), all reference libraries, E1 training table; needs edlib.
# Outputs : out/neg/neg_eval_easy.tsv, neg_eval_hard.tsv, neg_cal_easy.tsv and the logs next to them.
# Runs from this pack alone: no (needs the Swiss-Prot table, all libraries; 10-40 min)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 561f6bf899012420
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""Stage 2 (indep_val_v1): the negative sets.   NO scorer is run here.   Rules are PREREG_indepval_v1.md section 4.
Source = the local UniProt (Swiss-Prot, reviewed, 5-100 aa, NOT keyword Antimicrobial) download of 2026-12-01.  Extra exclusions below make the pool 'no signal peptide, not secreted, no
antimicrobial / toxin / defence-type annotation'.  Negatives are 8-25 aa WINDOWS cut out of the remaining proteins.
  eval_hard : for every positive (set a, T=32, any tier) the 10 windows of the SAME length nearest in (net charge, K+R fraction, hydrophobic fraction, W fraction)
  eval_easy : for every positive 10 random windows of the same length
  cal_hard / cal_easy : 15 more per positive, same procedure (used ONLY to set false-positive-rate thresholds, never scored as part of the evaluation set).
  hard/cal_hard nearest windows are split at random between eval and cal so the two are exchangeable.
Each pool protein contributes at most ONE window to the whole negative collection.  A window is accepted only if it has no exact hit, <=3 edits and <80% identity (1-d/max(len))
to ANY sequence of: TD_ref, the curated public libraries (80,312), AMPSphere, the E1 development table, all 245 sequences of the two literature tables, and the negatives accepted before it.
Exit codes: 0 ok; 2 a check failed (T5/T6); 4 the pool cannot supply the negatives (T12); 5 the hard negatives are not charge-matched (T13).
"""
import os, sys, re, time, math, json, collections, multiprocessing as mp
os.environ["IVV_STAGE"] = "s2"   # indep_val_v2 copy of indep_val_v1 s2_negatives.py: positives, literature set and the hard-window/cal-window counts changed (see DEVIATION list in the v2 PREREG, section 9)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, edlib
import config as C

T0 = time.time()
OUT = C.BASE + "/out/neg/"
os.makedirs(OUT, exist_ok=True)
LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(f"[{time.time()-T0:6.0f}s] " + s, flush=True); LOG.append(s)

N_EVAL, N_CAL = 10, 15          # per positive
SEP_GAP = 25                    # windows of one protein would be >= this far apart (at most one is taken anyway)
NPROC = int(os.environ.get("IVV_NPROC", min(12, max(1, (os.cpu_count() or 4) - 2))))
rng = np.random.default_rng(C.SEED)

# ------------------------------------------------------------------ positives to match (set a, T=32, any tier) = 96 sequences
pos = pd.read_csv(C.BASE + "/out/pos/pos_table.tsv", sep="\t", dtype=str)
pos = pos[(pos.status32 == "pos") & (pos.E1_fail == "0")].copy()          # v2: only the E1-isolated T=32 positives get matched windows
POS = sorted(pos.seq)
say("positives to match:", len(POS))
if len(POS) < 30:
    C.stop(3, "fewer than 30 positives to match")

# ------------------------------------------------------------------ pool
upath = C.check_input("uniprot")
df = pd.read_csv(upath, sep="\t", dtype=str, keep_default_na=False)
say("UniProt pool file:", df.shape, "| reviewed:", dict(df["Reviewed"].value_counts()))
KW_EXCL = ["antimicrobial", "antibiotic", "bacteriocin", "defensin", "fungicide", "toxin", "antiviral", "defense", "immunity", "cytolysis", "hemolysis",
           "secreted", "signal", "neuropeptide", "hormone", "amidation", "knottin", "cleavage on pair of basic residues", "pheromone", "cytokine", "chemokine", "antibacterial", "antifungal"]
NAME_RE = re.compile(r"antimicro|antibiot|bacteriocin|defensin|cathelicidin|toxin|lysozyme|lactoferr|histatin|temporin|magainin|cecropin|melittin|brevinin|dermaseptin|crotamine|hepcidin|"
                     r"thionin|snakin|defen[cs]e|antifung|antibacter|antivir|microcin|colicin|lantibiotic|nisin|venom|sarcotoxin|attacin|diptericin|drosocin|apidaecin|pyrrhocoricin|"
                     r"indolicidin|bactenecin|protegrin|tachyplesin|polyphemusin|gomesin|penaeidin|granulysin|lipopolysaccharide|bacterial permeability|saposin|cecropin|amphipath|"
                     r"peptide antibiotic|cytolysin|haemolysin|hemolysin|lysin\b|pore-forming|channel-forming", re.I)
rules = collections.OrderedDict()
keep = pd.Series(True, index=df.index)
kwl = df["Keywords"].str.lower()
def apply(name, bad):
    global keep
    n_before = int(keep.sum()); keep = keep & ~bad
    rules[name] = (int(bad.sum()), n_before - int(keep.sum()))
for k in KW_EXCL:
    apply(f"keyword contains '{k}'", kwl.str.contains(re.escape(k)))
apply("signal peptide annotated", df["Signal peptide"].str.strip() != "")
apply("propeptide annotated", df["Propeptide"].str.strip() != "")
apply("mature peptide chain annotated", df["Peptide"].str.strip() != "")
apply("subcellular location Secreted/extracellular", df["Subcellular location [CC]"].str.contains("Secreted|extracellular|Extracellular", regex=True))
apply("protein name matches antimicrobial/toxin/defence word list", df["Protein names"].str.contains(NAME_RE))
pool = df[keep].copy()
pool["Sequence"] = pool["Sequence"].str.strip().str.upper()
pool = pool[pool.Sequence.map(lambda s: len(s) >= 8)]
say(f"pool after exclusions: {len(pool)} of {len(df)} proteins")
for k, (nb, nr) in rules.items():
    say(f"   rule {k}: matched {nb}, newly removed {nr}")
if len(pool) < 5000:
    C.stop(4, f"pool too small after exclusions: {len(pool)}")
pool = pool.reset_index(drop=True)

# encode all proteins into one array: residue codes 0-19, 20 = separator between proteins, 21 = non-standard residue
AA = "ACDEFGHIKLMNPQRSTVWY"
code = np.full(256, 21, dtype=np.uint8)
for i, a in enumerate(AA):
    code[ord(a)] = i
parts, offs = [], []
pos0 = 0
for s in pool.Sequence:
    offs.append(pos0)
    b = code[np.frombuffer(s.encode("ascii", "replace"), dtype=np.uint8)]
    parts.append(b); parts.append(np.array([20], dtype=np.uint8))
    pos0 += len(s) + 1
cat = np.concatenate(parts); offs = np.array(offs, dtype=np.int64)
bad_cum = np.concatenate([[0], np.cumsum(cat >= 20, dtype=np.int64)])
def cum_of(letters):
    m = np.isin(cat, [AA.index(x) for x in letters])
    return np.concatenate([[0], np.cumsum(m, dtype=np.int64)])
CUM = dict(K=cum_of("K"), R=cum_of("R"), D=cum_of("D"), E=cum_of("E"), H=cum_of("AILMFVWY"), W=cum_of("W"))
def prot_of(start):
    return np.searchsorted(offs, start, side="right") - 1
WIN = {}
def windows(L):
    if L not in WIN:
        n = len(cat) - L + 1
        st = np.arange(n, dtype=np.int64)
        ok = (bad_cum[st + L] - bad_cum[st]) == 0
        st = st[ok]
        kk = (CUM["K"][st + L] - CUM["K"][st]) + (CUM["R"][st + L] - CUM["R"][st])
        dd = (CUM["D"][st + L] - CUM["D"][st]) + (CUM["E"][st + L] - CUM["E"][st])
        hh = CUM["H"][st + L] - CUM["H"][st]
        ww = CUM["W"][st + L] - CUM["W"][st]
        F = np.stack([(kk - dd).astype(np.float32), (kk / L).astype(np.float32), (hh / L).astype(np.float32), (ww / L).astype(np.float32)], axis=1)
        WIN[L] = (st, F, prot_of(st))
    return WIN[L]
def feats(s):
    L = len(s); kk = s.count("K") + s.count("R"); dd = s.count("D") + s.count("E")
    return np.array([kk - dd, kk / L, sum(s.count(x) for x in "AILMFVWY") / L, s.count("W") / L], dtype=np.float32)
SCALE = np.array([1.0, 0.10, 0.10, 0.10], dtype=np.float32)
say("window features ready (lazy per length); pool proteins", len(pool))

# ------------------------------------------------------------------ reference libraries for the similarity rule
if os.environ.get("IVV_TEST_LIBS"):
    td = set(open(C.INPUTS["ref_td"][0]).read().split())
    r = np.random.default_rng(1)
    amps = {"".join(r.choice(list(AA), size=int(r.integers(8, 60)))) for _ in range(int(os.environ.get("IVV_TEST_LIBS")))}
    L_ = dict(fam_sets={"TD_ref": td}, PUB=set(), pep=set(), amps=amps, td=td, sources=[])
    say("TEST MODE: synthetic libraries")
else:
    import libload
    L_ = libload.load(C.RAW, C.check_input("ref_td"), say=say)
td, PUB, amps, pep = L_["td"], L_["PUB"], L_["amps"], L_["pep"]
if os.path.exists(C.INPUTS["e1_dev"][0]) or not os.environ.get("IVV_TEST_LIBS"):
    e1dev = set(pd.read_csv(C.check_input("e1_dev"), sep="\t", dtype=str)["sequence"].str.strip().str.upper())
else:
    e1dev = set()
say(f"E1 development table sequences: {len(e1dev)} (training sequences of #1; sequences only)")
lit = set(pd.read_csv(C.BASE + "/out/pos/pos_table.tsv", sep="\t", dtype=str)["seq"]) | set(pd.read_csv(C.BASE + "/out/neg/hard_public_H2.tsv", sep="\t", dtype=str)["seq"])   # v2: 340 literature sequences + 217 public hard negatives (kept under the old tag name LIT245)
say(f"literature + public hard-negative sequences to stay away from: {len(lit)}")
ALL_LIB = collections.OrderedDict([("TD_ref", td), ("PUB", PUB), ("E1_dev", e1dev), ("LIT245", lit), ("AMPSphere", amps)])
BYL = {}
for tag, st in ALL_LIB.items():
    for s in st:
        if s.isalpha():
            BYL.setdefault(len(s), []).append((s, tag))
say("library buckets:", {tag: len(st) for tag, st in ALL_LIB.items()})
if not os.environ.get("IVV_TEST_LIBS") and len(PUB) != 80312:   # D1: 80,312 = the 68,717 of the eight older libraries + HemoPI (22 files) + StarPepDB = the PUB set of the earlier evaluation's B tier
    C.stop(2, f"curated union {len(PUB)} != 80312 (T5)")

def kmax(m):
    return max(3, int(0.2 * m + 1e-9))
def lib_hit(q):
    """first library sequence that is identical, within 3 edits, or >=80% identical (1-d/max(len)); returns (tag, d) or None"""
    L = len(q)
    for n in range(max(3, L - 6), L + 7):
        m = max(L, n); k = kmax(m)
        if abs(n - L) > k:
            continue
        for r, tag in BYL.get(n, ()):
            d = edlib.align(q, r, task="distance", k=k)["editDistance"]
            if d != -1:
                return (tag, d)
    return None
POOL = mp.Pool(NPROC) if NPROC > 1 else None
def hits_many(qs):
    if POOL is None:
        return [lib_hit(q) for q in qs]
    return POOL.map(lib_hit, qs, chunksize=1)

# ------------------------------------------------------------------ selection
taken_prot = set()                 # one window per protein over the whole negative collection
accepted = []                      # dict rows
acc_byL = collections.defaultdict(list)
def near_accepted(q):
    L = len(q)
    for n in range(max(3, L - 6), L + 7):
        m = max(L, n); k = kmax(m)
        if abs(n - L) > k:
            continue
        for r in acc_byL.get(n, ()):
            if edlib.align(q, r, task="distance", k=k)["editDistance"] != -1:
                return True
    return False

REJ = {}                           # sequence -> reason (a rejection stays valid: the accepted set only grows)
def ranked(p, mode, M):
    """up to M windows (global start, protein index, distance) for positive p in matching order; windows of already-taken proteins are left out"""
    L = len(p); st, F, pr = windows(L)
    ok = ~np.isin(pr, np.fromiter(taken_prot, dtype=np.int64)) if taken_prot else np.ones(len(st), bool)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return [], [], []
    if mode == "hard":
        d = np.sqrt((((F[idx] - feats(p)) / SCALE) ** 2).sum(axis=1)) + rng.random(len(idx)).astype(np.float32) * 1e-4
        part = np.argpartition(d, M)[:M] if len(d) > M else np.arange(len(d))
        part = part[np.argsort(d[part])]
        return st[idx[part]], pr[idx[part]], d[part]
    sel = rng.permutation(len(idx))[:M]
    return st[idx[sel]], pr[idx[sel]], np.full(len(sel), np.nan, dtype=np.float32)

def fill(p, mode, need):
    """`need` accepted windows for positive p, in matching order.  Rejected: sequence already seen, identical/near (<=3 edits or >=80%) to an accepted negative,
    or a library hit.  Goes down the distance ranking (hard) / the random order (easy) as far as needed; marks a protein as taken only when its window is accepted."""
    L = len(p); got = []; M = 400
    while len(got) < need:
        sts, prs, dds = ranked(p, mode, M)
        if len(sts) == 0:
            C.stop(4, f"the pool is exhausted for positive {p} ({mode}): {len(got)} of {need} windows (T12)")
        i = 0
        while i < len(sts) and len(got) < need:
            chunk = []
            while i < len(sts) and len(chunk) < 4 * NPROC:
                pj = int(prs[i]); s0 = int(sts[i] - offs[pj]); seq = pool.Sequence[pj][s0:s0 + L]
                if pj not in taken_prot and seq not in REJ and all(seq != c[0] for c in chunk) and not near_accepted(seq):
                    chunk.append((seq, pj, s0, float(dds[i])))
                i += 1
            if not chunk:
                continue
            hs = hits_many([c[0] for c in chunk])
            for (seq, pj, s0, dist), h in zip(chunk, hs):
                if h is not None:
                    REJ[seq] = "lib:" + h[0]; continue
                if len(got) >= need or pj in taken_prot or near_accepted(seq):
                    continue
                taken_prot.add(pj)
                got.append(dict(seq=seq, prot=pj, start0=s0, dist=dist, rank=len(got) + 1))
                acc_byL[len(seq)].append(seq)
        if len(got) < need:
            if M >= 200000:
                C.stop(4, f"cannot find {need} acceptable {mode} windows for positive {p}: only {len(got)} after {M} candidates (T12)")
            M *= 5
    return got

order = list(rng.permutation(len(POS)))
rows = []
for n_i, ii in enumerate(order):
    p = POS[ii]
    h = fill(p, "hard", N_EVAL)                            # v2: charge-matched windows are a diagnostic only: 10 per positive, no calibration split
    for c in h:
        c["set"] = "eval_hard"
    e = fill(p, "easy", N_EVAL + N_CAL)
    for j, c in enumerate(e):                              # easy windows came in random order already
        c["set"] = "eval_easy" if j < N_EVAL else "cal_easy"
    for c in h + e:
        c["matched_pos"] = p
        rows.append(c)
    if (n_i + 1) % 10 == 0:
        say(f"matched {n_i+1}/{len(POS)} positives; accepted windows {len(rows)}; proteins used {len(taken_prot)}")
if POOL:
    POOL.close()

# ------------------------------------------------------------------ annotate + peers' training overlap + Peptipedia exact
RES = pd.DataFrame(rows)
RES["protein_acc"] = RES.prot.map(lambda i: pool.Entry[i]); RES["protein_name"] = RES.prot.map(lambda i: pool["Protein names"][i])
RES["organism"] = RES.prot.map(lambda i: pool.Organism[i]); RES["start_1based"] = RES.start0 + 1
RES["length"] = RES.seq.str.len()
F_ = np.stack([feats(s) for s in RES.seq]); RES["charge"], RES["kr_frac"], RES["hyd_frac"], RES["w_frac"] = F_[:, 0], F_[:, 1], F_[:, 2], F_[:, 3]
RES["exact_Peptipedia"] = RES.seq.map(lambda s: int(s in pep)) if pep else ""
STDRE = re.compile(r"(?<![A-Za-z])[ACDEFGHIKLMNPQRSTVWY]{6,60}(?![A-Za-z])")
import glob
def harvest(paths):
    toks = set()
    for p in paths:
        try:
            for line in open(p, encoding="utf-8", errors="replace"):
                if not line.startswith(">"):
                    toks.update(STDRE.findall(line))
        except OSError:
            pass
    return toks
PEERS = collections.OrderedDict([
    ("amPEPpy", sorted(glob.glob(C.RAW + "ampeppy/20261201/repo/training_data/*.fasta"))),
    ("AMPlify", [C.RAW + "amplify/20261201/repo/data/" + f for f in ("AMPlify_AMP_train_common.fa", "AMPlify_AMP_test_common.fa", "AMPlify_non_AMP_train_balanced.fa", "AMPlify_non_AMP_test_balanced.fa")]),
    ("AMPScannerV2", sorted(glob.glob(C.RAW + "ampscanner2/20261201/repo/original-dataset/*.fa"))),
])
for name, paths in PEERS.items():
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        RES["peer_overlap_" + name] = ""; say(f"peer training files {name}: none found (not checked)"); continue
    toks = harvest(paths)
    byl = collections.defaultdict(list)
    for t in toks:
        byl[len(t)].append(t)
    def flag(q):
        L = len(q)
        if q in toks:
            return 1
        for n in range(max(3, L - 6), L + 7):
            m = max(L, n); k = kmax(m)
            if abs(n - L) > k:
                continue
            for r in byl.get(n, ()):
                if edlib.align(q, r, task="distance", k=k)["editDistance"] != -1:
                    return 1
        return 0
    RES["peer_overlap_" + name] = [flag(q) for q in RES.seq]
    say(f"peer training files {name}: {len(toks)} sequences; negatives overlapping (exact/<=3 edits/>=80%): {int(RES['peer_overlap_' + name].sum())} of {len(RES)}")

RES["nid"] = [f"N{i+1:05d}" for i in range(len(RES))]
cols = ["nid", "set", "seq", "length", "matched_pos", "rank", "dist", "charge", "kr_frac", "hyd_frac", "w_frac", "protein_acc", "protein_name", "organism", "start_1based",
        "exact_Peptipedia", "peer_overlap_amPEPpy", "peer_overlap_AMPlify", "peer_overlap_AMPScannerV2"]
for s in ("eval_hard", "eval_easy", "cal_easy"):
    RES[RES["set"] == s][cols].to_csv(OUT + f"neg_{s}.tsv", sep="\t", index=False, lineterminator="\n")

# ------------------------------------------------------------------ checks and quality report
bad = []
if RES.seq.duplicated().any():
    bad.append(f"duplicate negative sequences: {int(RES.seq.duplicated().sum())}")
if RES.protein_acc.duplicated().any():
    bad.append("a protein contributes more than one window")
if set(RES.seq) & lit:
    bad.append("a negative equals one of the 245 literature sequences")
if set(RES.seq) & (td | PUB | amps | e1dev):
    bad.append("a negative is an exact member of a reference library")
cnt = RES.groupby("set").size().to_dict()
for s in ("eval_hard", "eval_easy"):
    if cnt.get(s, 0) != N_EVAL * len(POS):
        bad.append(f"{s}: {cnt.get(s)} windows, expected {N_EVAL * len(POS)}")
for s in ("cal_easy",):
    if cnt.get(s, 0) != N_CAL * len(POS):
        bad.append(f"{s}: {cnt.get(s)} windows, expected {N_CAL * len(POS)}")
# independent re-check of the library rule with plain dynamic programming on a random sample (second implementation, T5)
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
samp = RES.sample(n=min(40, len(RES)), random_state=C.SEED).seq.tolist()
small = [r for tag in ("TD_ref", "E1_dev", "LIT245") for r in ALL_LIB[tag] if r.isalpha()]
nchk = 0
for q in samp:
    for r in small:
        if abs(len(r) - len(q)) > 6:
            continue
        d = lev(q, r); m = max(len(q), len(r)); nchk += 1
        if d <= 3 or d <= 0.2 * m + 1e-9:
            bad.append(f"second implementation finds a hit for {q} vs {r} (d={d})"); break
say(f"second implementation (plain DP) checked {len(samp)} sampled negatives against TD_ref/E1 dev/literature: {nchk} pair comparisons, hits found: {sum('second implementation' in b for b in bad)}")
Q = []
P = pd.DataFrame({"seq": POS}); F2 = np.stack([feats(s) for s in POS]); P["charge"], P["kr_frac"], P["hyd_frac"], P["w_frac"] = F2[:, 0], F2[:, 1], F2[:, 2], F2[:, 3]
P["length"] = P.seq.str.len()
for s in ("eval_hard", "eval_easy", "cal_easy"):
    R = RES[RES["set"] == s]
    for f in ("length", "charge", "kr_frac", "hyd_frac", "w_frac"):
        sd = math.sqrt((P[f].var(ddof=1) + R[f].var(ddof=1)) / 2) or 1.0
        Q.append(dict(set=s, feature=f, pos_mean=round(float(P[f].mean()), 4), neg_mean=round(float(R[f].mean()), 4), pos_median=round(float(P[f].median()), 4), neg_median=round(float(R[f].median()), 4),
                      smd=round(float((R[f].mean() - P[f].mean()) / sd), 3), mean_match_dist=round(float(R["dist"].mean()), 3) if s.endswith("hard") else ""))
RES["is_ribosomal"] = RES.protein_name.str.contains("ribosomal", case=False).astype(int)
comp = RES.groupby("set").agg(n=("seq", "size"), n_proteins=("protein_acc", "nunique"), ribosomal_share=("is_ribosomal", "mean"), n_organisms=("organism", "nunique")).reset_index()
comp.to_csv(OUT + "neg_source_composition.tsv", sep="\t", index=False, lineterminator="\n")
say("SOURCE COMPOSITION of the negatives:\n" + comp.to_string(index=False))
RES.groupby(["set", "organism"]).size().reset_index(name="n").sort_values(["set", "n"], ascending=[True, False]).groupby("set").head(8).to_csv(OUT + "neg_top_organisms.tsv", sep="\t", index=False, lineterminator="\n")
pd.DataFrame(Q).to_csv(OUT + "neg_match_quality.tsv", sep="\t", index=False, lineterminator="\n")
say("MATCH QUALITY (standardised mean difference negatives - positives):\n" + pd.DataFrame(Q).to_string(index=False))
pd.DataFrame([dict(rule=k, matched=v[0], newly_removed=v[1]) for k, v in rules.items()]).to_csv(OUT + "pool_filter_log.tsv", sep="\t", index=False, lineterminator="\n")
pd.DataFrame(L_["sources"]).to_csv(OUT + "library_sources.tsv", sep="\t", index=False, lineterminator="\n")
open(OUT + "neg_log.txt", "w").write("\n".join(LOG) + "\n")
if bad:
    C.stop(2, "negative-set checks failed: " + "; ".join(bad))
smd_c = [q for q in Q if q["set"] == "eval_hard" and q["feature"] == "charge"][0]["smd"]
if abs(smd_c) > 0.5:
    C.stop(5, f"hard negatives are not charge-matched (standardised mean difference of net charge {smd_c}); T13")
say("s2 done:", cnt)
