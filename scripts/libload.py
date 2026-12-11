# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Loads the curated public peptide libraries (DBAASP, DRAMP, APD, dbAMP, CAMPR4, GRAMPA, SATPdb, Hemolytik2, HemoPI, StarPepDB, optionally Peptipedia), AMPSphere and the project reference list TD_ref into python sets; checks that the union is the registered size.
# Inputs  : the raw database files under <KP>/data_raw/... and <KP>/ref_sequences.txt (NOT shipped).
# Outputs : a dict of sets plus a list of source files with SHA-256 (the caller writes out/neg/library_sources.tsv).
# Runs from this pack alone: no (needs the raw databases)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 5af36d16fd4b44ef
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""Reference-library loaders for indep_val_v1.  The code blocks are the earlier evaluation's own (newdata_eval_v1/scripts/s3_isolation.py, itself copied from ds15) with only the
paths and the query-specific parts changed; the loaders must reproduce the stage-1 union of 68,717 curated public sequences or the caller stops (T5).
load() returns dict with: fam_sets (family -> set of sequences), PUB (curated public union), pep (Peptipedia set), amps (AMPSphere set), td (TD_ref set), sources (list of dicts)."""
import os, re, gzip, json, glob, zipfile, io, hashlib, time, collections
import pandas as pd

def read_fasta_text(fh):
    seqs, cur = [], []
    ident = None
    for line in fh:
        if isinstance(line, bytes):
            line = line.decode("utf-8", "replace")
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur:
                seqs.append((ident, "".join(cur)))
            ident, cur = (line[1:].split()[0] if line[1:].split() else ""), []
        else:
            cur.append(line)
    if cur:
        seqs.append((ident, "".join(cur)))
    return seqs

def sha_file(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def load(RAW, REF_TD, say=print, include_peptipedia=True):
    t0 = time.time()
    libs = collections.OrderedDict()
    sources = []
    def reg(tag, path, n, note="", sha=None):
        sources.append(dict(tag=tag, file=path, sha256=sha or sha_file(path), n_records=n, note=note))
    def add(tag, path, seqs, note=""):
        libs.setdefault(tag, set()).update({x.strip().upper() for x in seqs if x and x.strip()})
        reg(tag, path, len(seqs), note)
    p = RAW + "dbaasp_full/20261201/dbaasp_all_list.jsonl"
    seqs = []
    with open(p) as fh:
        for line in fh:
            d = json.loads(line)
            for e in d.get("data", []):
                if e.get("sequence"):
                    seqs.append(e["sequence"])
                for m in e.get("monomers") or []:
                    if m.get("sequence"):
                        seqs.append(m["sequence"])
    add("DBAASP_full_list", p, seqs)
    for p in sorted(glob.glob(RAW + "dramp/20261201/*.fasta")):
        if "smiles" in os.path.basename(p):
            continue
        add("DRAMP:" + os.path.basename(p), p, [s for _, s in read_fasta_text(open(p))])
    for p in sorted(glob.glob(RAW + "apd6/20261201/*.fasta")):
        add("APD6:" + os.path.basename(p), p, [s for _, s in read_fasta_text(open(p))])
    p = RAW + "dbamp/20261201/dbAMP2024.zip"
    with zipfile.ZipFile(p) as z:
        with z.open("dbAMP2024/dbAMP3.fasta") as fh:
            add("dbAMP3", p, [s for _, s in read_fasta_text(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"))])
    p = RAW + "campr4/20261201/CAMPR4_sequences.csv"
    df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="latin-1")
    col = [c for c in df.columns if c.strip().lower().startswith("seq")][0]
    add("CAMPR4", p, df[col].tolist(), f"column {col!r}")
    p = RAW + "grampa/20261201/data_grampa.csv"
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    add("GRAMPA", p, df["sequence"].tolist())
    for p in sorted(glob.glob(RAW + "satpdb/20261201/*.fasta")):
        add("SATPdb:" + os.path.basename(p), p, [s for _, s in read_fasta_text(open(p))])
    for p in sorted(glob.glob(RAW + "hemolytik2/*/*.fasta")):
        add("Hemolytik2:" + os.path.basename(p), p, [s for _, s in read_fasta_text(open(p))])
    old_union = set().union(*libs.values())
    say(f"[{time.time()-t0:.0f}s] old-style public union (stage-1 loaders): {len(old_union)} (stage-1 reported 68717)")
    if len(old_union) != 68717:
        raise RuntimeError("loaders do not reproduce the stage-1 union (68,717) -> stop (T5)")
    hemopi_files = sorted(glob.glob(RAW + "hemopi/*/*.fa")) + sorted(glob.glob(RAW + "hemopi/*/*.fasta"))
    if len(hemopi_files) != 22:
        raise RuntimeError(f"HemoPI files: {len(hemopi_files)} (expected 22)")
    for p in hemopi_files:
        add("HemoPI:" + os.path.basename(p), p, [s for _, s in read_fasta_text(open(p))])
    zp = RAW + "starpepweb/20261201/files.zip"
    member = "files/fasta-by-db/StarPepDB-1.00.fasta"
    with zipfile.ZipFile(zp) as z:
        data = z.read(member)
    sp_seqs = [s for _, s in read_fasta_text(io.StringIO(data.decode("utf-8", "replace")))]
    libs["StarPepDB"] = {x.strip().upper() for x in sp_seqs if x.strip()}
    reg("StarPepDB", zp, len(sp_seqs), f"member {member}", sha=hashlib.sha256(data).hexdigest())
    pep = set()
    if include_peptipedia:
        pp = RAW + "peptipedia/20261201/peptipedia.20240323.sql.gz"
        n_pp = 0; inblock = False
        with gzip.open(pp, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not inblock:
                    if line.startswith("COPY public.peptide ("):
                        inblock = True
                    continue
                if line.startswith("\\."):
                    break
                parts = line.rstrip("\n").split("\t")
                n_pp += 1
                pep.add(parts[1].strip().upper())
        reg("Peptipedia", pp, n_pp, "COPY public.peptide, column 'sequence' (used for exact-match description only)")
        say(f"[{time.time()-t0:.0f}s] Peptipedia records {n_pp}, unique {len(pep)}")
    ap = RAW + "ampsphere/20261201/AMPSphere_v.2022-03.faa.gz"
    with gzip.open(ap, "rt") as fh:
        amps = [s for _, s in read_fasta_text(fh)]
    amps = {s.strip().upper() for s in amps if s.strip()}
    reg("AMPSphere", ap, len(amps), "predicted by Macrel from genomes/metagenomes; not experimental")
    td = set(open(REF_TD).read().split())
    reg("TD_ref", REF_TD, len(td), "dedup_ref_20261209 (#1/#2 train+dev, #3 four external sets)")
    fam = collections.OrderedDict()
    for tag, st in libs.items():
        fam.setdefault(tag.split(":")[0], set()).update(st)
    PUB = set().union(*fam.values())
    say(f"[{time.time()-t0:.0f}s] families {({k: len(v) for k, v in fam.items()})} | PUB curated union {len(PUB)} | TD_ref {len(td)} | AMPSphere {len(amps)} | Peptipedia {len(pep)}")
    return dict(fam_sets=fam, PUB=PUB, pep=pep, amps=amps, td=td, sources=sources)
