# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Stage 1. Merge the two literature-extraction batches of Klebsiella pneumoniae MIC records, convert batch-2 values to uM, drop records the blind audit marked wrong or the extractor marked doubtful.
# Inputs  : four internal tables under <KP>/ds_tables/ (batch 1 records, batch 2 records, blind-audit result, batch-2 uM conversion); their SHA-256 are in out/pos/inputs_hashes.txt. NOT shipped.
# Outputs : out/pos/records_merged.tsv, out/pos/inputs_hashes.txt.
# Runs from this pack alone: no (internal extraction tables are not public); its output records_merged.tsv IS shipped
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 47e031f737b5e812
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""indep_val_v2 stage 1: merge DS batch 1 (KpMIC_新序列表, 238 records / 175 seqs) and DS batch 2 (DS round 3, 219 records / 177 seqs) into one record table,
convert batch-2 values to uM, drop batch-2 records that the blind audit marked wrong, and classify every sequence (pos / inactive / indet) at T=32 and T=16.
No scorer is run.  Usage: python3 -I -B s1_build_units.py   (needs only pandas)"""
import os, re, sys, math, hashlib, collections
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the pack folder
KP = os.environ.get("KP", os.path.join(ROOT, "external"))
B = os.environ.get("IVV_BASE", ROOT)
OUT = B + "/out/pos/"
def sha(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()
P1 = KP + "/ds_tables/batch1_KpMIC_new_sequences.csv"
P2 = KP + "/ds_tables/batch2_KpMIC_records.csv"
PA = KP + "/ds_tables/batch2_blind_audit_final.tsv"
PC = KP + "/ds_tables/batch2_records_converted_uM.tsv"
assert sha(P1).startswith("f6e24067db12f90a") or sha(P1).startswith("f6e25240"), sha(P1)
hashes = {"batch1": sha(P1), "batch2_records_v2": sha(P2), "audit_final": sha(PA), "scope_converted": sha(PC)}
print(hashes)
MASS = dict(A=71.0788, R=156.1875, N=114.1038, D=115.0886, C=103.1388, E=129.1155, Q=128.1307, G=57.0519, H=137.1411, I=113.1594,
            L=113.1594, K=128.1741, M=131.1926, F=147.1766, P=97.1167, S=87.0782, T=101.1051, W=186.2132, Y=163.1760, V=99.1326)
def mw(seq, amid):
    return sum(MASS[a] for a in seq) + 18.0153 - (0.9847 if amid else 0.0)

# ---------------- batch 1
k1 = pd.read_csv(P1, encoding="utf-8-sig", dtype=str, keep_default_na=False)
assert len(k1) == 238 and k1["序列"].nunique() == 175
def paper_key(pmid, doi, fallback):
    pmid = (pmid or "").strip(); doi = (doi or "").strip().lower()
    return ("PMID:" + pmid) if pmid and pmid.upper() != "NR" else (("DOI:" + doi) if doi else fallback)
R = []
for r in k1.to_dict("records"):
    try: um = float(r["MIC(µM)"])
    except ValueError: um = float("nan")
    R.append(dict(batch=1, rec=r["记录ID"], seq=r["序列"], paper=paper_key(r["论文PMID"], r["论文DOI"], r["来源论文"]), comp={"等于": "eq", "大于": "gt"}[r["比较符"]], um=um,
                  endpoint=r["端点"], mbc_mix=int(r["F_MIC与MBC混写"].strip() != ""), multi=int(r["F_合并多株值"].strip() != ""), conflict=int(r["F_备注冲突"].strip() != ""),
                  doubtful=0, audit="batch1_unaudited", strain_class=r["菌株类别"], resist=r["耐药信息"], cterm=r["C端归类"], raw=f'{r["MIC原值"]} {r["原单位"]}', strain=r["菌株"]))
# ---------------- batch 2
k2 = pd.read_csv(P2, encoding="utf-8-sig", dtype=str, keep_default_na=False)
au = dict(zip(*[pd.read_csv(PA, sep="\t", dtype=str)[c] for c in ("rec", "final")]))
sc = pd.read_csv(PC, sep="\t", dtype=str).set_index("rec")
bad_parse = []
def parse_val(raw):
    s = raw.strip().replace("≥", "").replace(" ", "")
    s = re.sub(r"\(.*\)$", "", s)          # '100 (58.30)' -> 100 ; '>100 (>70.74)' -> >100
    s = s.lstrip(">")
    s = s.split("/")[0]                    # '32/32' (MIC/MBC) -> 32
    return float(s)
conv_check = []
for r in k2.to_dict("records"):
    amid = r["C端归类"] == "amidated"; M = mw(r["序列"], amid)
    unit = r["原单位"].replace("μ", "µ").lower()
    try:
        v = parse_val(r["MIC原值"])
    except Exception:
        bad_parse.append((r["DS记录ID"], r["MIC原值"])); v = float("nan")
    if unit in ("µm",): um = v
    elif unit == "mm": um = v * 1000.0
    elif unit in ("µg/ml", "µg.ml^-1"): um = v / M * 1000.0
    else: um = float("nan"); bad_parse.append((r["DS记录ID"], "unit " + r["原单位"]))
    rid = r["DS记录ID"]
    if rid in sc.index:
        try: conv_check.append((rid, um, float(sc.loc[rid, "um"])))
        except ValueError: pass
    comp = {"=": "eq", ">": "gt", "≥": "gt"}[r["比较符"]]
    R.append(dict(batch=2, rec=rid, seq=r["序列"], paper=paper_key(r["PMID"], r["DOI"], r["DS论文编号"]), comp=comp, um=um, endpoint=("MIC" if r["端点"] == "MIC" else "MIC/MBC混写"),
                  mbc_mix=int(r["端点"] != "MIC"), multi=0, conflict=0, doubtful=int(r["核验状态(DS)"] != "已核"),
                  audit=("audit_" + au[rid]) if rid in au else "unaudited", strain_class=r["菌株类别"], resist=r["耐药信息"], cterm=r["C端归类"], raw=f'{r["MIC原值"]} {r["原单位"]}', strain=r["菌株"]))
D = pd.DataFrame(R)
print("bad parse:", bad_parse)
cc = pd.DataFrame(conv_check, columns=["rec", "mine", "theirs"]); cc["rel"] = (cc.mine / cc.theirs - 1).abs()
print(f"conversion check vs planner's converted values: n={len(cc)} max rel diff {cc.rel.max():.4f}; n>1%: {(cc.rel>0.01).sum()}")
print(cc.sort_values("rel", ascending=False).head(5).to_string())
D["excluded"] = ((D.audit.str.startswith("audit_EXCLUDE")) | (D.doubtful == 1) | D.um.isna()).astype(int)
D["paper_key"] = D.paper
D.to_csv(OUT + "records_merged.tsv", sep="\t", index=False)
print(D.groupby(["batch", "excluded"]).size().to_string()); print(D.groupby(["batch", "audit"]).size().to_string())
open(OUT + "inputs_hashes.txt", "w").write("\n".join(f"{k}\t{v}" for k, v in hashes.items()) + "\n")
