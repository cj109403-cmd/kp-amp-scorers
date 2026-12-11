# How to get what is not in this repository

Everything below is **external**: too large, licensed by someone else, or an internal project file. The scripts look for it under one root folder, **`$KP`** (environment variable; default `<pack>/external/`, which `.gitignore` excludes).
Where we know a SHA-256, the scripts check it and stop on a mismatch. Public databases change over time: files downloaded later may differ from ours; the exact files we used, with SHA-256, are listed in `out/neg/library_sources.tsv`.

## Layout expected under `$KP`

```
$KP/
  e1_pack/                          the E1 package (see 1)
  ref_sequences.txt                 TD_ref (see 2)
  ds_tables/                        four literature-extraction tables (see 3)
  indep_val_v1/, newdata_eval_v1/   outputs of two earlier evaluations (only for the anchor check and a cross-check; see 4)
  data_raw/<source>/20261201/...    public databases and third-party repositories (see 5, 6)
```
`20261201` is the date (2026-12-01) on which we downloaded each snapshot; it is only a folder name.

## 1. E1 package (`$KP/e1_pack`, or `$E1P`)
The package of the #1 classifier head, version v2 (2026-12-04): `code/`, `model/` (LoRA snapshots, BMF, reference scale), `data/dev_table.tsv` (E1's training table, 7,508 sequences, SHA-256 `41ae0eb6e9fcd9e3850abacaf58ed37a2cb245eee3f8010647fc3b8d29aa9f7c`), `SHA256SUMS.txt`.
**Not published here; ask the project owner.** Only `data/dev_table.tsv` is read by the isolation and leak-audit scripts; the scoring stage needs the whole package. The package also contains a file with E1's held-out test sequences; the exam scripts deliberately never copy or open it (`s4_score_v2.sh` excludes it).

## 2. `ref_sequences.txt`
The project's internal reference list "TD_ref" (7,784 sequences; the training and development sequences of the project's three scorers plus external sets), one sequence per line; SHA-256 `a0f0ba5dafce94c6ba71d965cdecd092b832a84667cd4b33f4629f3c433baaad`. Internal; **not published here; ask the project owner.**

## 3. `ds_tables/` (literature-extraction tables)
Four internal tables of Klebsiella-pneumoniae MIC records extracted from papers (batch 1; batch 2 records; the blind audit of batch 2; batch-2 values converted to uM). Their SHA-256 are in `out/pos/inputs_hashes.txt`. Not public. What stage 1 made from them, `out/pos/records_merged.tsv`, is shipped (values are as extracted, with known errors, see README section 7).

## 4. Earlier evaluations (optional)
`indep_val_v1/out/{eval_master.tsv,scores/*}` and `indep_val_v1/scripts/*` (anchor check T8 in `s5_analysis_v2.py anchor` and the byte-comparison in `run_stage_v2.sh 0`), and `newdata_eval_v1/out/isolation/isolation_per_sequence.tsv` (cross-check in `s3_isolation_v2.py`). Internal; not needed for anything else.

## 5. Public databases (`$KP/data_raw/<source>/20261201/`)
Download from each database's own site; use their current terms. "In library_sources.tsv" means the exact file names and hashes are listed there.

| folder | source | used for | notes |
|---|---|---|---|
| `dbaasp_full` | DBAASP (https://dbaasp.org, REST API) | reference library; `l3_paper.py` reads the full peptide records with article ids | terms page of 2026-12-01: data free to use and redistribute, **acknowledge DBAASP** |
| `dramp`, `apd6`, `dbamp`, `campr4`, `satpdb`, `hemolytik2`, `hemopi`, `starpepweb` | DRAMP (dramp.cpu-bioinfor.org), APD (aps.unmc.edu), dbAMP (awi.cuhk.edu.cn/dbAMP), CAMPR4 (camp.bicnirrh.res.in), SATPdb, Hemolytik2, HemoPI (webs.iiitd.edu.in/raghava/...), StarPepDB (starpepweb.org) | reference libraries for the similarity rule | in library_sources.tsv; terms not checked |
| `peptipedia` | Peptipedia (peptipedia.cl; Zenodo record 21488992) | only described, not used in the final rule (`include_peptipedia=False` in `s3_isolation_v2.py`) | |
| `ampsphere` | AMPSphere v2022-03 (Zenodo record 6511404) `AMPSphere_v.2022-03.faa.gz` | reference library (predicted peptides) | CC BY 4.0 |
| `grampa` | GRAMPA: https://github.com/zswitten/Antimicrobial-Peptides, revision `ac9773d17f152b365bc3879dad9e3fd3aa7a07cb`, file `data_grampa.csv` | hard negatives H2, reference library | no licence text in our snapshot |
| `uniprot` | UniProtKB/Swiss-Prot via https://rest.uniprot.org, downloaded 2026-12-01 | the protein pool for the random windows | CC BY 4.0. File `uniprot_neg_reviewed.tsv`, 20,116,353 bytes, SHA-256 `2e15a2b97f2883b7c93f5c2580fe07c7571f06281857dc27307cff8a338e772d`: reviewed entries, 5-100 aa, **without** the keyword "Antimicrobial"; columns `Entry, Entry Name, Reviewed, Protein names, Organism, Length, Sequence, Keywords, Subcellular location [CC], Signal peptide, Propeptide, Peptide`. UniProt changes every release, so a new download will not match the hash; the windows we used are in `out/neg/neg_*.tsv` anyway. The exact query string was not saved. |

## 6. Third-party tools (`$KP/data_raw/<name>/20261201/repo`, or the `*_REPO` environment variables)
Clone at the revision we used (repository state of 2026-12-01; the id is what GitHub reported at that time):

| tool | repository | revision | licence (as in the repository) |
|---|---|---|---|
| amPEPpy | github.com/tlawrence3/amPEPpy | `85aab3428b328d9fe4744052258746d8f4ba7bf6` | GPL-3.0 |
| Macrel | github.com/BigDataBiology/macrel | `d2b35eb0e8aa9f57027408b6b72722a9e36f6d5e` | MIT |
| AMPlify | github.com/bcgsc/AMPlify | `3a07713c25b8a21ef66d31d10e121989d26d9320` | GPL-3.0 (commercial terms in the file) |
| AMP Scanner v2 | github.com/dan-veltri/amp-scanner-v2 | `16d48ef78d150853bd4bd8a3b18b50b03a357a85` | GPL-3.0 |
| APEX / ApexGO | github.com/Yimeng-Zeng/ApexGO | `10a355a4220e6f8f432d62b267317b5b8b337dc8` | MIT |
| ampir | github.com/Legana/ampir (R package; also on CRAN) | `93bcaa2d074d946eac5d66ef8d3640724e68d725` | GPL (>= 2) |

The wrappers `scripts/run_*.py` import the authors' code at run time and do not copy it. ESM-C 600M: see `scorers/amp_classifier/README.md`.
