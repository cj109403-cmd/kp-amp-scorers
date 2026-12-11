# original_hashes

SHA-256 lists written on the evaluation machine **before** the pack was cleaned for upload. They describe the original (frozen) files, whose
paths and headers were changed afterwards; they therefore do **not** match the files of this pack, by design. They are kept so that a reader can see
which original file each pack file comes from (see `PROVENANCE.md` at the pack root for original -> pack hash pairs).

| file | what it lists |
|---|---|
| `PREREG_indepval_v2.ORIGINAL.sha256` | the frozen preregistration (first 8 hex digits 35040d71). The pack's `docs/PREREG_indepval_v2.md` has 4 text edits (see PROVENANCE.md) and has another hash. |
| `scripts_SHA256SUMS_original.txt` | the original exam scripts, as run (relative names; `scripts/...`). |
| `prepared_data_SHA256SUMS_original.txt` | the prepared data tables, as used by the exam run. |
| `results_SHA256SUMS_original.txt` | the original result tables (`out/analysis/...`). |
| `leak_audit_*_SHA256SUMS_original.txt` | scripts and outputs of the leak audit as run (the sim_*.tsv tables had two more columns then; see PROVENANCE.md). |
| `ensemble_vote_*` | frozen vote preregistration (first 8 hex digits 033cfc26; the pack copy has one text edit), script and outputs as run. |
