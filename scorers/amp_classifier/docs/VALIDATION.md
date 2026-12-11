# Validation: what was checked, and how

Evidence labels: **measured** = a run or a count by the authors on the actual files; **project records** = reported in project documents and **not recomputed** for this repository; **[not tested]**, **[not done]**, **[unverified]**, **[inference]** as written.

Nothing here is a result on the held-out test set: E1 has not been evaluated on it, and no held-out result exists. The numbers in sections 1 and 2 are readings inside the development data; the numbers in sections 4 to 6 compare two ways of computing the same score and say nothing about how well E1 predicts activity.

Sections 1 to 3 are records of the training pipeline, not runs of the scoring code. Sections 4 to 6 are runs of the earlier single-script versions of the scorer (first version of 2026-12-04, later revision of 2026-12-09) on one machine, the one on which E1 was trained (GPU and software in `ENVIRONMENT.md`). The last section was run on this packaged version.

## 1. Cross-validation on the development table (project records)

Four folds of the development data, with no close relatives across folds. Only sequences from new families, 8-25 aa, balanced by length were scored. Metric: PAM, the AUROC after balancing by length bin and class.

| Method | PAM |
|---|---|
| E1 | 0.840 |
| sequence length alone | 0.536 |
| hand-made features with tree models | 0.791 |
| frozen ESM-C with logistic regression (the BMF component) | 0.820 |
| LoRA component alone | 0.835 |

The lead of E1 over BMF is separated from zero (+0.020, interval +0.007 to +0.032); the lead over the LoRA component alone is not.

## 2. The independent fold (project records)

A fifth fold, kept out of model selection, was scored by a model trained on the four other folds, with the recipe registered beforehand and the labels read once: PAM 0.873 (interval 0.79 to 0.93). Every method scored high on this fold, so this **does not show an improvement over 0.84**. The fold has been used and is no longer an independent confirmation.

## 3. Retraining (project records)

Retraining with the same recipe three times gave scores bit-for-bit identical to the locked ones, on the same machine with the same library versions. The reference ruler of a retrained replicate has the same means and standard deviations as the locked one (recorded in `model/reference_stats.json`). Retraining on another machine or with other library versions was not tested [not tested]. This repository contains no training code.

## 4. Run-through of the earlier single-script version before packaging (project records)

Made on the machine that trained E1; the pass criteria were written down before the run. The log of the run states that it was not run on any other machine.

- **Environment.** The versions of the seven packages and the GPU were as listed in `ENVIRONMENT.md`.
- **Twelve example sequences against the project's original scoring tool.** `LoRA_snapshot`: identical (maximum difference 0). `BMF`: maximum difference 4.77e-07, mean 1.29e-07. `E1`: maximum difference 1.46e-07, mean 3.95e-08. Pass criteria: 1e-6 for LoRA and 1e-5 for BMF and E1. Passed.
- **The 1,754 reference sequences against the scores locked in the project.** This uses the sequences only, no labels. Differences are between the new run and the locked scores:

| Order | Quantity | Spearman | max abs. difference | mean | 99th percentile |
|---|---|---|---|---|---|
| `sorted` (default) | E1 | 0.999988 | 0.02877 | 0.002113 | 0.01279 |
| `sorted` | LoRA component | 0.999965 | 0.1276 | 0.009372 | 0.05672 |
| `sorted` | BMF component | 1.000000 | 7.151e-07 | 1.021e-07 | 5.079e-07 |
| `given` | E1 | 0.999998 | 0.006263 | 0.0006362 | 0.002893 |
| `given` | LoRA component | 1.000000 | 0 | 0 | 0 |
| `given` | BMF component | 0.999995 | 0.02047 | 0.002079 | 0.009454 |

The overlap of the top 100 sequences with the locked ranking was 1.00 in both orders. The criteria were: BMF within 1e-5, E1 Spearman at least 0.9999, E1 within 0.05 and top-100 overlap at least 0.98 for `sorted`; LoRA within 1e-6 for `given`. Passed. The log gives the time for the 1,754 sequences as 16 s (`sorted`) and 20 s (`given`) as printed by the program; the 12 examples took 6 s.

Further points from that run-through:

- **Example in a fresh directory.** The earlier version was set up in a new directory and the example was re-run following its quick-start steps; the output agreed with the expected output (project records).
- In that run the model files were not hash-checked, because the checksum list did not exist yet. The hash check of the nine model files is part of every run of the present code.

## 5. Batch composition (measured by the authors; project records)

- The same sequence placed in different batches changed E1 by up to about 0.03; the standard deviation of E1 on the reference batch is about 0.95.
- 200 invented sequences scored once with sorted batches of 32 and once in the original order with batches of 7 differed in E1 by at most 0.0155.
- Two changes that would alter numbers were considered and **not made**: removing the dependence on batch composition (it would need each sequence to be scored alone, or full-precision computation, and the second and third decimals of all scores would move), and rewriting the six-checkpoint averaging (no value changes on the command-line path; only the 15th decimal when the function is called directly). The dependence is therefore still there; see "Reproducibility" in the README.

## 6. The later single-script revision, 2026-12-09 (project records)

This revision fixed some edge cases and tidied the code. For valid input, E1, LoRA and BMF were identical to the first single-script version (the example reproduced the expected output byte for byte). The changes were in error handling and unusual input: the check of the model-file hashes now covers the folder that is really loaded; `--compare` reports repeated ids, reads files with a byte-order mark and can compare sequences; ties in the rank correlation get average ranks; tables with repeated column names, rows wider than the header or ids with a tab or line break are rejected. The encoder is released as soon as the embeddings are made: peak GPU memory for 64 sequences fell from 2,263 MiB to about 1,190 MiB (1,192.6 MiB in the last measurement) with unchanged scores; the run time did not change measurably.

This revision was compared with the version before it byte for byte (standard output, standard error, exit status, written tables and the `.meta.json`, with run time and temporary paths masked): 90 of 90 command-line cases and 386 of 386 function-level probes were identical, valid and invalid input alike. Eight deliberately broken variants were all detected by the comparison. These results hold in the original environment (same GPU, and the default of 24 CPU threads); other machines, versions and thread counts were not tested [not tested].

## 7. Not done

- No comparison with existing antimicrobial-peptide predictors on a common ruler; nothing here supports "better than existing tools" [not done].
- E1 has not been evaluated on the held-out test set; no held-out result exists [not done].
- No run on another machine, GPU, operating system or software version [not done].
- The minimum GPU memory was not measured [not tested]. ESM-C implementations other than `EsmcForMaskedLM` of `esm` 3.4.1.post1 were not tried [not tested].
- No check of the example peptide sequences against the original papers [not done].

## Equivalence of this code with the previous revision

The restructured code (version 2.0.0) was compared with the previous revision (the later single-script revision) on one machine and in the environment of `ENVIRONMENT.md`, on 2026-12-11 (measured). Both revisions were given the same inputs: 90 command-line cases (valid and invalid inputs, table and FASTA formats, `--compare` variants, both batch orders, several batch sizes, missing or changed model files) and 386 function-level probes, 32 of which run the GPU part (20 of these hash the raw arrays). Compared were standard output, standard error, the exit status and every file written (the output tables by SHA-256, the `.meta.json` with the run time masked). Traceback frame lines (file names and line numbers), run times and temporary paths were masked in the comparison.

- **Valid input: identical.** All 37 output tables present in the case folders (one of them an input of a case) are byte-identical, and so are the 20 hashed GPU arrays (embeddings, logits, scores).
- **Command line: 83 of 90 cases identical as they stand.** The other 7 differ only in the program name that `argparse` prints (`score_e1.py` before, `score-e1` now) and in the line wrapping of the usage text that follows from it; with the name masked they are identical too.
- **Probes: 383 of 386 identical.** The 3 that differ are calls with arguments that no command-line path can produce. `bmf_decision` with an embedding of the wrong width still raises a `ValueError`, now with numpy's message instead of the earlier text. `check_input` with an id list and a sequence list of different length returned without a message before; it now raises a `ValueError` (two probes).
- **The comparison itself was checked.** Two runs of the previous revision against each other were identical as well (90 of 90 and 386 of 386), so run-to-run variation on this machine does not disturb the comparison. Eight deliberate one-place changes (for example the epsilon of the z-score, the tie-break of the batch order, the order of the snapshot epochs, one moment angle, the transformer block read for the BMF features) were installed one at a time and compared with the same method (9 of the 90 command-line cases and all the probes): 7 of 8 were detected. The eighth, swapping two output columns, was tried only with the cases that need no GPU, which cannot write a table, so it was not detected there; the byte-identical tables of the full comparison above exclude such a change.
- **After the run** the source files were changed only in layout and comments (formatting, two comments, the module docstring of `cli.py`). The syntax tree of every module, docstrings left out, is identical to the tested one (measured).

Limits: one machine, GPU, driver and set of libraries; other machines were not tested [not tested]. The internal checks that this version removed (listed in `CHANGELOG.md`) cannot be triggered with the shipped model and valid input, so the comparison does not exercise them [inference]. The cases `--batch -1` and an input of 20,000 rows are not part of the comparison.

The changes under "Fixed" in `CHANGELOG.md` concern only how invalid input and failures are handled (a `--batch` below 1; a folder of `--out` that does not exist; a `--compare` file that does not exist; a repeated id in the `--compare` table; a changed or unlisted model file, or a missing `SHA256SUMS.txt`); they were made after this comparison and are not part of it, and valid input is not affected by them [read from the code]. The free-text fields of `model/LORA_CONFIG.json` and `model/reference_stats.json` were also rewritten after the comparison; the numbers in them are unchanged. A run of the 12 example sequences on the GPU with the changed code and the rewritten files gave a table byte-identical to `examples/example_expected_output.tsv` (measured, once, on the same machine); the 90-case comparison was not repeated.
