# E1: an antimicrobial-peptide score (amp-classifier)

English | [简体中文](README.zh-CN.md)

E1 gives a peptide of 8-50 amino acids one number: how much it looks like a peptide that has at least one recorded MIC of 32 µM or lower in DBAASP. It is meant for the coarse ranking of a list of candidate sequences, so that clearly unlike ones end up at the back of the list.

This repository holds the scoring code. The trained model files, the ESM-C 600M weights and the training data are not in it (see [Requirements](#requirements)). The model is frozen; there is no training code here.

Evidence labels used in this README and in `docs/`: **measured** means observed by the authors in a run or a count on the actual files; **project records** means stated in project documents and not recomputed for this repository; **[not tested]**, **[not done]**, **[unverified]** and **[inference]** mean what they say.

## What E1 is, and what it is not

- E1 is a relative reading. A new peptide is read on a fixed reference ruler (the score distribution of 1,754 reference sequences), so a higher E1 means "more like the DBAASP peptides with an active record". It is **not a probability** and cannot be turned into one with this code.
- It is **not a prediction of the MIC** against *Klebsiella pneumoniae* or any other species. The labels it was trained on come from DBAASP and do not distinguish species, strains or culture conditions: a positive label means "at least one record, on some organism, at or below 32 µM".
- It does not say anything about **haemolysis or toxicity**, and it is not a guarantee of activity in the laboratory.
- It has not been compared with existing antimicrobial-peptide predictors, so nothing here supports the statement that it is better than them. E1 has not been evaluated on the held-out test set, so there is no held-out result either (see `docs/VALIDATION.md`).

## Requirements

- Python 3.12 or newer and an NVIDIA GPU with CUDA. Scoring runs on the GPU only; without a CUDA device the program prints a message and exits with status 2.
- The **ESM-C 600M weights**, which you obtain yourself: Hugging Face `biohub/ESMC-600M`. The program checks that `model.safetensors` has SHA-256 `526573c304b7718f9cfd2a8adf79638feb6752eb38056968bf21d9036b7882ce`. The licence of these weights has not been verified (`docs/ENVIRONMENT.md`).
- The **model bundle** (nine files: six LoRA checkpoints, the BMF parameters, the reference ruler and the LoRA settings), distributed separately from this code. It goes into `model/`; see `model/README.md`.
- GPU memory: the program prints a warning when less than 6 GiB is free. The real minimum was not measured [not tested]. An earlier scoring tool of the project needed about 12 GiB free (project records).

The code was run in one environment only (`docs/ENVIRONMENT.md`). The ESM-C implementation it expects is `EsmcForMaskedLM` from the `esm` package, version 3.4.1.post1; other ESM-C implementations were not tried [not tested].

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install .                  # or, for development: pip install -e ".[dev]"
```

`pip` installs `numpy`, `biopython`, `torch` (2.11.x), `esm` (3.4.1 or 3.4.2), `transformers` (4.57.6 or newer 4.x, as `esm` requires) and `peft` as declared in `pyproject.toml`. If you want exactly the versions that were tested, install them first with `pip install -r requirements-tested.txt` (the file points pip to the PyTorch package index for the CUDA build of torch).

After installation the command `score-e1` and `python -m amp_classifier` do the same thing.

## Quick start

Put the model bundle in `model/` at the root of the repository, next to `SHA256SUMS.txt`:

```
SHA256SUMS.txt
model/LORA_CONFIG.json
model/reference_stats.json
model/bmf/bmf_v1.npz
model/lora/lora_s{101,102}_e{3,4,5}.pt
examples/example_input.fasta
examples/example_expected_output.tsv
```

Then, from the repository root:

```bash
sha256sum -c SHA256SUMS.txt        # 11 lines, all OK

ESMC=/path/to/ESMC-600M            # folder with config.json and model.safetensors from Hugging Face
score-e1 --input examples/example_input.fasta --model-dir model --esmc-dir "$ESMC" \
         --out my_output.tsv --compare examples/example_expected_output.tsv
```

The program prints that the model files match `SHA256SUMS.txt`, that the ESM-C weights hash matches (hashing the 2.3 GB file takes a while; `--skip-esmc-hash` skips it), the GPU it found, the number of sequences scored, and a comparison line. The last line should be `COMPARE OK (max difference <= 0.05)`; otherwise the exit status is 3 and the environment is the first thing to check.

To score your own peptides, replace `--input` with your FASTA or TSV/CSV file and choose a new `--out` name; an existing output file is never overwritten.

**About the example.** The 12 sequences in `examples/example_input.fasta` are nine well-known literature peptides (magainin 2, pexiganan, melittin, LL-37, cecropin A, indolicidin, buforin II, temporin A, aurein 1.2) and three artificial ones (a GS repeat, a DE repeat, poly-Ala) that only show the format. The literature sequences were written from memory and were not checked against the original papers: do not cite them as reference sequences. The scores in `examples/example_expected_output.tsv` are demonstration readings, not statements about whether these peptides are active.

## Input and output

**Input.** A FASTA file, or a TSV/CSV table. In FASTA the id is the first word of the `>` line and wrapped sequence lines are joined. A table needs a column `id` (or `row_id`) and a column `sequence`; the delimiter is a tab if the first line contains one, otherwise a comma. Every row must satisfy:

- at most 20,000 rows; ids non-empty and unique, without tab or line break;
- sequences of 8 to 50 residues, upper case, only the 20 standard amino acids (`ACDEFGHIKLMNPQRSTVWY`). Lower case is rejected, not converted.

If any row fails, nothing is scored: the program prints `input error: ...` and exits with status 2. A table with repeated column names, or with data rows wider than the header, is also rejected.

**Output.** A new tab-separated file (UTF-8) with one row per input row, in input order:

| Column | Meaning |
|---|---|
| `id`, `sequence`, `length` | as read |
| `E1` | the score; higher means more like an active DBAASP peptide |
| `LoRA_snapshot` | mean logit of the six LoRA checkpoints (the raw logit, before the ruler) |
| `BMF` | decision value of the BMF logistic-regression head (raw, before the ruler) |
| `note` | `ok`, or a warning for sequences longer than 25 residues: the metric was evaluated on 8-25 aa only |

Numbers are written with full float precision. Next to it the program writes `<out>.meta.json` with the number of sequences, order, batch size, run time, the SHA-256 of the input file, the GPU name, the Python and package versions, and the **folder paths you passed** as `--esmc-dir` and `--model-dir`; look at it before sharing it.

**Options.**

| Flag | Default | Meaning |
|---|---|---|
| `--input` | required | FASTA or TSV/CSV |
| `--out` | required | output TSV; the program refuses if it or `<out>.meta.json` already exists, or if the folder it would be written to does not exist |
| `--model-dir` | required | the model folder; its parent must hold `SHA256SUMS.txt` |
| `--esmc-dir` | required | folder with the ESM-C 600M files |
| `--order` | `sorted` | `sorted`: batches are formed by (length, sequence), independent of row order; `given`: file order |
| `--batch` | 32 | sequences per GPU batch; a whole number of at least 1 (anything else is refused when the command line is read, exit status 2) |
| `--skip-esmc-hash` | off | do not hash `model.safetensors`; also lets the run continue, with a warning, when `SHA256SUMS.txt` is missing |
| `--compare` | none | an expected-output TSV (columns `id`, `E1`; `sequence` is compared if present); a file that does not exist is refused before scoring |
| `--tol` | 0.05 | largest absolute difference in E1 that still counts as a match for `--compare` |

The hash of the nine model files is checked on every run unless the manifest is missing and `--skip-esmc-hash` is given. The program sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1` and `TOKENIZERS_PARALLELISM=false` unless you have set them yourself, so the Hugging Face libraries do not go to the network.

**Exit status.**

| Status | Meaning |
|---|---|
| 0 | scored; with `--compare`, the comparison passed |
| 1 | uncaught exception (a Python traceback) |
| 2 | the input or the set-up cannot be used, with a message on standard output: invalid input, existing output file, the folder of `--out` does not exist, `--compare` file does not exist, incomplete model folder, a changed or unlisted model file or a missing `SHA256SUMS.txt` (`model check failed: ...`), no `model.safetensors`, ESM-C hash differs, no CUDA device. Usage errors of the argument parser (among them a `--batch` below 1) also exit with 2; their usage line and `error:` line go to standard error |
| 3 | `--compare` failed, including a repeated id in the expected table (one line `COMPARE FAILED: ...`) |

## How E1 is computed

E1 = (z(LoRA) + z(BMF)) / 2, where z(v) = (v - mean) / (std + 1e-12) uses a mean and a population standard deviation frozen in `model/reference_stats.json`. The LoRA part is the logit of ESM-C 600M with low-rank adapters on the attention of all 36 blocks and a linear head on the mean-pooled residue states, averaged over six checkpoints (two seeds, epochs 3, 4 and 5). The BMF part is a logistic regression (C = 0.001) on the mean-pooled output of ESM-C block 3 (index 3 counting from 0, i.e. the fourth transformer block; 1,152 numbers) plus 428 hand-made sequence features. The ruler is the distribution of the two parts over the 1,754 held-out test sequences (sequences only), so a new peptide is read against them. Details, training settings and the ruler's numbers are in `docs/MODEL.md`; the data are described in `docs/DATA.md`.

## Reproducibility

- **E1 depends slightly on which sequences share a GPU batch.** The encoder runs in bf16 and shorter sequences in a batch are padded. The same sequence placed in different batches differed in E1 by up to about 0.03 (measured by the authors); on the reference batch the standard deviation of E1 is about 0.95. **Differences smaller than about 0.03 between two sequences should not be interpreted.**
- With the default `--order sorted` batches are formed from (length, sequence), so the result does not depend on the row order of the file. It does depend on which sequences are in the file (the batches change when you add or remove rows); this follows from the batch effect above [inference]. For a bit-for-bit reproduction keep the same file, `--batch` and `--order`.
- On the one machine used, repeated runs with identical input and flags gave identical output (project records, not recomputed). Identical output on another GPU, driver, library version or operating system was not tested [not tested]. Library messages in the tested environment (Transformer Engine, xformers and flash-attn not installed) are described in `docs/ENVIRONMENT.md`.
- The default tolerance of `--compare` (0.05 in E1) is larger than the biggest difference seen between a default-order run on the 1,754 reference sequences and the scores locked in the project (0.029; project records, `docs/VALIDATION.md`). If a comparison on your machine fails, check the environment before the tolerance.

## Limitations

- E1 answers "does this look like a DBAASP peptide with an active record on any organism". It is a coarse filter. For a given species or for haemolysis use other tools.
- Labels come only from DBAASP, with no split by species or conditions. About half of the labels rest only on records of amidated or acetylated peptides (project records), while the model sees only the letters, not the termini.
- Only 8-50 aa and the 20 standard amino acids are accepted. The metric was evaluated on 8-25 aa only; readings for sequences longer than 25 aa deserve more caution (the `note` column flags them).
- Use the **ranking**, not a threshold. The threshold t* = -0.9551 found in the project was fixed on a within-fold z scale during model selection; carrying it to the frozen ruler was not validated.
- The closer a candidate list is in composition to the reference batch (86.8% of it is 8-25 aa), the more reliable the reading. A list of very different sequences is read less reliably.
- All data come from one database, so the cross-validation readings may be optimistic [inference]. Some held-out test sequences have close relatives in the development data, by design of the split, so any number on that set has to be read with that in mind (`docs/DATA.md`); no held-out result is reported here.
- The two checks that would show whether E1 helps in practice, a comparison with other tools and an evaluation on the held-out test set, have not been done.

## Development

```bash
pip install -e ".[dev]"
pytest                    # tests marked "gpu" need a CUDA GPU, the ESM-C weights and the model folder
ruff check
ruff format --check
```

Tests marked `gpu` find the weights and the model folder through the environment variables `AMP_ESMC_DIR` and `AMP_MODEL_DIR`; `pytest -m "not gpu"` runs the others. The scores depend on every detail of the numerical code (`esmc.py`, `features.py`, `scoring.py` and `batching.py` in `src/amp_classifier/`: bf16 autocast, float32 adapters, pooling, checkpoint key names, batch order): do not tidy it up without re-running the comparison with the reference outputs.

## Known issues

These behave as described on the tested environment; none of them changes the score of a valid run.

1. **Error messages go to standard output**, the same place as the results. The exception is usage errors of the argument parser: the usage line and the `error:` line go to standard error (exit status 2).
2. **The expected table of `--compare` needs the columns `id` and `E1`;** without them the program stops with a bare `KeyError` [read from the code].
3. **Only `model.safetensors` of the ESM-C folder is hash-checked,** not its `config.json` or tokenizer files [read from the code].

## Documentation

- `docs/MODEL.md`: model card (architecture, training settings, reference ruler).
- `docs/DATA.md`: label rules and a caution on the held-out set.
- `docs/VALIDATION.md`: what was checked and how, with evidence labels.
- `docs/ENVIRONMENT.md`: tested environment, ESM-C weights, licences of the dependencies.
- `CHANGELOG.md`.

## License

No licence has been selected yet. Until one is added, no permission to use, copy or modify the code is granted. The dependencies have their own licences, and the licence of the ESM-C weights is not verified (`docs/ENVIRONMENT.md`). The terms of use of DBAASP, the source of the training labels, have not been checked either [unverified].

## Citation

A citation entry will be added. Until then please refer to the repository and the version in `pyproject.toml`.
