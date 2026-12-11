# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The version number is provisional.

## [2.0.0] - 2026-12-11

### Changed

- The two scripts of the earlier single-script version are now an installable Python package, `amp_classifier`, in a `src/` layout, split into the modules `alphabet`, `inputs`, `features`, `scoring`, `integrity`, `compare`, `batching`, `esmc` and `cli`. Installation is declared in `pyproject.toml`.
- Command line: the console script `score-e1` and `python -m amp_classifier`.
- `SHA256SUMS.txt` lists the nine model files under `model/` and the two example files. The model files are distributed separately from the code (`model/README.md`).
- The documentation is in English (`README.md`, with a Chinese translation `README.zh-CN.md`) and split into `docs/MODEL.md`, `docs/DATA.md`, `docs/VALIDATION.md` and `docs/ENVIRONMENT.md`. The evidence labels of the earlier README are kept.
- The example files are in `examples/`; their content is byte-identical to the earlier ones (same SHA-256).
- The free text in the two small model files `LORA_CONFIG.json` and `reference_stats.json` was reduced to what a reader needs; the numbers in them are unchanged (their SHA-256 values are in `SHA256SUMS.txt`).

### Added

- Tests (`tests/`, run with `pytest`; tests that need a GPU carry the marker `gpu`).
- Lint and format configuration (`ruff check`, `ruff format --check`).
- `requirements-tested.txt` with the exact tested versions, `.gitignore`.

### Fixed

These cases of invalid input and failure ended differently in the earlier single-script version (valid input is not affected):

- `--batch` below 1 is refused when the command line is read (usage message, exit status 2), and `Embedder.embed` and `LoraScorer.logits` raise `ValueError` for it. Before, `--batch 0` failed after the models were loaded, `--batch -1` failed in the LoRA stage, and `Embedder.embed(batch=-1)` returned an array that was never filled.
- The folder of `--out` is checked before the scoring starts: a folder that does not exist now ends with a message and exit status 2, instead of `FileNotFoundError` (exit status 1) after the whole run.
- A `--compare` file that does not exist is noticed before the scoring starts (message, exit status 2), instead of `FileNotFoundError` (exit status 1) after the output table was written.
- A repeated id in the `--compare` table now ends with the one-line `COMPARE FAILED: ...` and exit status 3, instead of a traceback and exit status 1.
- A changed or unlisted model file and a missing `SHA256SUMS.txt` (without `--skip-esmc-hash`) now end with the one-line `model check failed: ...` and exit status 2, instead of a traceback and exit status 1.

### Not changed

Outputs unchanged for valid input; see `docs/VALIDATION.md`.

### Differences from the previous revision

For valid input the outputs are byte-identical to the previous revision: 90 command-line cases and 386 function-level probes were compared (`docs/VALIDATION.md`). The differences are:

- The program name in the usage text is `score-e1` (it was `score_e1.py`).
- Helper functions, parameters and constants were renamed or moved to other modules (for example `encode_int` is now `features.encode_residues`); the command line is unchanged (apart from the program name in the usage text, above).
- Internal consistency checks were removed where an earlier check or the next operation already covers them, and the three places that pair ids with sequences now fail on lists of different length instead of dropping the extra items. Affected are only calls with arguments that the command line cannot produce: `bmf_decision` (feature count), `check_input` (list lengths), `b3_features`, `LoraSequenceModel.attach` and the internal checks of `Embedder` and `LoraScorer`.
- `package_versions` only catches a missing package; the Hugging Face offline variables are set by the command line (`main`), not by importing `amp_classifier.esmc`.
- `Embedder.hh` is now `Embedder.hook_handle`; `LoraSequenceModel.attach` returns `None`.
- The run time printed by the program (and written to `.meta.json`) now includes importing the encoder module, about 0.02 s more.

### History

Earlier versions were single scripts used inside the project and were not published; this is the first packaged release.
