# Environments used in the original run

The exam was run in WSL on one Windows laptop with an NVIDIA RTX 5090 Laptop GPU (24 GB). Four separate conda environments were used because the models need incompatible stacks.
The statistics-only reproduction (README, section 4A) needs none of them.

| env (name on the original machine) | used for | what we know about it |
|---|---|---|
| `amp-esmc` | E1 scorer, amPEPpy, Macrel, all data-prep and statistics scripts | python 3.12.16, torch 2.11.0+cu130, esm 3.4.1.post1, transformers 4.57.6, peft 0.22.0, biopython 1.88, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, edlib 1.3.9.post1, safetensors 0.8.0. Full list: `docs/e1_env/pip_freeze_amp-esmc_env.txt` (it is the training environment of E1, i.e. the whole environment, not a minimal one); `docs/e1_env/ENV.json`. |
| `apex_env` | APEX (CPU only) | torch 1.11 (CPU), per the header of `scripts/run_apex.py`; other versions **not recorded**. |
| `tf1_amp` | AMPlify, AMP Scanner v2 | python 3.6, TensorFlow 1.12, Keras 2.2.4, per the header of `scripts/run_amplify.py`; other versions **not recorded**. |
| `ampir_r` | ampir | R with the CRAN/GitHub package ampir (repository state `93bcaa2d074d946eac5d66ef8d3640724e68d725`, see HOW_TO_GET_DATA.md); R version **not recorded**. |

ESM-C 600M: Hugging Face `biohub/ESMC-600M`, snapshot `5e366569e675ad5ae3512f66bf0b53ffe80ee83e`; `model.safetensors` SHA-256 `526573c304b7718f9cfd2a8adf79638feb6752eb38056968bf21d9036b7882ce`. E1 itself needs about 6-12 GiB of free GPU memory.

All third-party models ran with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and no package was installed while the exam was running; the runners were validated against the authors' own outputs or test data before use (`--validate` / `--selfcheck` modes of the `run_*.py` files; the outcome of the validation is summarised in `out/peers_status.tsv` and `out/analysis/anchor_insitu.tsv`).
`scripts/env.example.sh` shows the environment variables the shell runners read.
