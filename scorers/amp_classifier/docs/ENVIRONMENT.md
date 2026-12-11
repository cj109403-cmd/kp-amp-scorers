# Environment

Evidence labels: **measured** = read from the installed environment or a run record; **project records** = stated in project documents, not recomputed for this repository; **[not tested]**, **[not done]**, **[unverified]** as written.

## Tested environment

The versions below are those of the one environment in which E1 was trained and in which the earlier single-script versions were run and checked. They were read from the environment records of that machine (measured). How the restructured package of this repository behaves is covered by the last section of `VALIDATION.md`.

| Item | Version |
|---|---|
| Python | 3.12.16 |
| torch | 2.11.0+cu130 |
| transformers | 4.57.6 |
| esm | 3.4.1.post1 |
| peft | 0.22.0 |
| biopython | 1.88 |
| numpy | 2.5.5 |
| safetensors | 0.8.0 |
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU, 24 GB (24,463 MiB recorded) |
| Operating system | Linux under WSL (Ubuntu 24.04.5; measured on 2026-12-11) |
| CPU threads | the machine default, 24 (`nproc` 24 and `torch.get_num_threads()` 24; measured on 2026-12-11) |

`requirements-tested.txt` pins the seven packages. The training environment also had scikit-learn 1.9.1, pandas 3.1.1 and scipy 1.18.1; the scorer does not use them. The declared ranges in `pyproject.toml` (for example `numpy>=2.5`, `peft>=0.22`) are wider than what was tested; torch and esm are limited to the tested minor series (`torch>=2.11,<2.12`, `esm>=3.4.1,<3.4.3`; `esm` 3.4.3 needs `transformers` 5.16 or newer, so `transformers` is kept below 5 as in the tested environment).

When ESM-C is loaded, the `esm` package prints notices (seen in the run record) that Transformer Engine, xformers and flash-attn are not installed, so that plain PyTorch implementations are used, and that outputs can differ numerically from the fused kernels. The environment had none of them installed. Whether installing them changes E1 was not tested [not tested]. `peft` also prints a `FutureWarning` that support for Transformers older than 5.6 is deprecated (seen in a GPU run on 2026-12-11). The package metadata of `esm` 3.4.1.post1 requires `transformers` below 5, so the upgrade the warning suggests would conflict with it; the tested pair works as it is.

## Not tested

- Any GPU other than the RTX 5090 laptop GPU; a CPU-only run (the program needs CUDA and refuses to start without it).
- Other versions of Python, torch, esm, peft, transformers, biopython, numpy or safetensors.
- Operating systems other than Linux under WSL: native Windows, macOS and native Linux were not used.
- Other CPU thread counts.
- Whether the output is bit-identical across machines, GPUs, drivers or library versions. Only the same-machine behaviour is recorded (project records).
- A clean installation with dependency resolution from the package index: `pip install .`, `pip install -e ".[dev]"` and `pip install -r requirements-tested.txt`. There was no network when this package was prepared; it was installed with `--no-deps` into an environment that already had the dependencies [not tested].
- ESM-C implementations other than `EsmcForMaskedLM` of `esm` 3.4.1.post1, for example the official `ESMC.from_pretrained("esmc_600m")` route [not tested]. The code needs the module names and the weight format of the Hugging Face snapshot below to fit this class.

## Memory and time

- The program prints a warning when less than 6 GiB of GPU memory is free. The minimum that is really needed was not measured [not tested]. An earlier scoring tool of the project needed about 12 GiB free (project records).
- With the later single-script version (2026-12-09), the peak GPU memory for 64 sequences was about 1,190 MiB (1,192.6 MiB in the last measurement), after the encoder is released once the embeddings are made. This was not measured again for this revision [not done].
- Run times printed by the program in the pre-packaging run: 6 s for 12 sequences and 16-20 s for 1,754 sequences (project records).

## ESM-C 600M weights

The weights are not in this repository and have to be obtained by the user.

- Source: Hugging Face `biohub/ESMC-600M`. E1 was trained and checked with the snapshot `5e366569e675ad5ae3512f66bf0b53ffe80ee83e`.
- File `model.safetensors`: 2,300,201,352 bytes, SHA-256 `526573c304b7718f9cfd2a8adf79638feb6752eb38056968bf21d9036b7882ce`. The program computes this hash on every run (unless `--skip-esmc-hash` is given) and stops if it differs; the other files of the folder are not hashed.
- On 2026-12-11 the file listing of the Hugging Face repository (read through its web API) gave the current revision as `45ba85f9664ac065e37fe130fae1ecf43ba92b01`, last modified 2026-12-07, and gave `model.safetensors` the same size and the same SHA-256 as above. That is a different revision from the snapshot E1 was run with; the weights file is the same, but the other files (configuration, tokenizer files, model card) may differ. A run with the current revision was not made [not tested].
- The program sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1` and `TOKENIZERS_PARALLELISM=false` unless you have set them yourself, and loads the folder you give with `--esmc-dir` only (no download).

## Licences of the dependencies

Read from the package metadata of the installed environment (measured). Only the packages named in the table were looked at; the further packages that these pull in, and the development tools (`pytest`, `ruff`), were not surveyed [not done].

| Package | Version | Licence | Remark |
|---|---|---|---|
| torch | 2.11.0+cu130 | BSD-3-Clause | |
| esm | 3.4.1.post1 | MIT | copyright Chan Zuckerberg Biohub, Inc.; requires torch>=2.11,<2.12, transformers>=4.57.6,<5 and Python>=3.12 |
| peft | 0.22.0 | Apache-2.0 | |
| numpy | 2.5.5 | BSD-3-Clause | the distribution also contains parts under 0BSD, MIT, Zlib and CC0 |
| biopython | 1.88 | "Biopython License Agreement" | the text of this agreement was not read for this document [not done] |
| transformers | 4.57.6 | Apache-2.0 | |
| safetensors | 0.8.0 | Apache-2.0 | |
| ESM-C 600M weights | snapshot above | **not verified** | see below |

None of these is copied into this repository; users install them with `pip`.

### Licence of the ESM-C 600M weights: not verified

On 2026-12-11 the model page https://huggingface.co/biohub/ESMC-600M and its model-card file were read. The metadata block at the top of the model card is:

```
license:
- mit
- other
license_link: https://github.com/Biohub/esm/blob/main/THIRD_PARTY_NOTICE.md
```

so the page states **two** licence values, `mit` and `other`, and no licence name. The file behind `license_link` is a list of third-party libraries that the code of the `esm` repository depends on; it does not mention ESMC-600M. The Hugging Face repository has no licence file (its files are the model card, `config.json`, `model.safetensors`, `modeling_esmc_remote.py`, the tokenizer files, one image and `.gitattributes`). The model card has no licence section. Under "Out-of-Scope or Unauthorized Use Cases" it refers to the Biohub Acceptable Use Policy (https://biohub.org/acceptable-use-policy/), which was also read: it is a policy of conduct for Biohub services (page dated "last updated May 27, 2026"), not a licence, and it says nothing about redistributing weights or about commercial use. The README of the code repository (https://github.com/Biohub/esm) has a short "Licenses" section saying that "these models" are available under the MIT licence, without saying which models, and it does not name the 600M model there.

Reading: the licence of the 600M weights cannot be established from these pages, so nothing is said here about their use or redistribution; the terms that apply to the weights themselves were not found. The page may have been different when the snapshot above was downloaded.
