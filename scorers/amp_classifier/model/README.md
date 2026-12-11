# model/: the frozen E1 files

In the repository this folder holds only this file. The nine files below are the trained, frozen parts of E1 (the LoRA checkpoints, the BMF head and the reference ruler). They are distributed **separately from the code** and have to be copied here before `score-e1` can run. Nothing else is required in this folder. The ESM-C 600M weights are not part of this bundle (see `docs/ENVIRONMENT.md`). Git ignores everything in `model/` except this file (see `.gitignore`).

**Where to obtain the bundle:** the download location will be given here with the first release.

## The nine files

The paths and SHA-256 values are the `model/` lines of `SHA256SUMS.txt` in the repository root.

| File | Content | SHA-256 |
|---|---|---|
| `LORA_CONFIG.json` | settings of the LoRA component (the code reads rank, alpha and dropout from it) | `9953693cd123797466441c35e38a226adc5ae31f0b5a91c77f53d100321e9e1d` |
| `reference_stats.json` | the reference ruler: mean and standard deviation of the LoRA and BMF components (the code reads these four numbers) | `accde68ddf47b680bfcdfb6fd827111e92fd26b0c8fc2b4a3af1ea8df5ded36b` |
| `bmf/bmf_v1.npz` | parameters of the BMF head: scaler mean and scale, coefficients, intercept | `7a9977ed483802075d2b30131b1e09e6ad8b0eba3a2fa3c085b5a188bb056221` |
| `lora/lora_s101_e3.pt` | LoRA adapter and head tensors, seed 101, epoch 3 | `72ea171230e9946cb08bcbdae61e77bd3643e251cc2d709b399a4d57820b8bca` |
| `lora/lora_s101_e4.pt` | seed 101, epoch 4 | `2b225f67cc279578498f90f20dc8a25007ddb35809a5eb31527d450ae2b5b4d9` |
| `lora/lora_s101_e5.pt` | seed 101, epoch 5 | `0d523bce4fe6021324204eeec025b2825795a5bbaeb9f510fb368274c14f5bec` |
| `lora/lora_s102_e3.pt` | seed 102, epoch 3 | `ce22c65a13a6c176149ef7c82926b12b0c2d9c232a54e41b73f02f73ceec6062` |
| `lora/lora_s102_e4.pt` | seed 102, epoch 4 | `733b8b46c3173c9abb3e945639f1649f2f1a29b1b4e0122746fe704835b940d5` |
| `lora/lora_s102_e5.pt` | seed 102, epoch 5 | `1fd31371bfb3859304d7555c863d19afbf7e9a7be8c37361a206b5326a930896` |

File sizes are not recorded in the manifest and are not given here.

The checkpoint files hold only the adapter matrices and the linear head, not the ESM-C weights. The program loads the `.pt` files with `weights_only=True` and the `.npz` file with `allow_pickle=False`.

## How it must sit next to `SHA256SUMS.txt`

```
SHA256SUMS.txt          <- in the folder that contains model/
model/
  LORA_CONFIG.json
  reference_stats.json
  bmf/bmf_v1.npz
  lora/lora_s101_e3.pt ... lora_s102_e5.pt
```

On every run the program reads `<model-dir>/../SHA256SUMS.txt`, takes the lines whose path starts with `model/`, strips that prefix and checks the hash of the file of that name **inside the folder you pass as `--model-dir`**. It requires that all nine files are listed and match. If a file is missing or changed, or the manifest is missing, the run stops with an error; `--skip-esmc-hash` lets a run continue without a manifest (with a warning), but a manifest that exists is always checked. Each line of the manifest is the hash, two spaces and the path.

To check the folder by hand, run `sha256sum -c SHA256SUMS.txt` in the repository root (the two example files are checked as well).
