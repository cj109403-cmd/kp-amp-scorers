# Model card: E1

Evidence labels: **measured** = observed by the authors in a run or a count on the actual files; **project records** = stated in project documents, not recomputed for this repository; **[not tested]**, **[unverified]**, **[inference]** as written. Facts about the model files come from `model/LORA_CONFIG.json`, `model/reference_stats.json` and from reading the code in `src/amp_classifier/`.

## Summary

E1 scores a peptide of 8-50 amino acids by how much it resembles peptides that have at least one recorded MIC of 32 µM or lower in DBAASP. It combines two frozen components that both start from the ESM-C 600M protein language model, and reads them on a fixed reference ruler:

E1 = ( z(LoRA) + z(BMF) ) / 2, with z(v) = (v - mean) / (std + 1e-12)

The mean and the standard deviation (population, ddof = 0) of each component are constants stored in `model/reference_stats.json`. E1 is a relative score; it is not a probability.

## Intended use

- Coarse ranking of a list of candidate peptide sequences (8-50 aa, standard amino acids), so that sequences that clearly do not resemble DBAASP peptides with an active record are put at the back.
- Use of the ranking, not of an absolute cut-off (see the threshold remark below).

## Not intended use

- Predicting an MIC value, or the activity against one species or strain (for example *Klebsiella pneumoniae*): the labels do not distinguish species, strains or conditions.
- Judging haemolysis or toxicity.
- Treating E1 as a probability, or as evidence that a peptide is active in the laboratory.
- Peptides with non-standard residues, lower-case letters, or fewer than 8 or more than 50 residues: the program refuses them.
- Using the held-out test sequences to train, tune or set thresholds (see `DATA.md`).
- Claiming superiority over other predictors: no such comparison was done.

## Architecture

**Backbone.** ESM-C 600M (Hugging Face `biohub/ESMC-600M`), 36 transformer blocks, hidden size 1,152. It is loaded through `EsmcForMaskedLM` of the `esm` package in bf16 and is not trained further; the program runs it with bf16 autocast.

**LoRA component** (`LoRA_snapshot` column).
- Adapters of rank r = 8, alpha = 16, dropout 0.05, on the attention of all 36 blocks: on `out_proj` (wrapped with PEFT) and on the fused LayerNorm + QKV projection (`layernorm_qkv`; this layer is not a plain linear layer, so the code wraps it with its own LoRA module). The adapter tensors are float32.
- Head: one linear layer 1,152 to 1 on the mean over residues 1 to L of the last hidden states (start, end and padding tokens excluded). The head starts from zero.
- Training settings: AdamW, learning rate 3e-4 for the adapters and 1e-3 for the head, weight decay 0.01, batch size 32, 5 epochs, no early stopping and no choice among checkpoints. Loss: binary cross-entropy on the logit with `pos_weight` 0.159, the ratio of negatives to positives in the training data (the same for both seeds).
- Checkpoints: seeds 101 and 102, epochs 3, 4 and 5, six in all. The LoRA component of E1 is the logit averaged over the six (mean over the two seeds for each epoch, then over the epochs). A checkpoint file holds only the adapter matrices and the head, nothing of the backbone.

**BMF component** (`BMF` column).
- Features: the mean over residues of the output of ESM-C transformer block 3 (index 3 counting from 0, i.e. the fourth transformer block; 1,152 numbers; plain encoder, no adapters) joined with 428 hand-made features ("b3"): amino-acid composition (20), dipeptide composition (400), net charge at pH 7, GRAVY, isoelectric point, aromaticity (computed with Biopython), the Eisenberg hydrophobic moment at 100, 160 and 180 degrees per residue (3), and the sequence length. The amino-acid and dipeptide composition and the hydrophobic moments read the first 100 residues; net charge, GRAVY, isoelectric point, aromaticity and the length column use the whole sequence (valid inputs have at most 50 residues).
- Model: standardisation (StandardScaler), then logistic regression with C = 0.001 (max_iter 2000; the fit stopped after 34 iterations). The stored parameters are the scaler mean and scale, the coefficients and the intercept in `model/bmf/bmf_v1.npz`. The `BMF` column is the decision function (a logit), computed in the same float32 arithmetic as in training.

**Combination.** Each component is read on the reference ruler and the two z-values are averaged.

## Training data

Summary only; the tables are not part of this repository (see `DATA.md`).

- Source of the labels: DBAASP only (whole database downloaded on 2026-12-01 through its official interface, "direct MIC" records).
- The whole development data were used to train the final LoRA checkpoints and the BMF head. The held-out test set was not used for training or model selection (project records). E1 has not been evaluated on it.
- Label rule in one line: positive = at least one MIC of 32 µM or lower; negative = at least one MIC above 100 µM and none at 32 µM or lower; peptides in between are not used.

## Reference ruler

The ruler is the pair of means and standard deviations of the two raw components over a fixed reference batch: the 1,754 held-out test sequences (sequences only, no labels), scored by the final models. The values in `model/reference_stats.json`:

| Component | Mean | Std (population) |
|---|---|---|
| LoRA (mean logit of the six checkpoints) | 1.4802159210424535 | 2.217638259422987 |
| BMF (decision function) | 2.5315747140750644 | 1.6341122563731967 |

Scores of new sequences are on the scale of this reference batch. A retrained replicate scored on the same batch gave the same statistics (shift 0.0 in units of the locked standard deviation, ratio of standard deviations 1.0; recorded in the file).

Because the two standard deviations decide how much each component weighs in the average, the held-out sequences (without labels) influenced the weighting of the two components in E1, though not the model weights [inference]. A different reference batch would give a different E1 for the same peptide.

## Threshold remark

A threshold t* = -0.9550818800926208 (written -0.9551 elsewhere) was fixed during model selection on the within-fold z scale of the selection folds. Applying it to the frozen ruler is **not validated** (the file says so). Use the ranking.

## Files

The nine model files, their roles and their hashes are listed in `../model/README.md`. The ESM-C weights are not among them.

## Limits

See "Limitations" in the README, `VALIDATION.md` (what was and was not checked) and `ENVIRONMENT.md` (the one environment in which the code was run).
