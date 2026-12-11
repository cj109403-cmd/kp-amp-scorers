# Data

A short description of the data behind E1. The data tables are **not part of this repository** and are not needed to run the scorer.

Evidence labels: **project records** = stated in project documents, not recomputed for this repository; **[unverified]** and **[inference]** as written.

## Source and labels

All labels come from one database, DBAASP: the whole database, downloaded on 2026-12-01 through its official interface, using its "direct MIC" records. The terms of use and redistribution of DBAASP have not been checked [unverified].

The rules for the label (project records):

- Only unmodified L-form peptides, or peptides with terminal modifications only (amidation, acetylation); the 20 standard amino acids; length 8-50 residues.
- Positive: at least one DBAASP record with a MIC of 32 µM or lower.
- Negative: at least one record with a MIC above 100 µM and no record at 32 µM or lower.
- Peptides between these two are not used.
- Species, strain and culture conditions are ignored. A "negative" therefore means that the database holds no active record for the peptide; it does not mean that the peptide is inactive. The tables have no species column, so which peptides relate to a given species cannot be read from them.

Because all the data come from one database, readings inside it may be optimistic [inference].

## Development and held-out sets

The sequences were divided into a development set, used for training and model selection, and a held-out test set, by groups of similar sequences. The sequences of the held-out set (without labels) also form the reference batch on which the scale of E1 is fixed (1,754 sequences; see `MODEL.md`). They should not be used to train E1, to tune it or to set thresholds.

## Caution

Some held-out test sequences have close relatives in the development data, by design of the split, so any number on that set has to be read with that in mind. E1 has not been evaluated on the held-out test set; no held-out result is reported here.
