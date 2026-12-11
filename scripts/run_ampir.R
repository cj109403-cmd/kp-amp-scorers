# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Wrapper that scores a FASTA file with the R package ampir (mature-peptide and precursor models).
# Inputs  : Rscript run_ampir.R in.fasta out.tsv; the R package ampir must be installed.
# Outputs : TSV with id, sequence, length, ampir_prob_mature, ampir_prob_precursor, note.
# Runs from this pack alone: no (needs R + ampir)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 64a01d63b747de65
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
# ampir (Legana/ampir, CRAN; GPL >= 2) wrapper.  Only used if Rscript and the package ampir are ALREADY installed on this machine (nothing is installed for it).
# Usage: Rscript run_ampir.R in.fasta out.tsv   -> columns id, sequence, length, ampir_prob_mature, ampir_prob_precursor, note
suppressMessages(library(ampir))
args <- commandArgs(trailingOnly = TRUE)
faa <- read_faa(args[1])
names(faa)[1] <- "seq_name"
res_m <- predict_amps(faa, min_len = 5, model = "mature")
res_p <- predict_amps(faa, min_len = 5, model = "precursor")
out <- data.frame(id = res_m$seq_name, sequence = res_m$seq_aa, length = nchar(res_m$seq_aa), ampir_prob_mature = res_m$prob_AMP,
                  ampir_prob_precursor = res_p$prob_AMP[match(res_m$seq_name, res_p$seq_name)], note = "")
write.table(out, args[2], sep = "\t", quote = FALSE, row.names = FALSE)
