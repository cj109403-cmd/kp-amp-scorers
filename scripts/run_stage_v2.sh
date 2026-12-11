#!/bin/bash
# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Stage runner used on the evaluation machine: 0 preflight (files, hashes, frozen preregistration), 2 negative windows, 3 scoring inputs, 4 scoring with all models. Stops at the first problem and writes out/STOP_<stage>.txt.
# Inputs  : environment variables PYE PYA TF1 RS ESMC (python / Rscript of the four environments, ESM-C snapshot folder), optional IVV_BASE KP E1P V1; see scripts/env.example.sh.
# Outputs : logs/ and out/ files of the stage.
# Runs from this pack alone: no (needs four conda environments, a GPU, the external data; stage 0 also needs the earlier evaluation's runner copies in $V1)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = ee2a1b130638b031
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
# indep_val_v2 stage runner.  Usage (inside WSL):  bash scripts/run_stage_v2.sh <0|2|3|4>
#   0 preflight (files, hashes, freeze check)   2 negative windows (long: loads all reference libraries)   3 scoring inputs   4 scoring (all models) + peers status
# Every stage stops at the first problem and writes out/STOP_<stage>.txt.  Nothing is bypassed or repaired automatically.
set -u
B="${IVV_BASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # the pack folder
KPD="${KP:-$B/external}"                          # root of the external inputs that are NOT shipped (docs/HOW_TO_GET_DATA.md)
E1P="${E1P:-$KPD/e1_pack}"                        # the E1 package folder (weights, training table, score_e1.py)
PYE="${PYE:?set PYE = python of the amp-esmc env (see scripts/env.example.sh)}"
PYA="${PYA:?set PYA = python of the apex_env env}"
TF1="${TF1:?set TF1 = python of the tf1_amp env}"
RS="${RS:?set RS = Rscript of the ampir_r env}"
ESMC="${ESMC:?set ESMC = folder of the ESM-C 600M snapshot}"
V1="${V1:-$KPD/indep_val_v1}"   # earlier evaluation (only for the runner byte-comparison in stage 0)
stage=${1:-}
mkdir -p $B/logs $B/out
stop() { echo "[$(date -u +%FT%TZ)] STOP (stage $stage): $*" | tee -a $B/logs/stage${stage}_console.log; echo "$*" > $B/out/STOP_${stage}.txt; exit 1; }
rm -f $B/out/STOP_${stage}.txt
cd $B || stop "cannot cd to $B"
case "$stage" in
0)
  exec > >(tee $B/logs/stage0_console.log) 2>&1
  echo "== preflight $(date -u +%FT%TZ) on $(uname -n)"
  for p in "$PYE" "$PYA" "$TF1" "$RS" "$ESMC" "$E1P/code/score_e1.py" "$KPD/ref_sequences.txt" "$KPD/data_raw/uniprot/20261201/uniprot_neg_reviewed.tsv" \
           "$KPD/data_raw/ampsphere/20261201/AMPSphere_v.2022-03.faa.gz" $B/out/pos/pos_table.tsv $B/out/neg/hard_public_H2.tsv; do
    [ -e "$p" ] && echo "ok   $p" || stop "missing: $p"
  done
  $PYE -I -c "import numpy, scipy, pandas, edlib, torch; print('amp-esmc: numpy', numpy.__version__, 'pandas', pandas.__version__, 'edlib', getattr(edlib,'__version__','n/a'), 'torch', torch.__version__, 'cuda', torch.cuda.is_available())" || stop "amp-esmc environment cannot import numpy/scipy/pandas/edlib/torch"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv 2>&1 | head -3; echo "CPUs: $(nproc), memory: $(free -g | awk '/Mem:/{print $2" GiB"}')"; df -h /tmp /mnt/d | cat
  for f in scripts/*.py scripts/*.sh scripts/*.R PREREG_indepval_v2.md; do case "$(basename $f)" in run_ampeppy.py) continue;; esac; if grep -qP '\r' "$f"; then stop "CR characters found in $f"; fi; done; echo "no CR in our files (run_ampeppy.py is a byte copy of the earlier evaluation's file, CRLF, ran fine)"
  echo "== scripts byte-identical to the earlier evaluation's runners"
  for f in run_apex.py run_ampeppy.py run_macrel.py onnx_tree_eval.py run_amplify.py run_ampscanner.py run_ampir.R ampir_validate.py; do cmp scripts/$f $V1/scripts/$f && echo "same $f" || stop "$f differs from the earlier evaluation's copy"; done
  echo "== script manifest + data manifest"
  ( cd scripts && sha256sum -c SCRIPT_SHA256SUMS.txt ) || stop "a script differs from the shipped manifest"
  sha256sum -c INPUT_SHA256SUMS_v2.txt || stop "a prepared data file differs from the frozen manifest"
  $PYE -I -B -c "
import sys; sys.path.insert(0, 'scripts'); import config as C
for k in C.INPUTS:
    p = C.check_input(k); print('hash ok', k, p)
" || stop "a registered input file is missing or has another hash"
  [ -e PREREG_indepval_v2.sha256 ] || stop "PREREG_indepval_v2.sha256 missing: the preregistration was not frozen"
  sha256sum -c PREREG_indepval_v2.sha256 || stop "PREREG changed after it was frozen"
  echo "frozen at $(cat logs/prereg_frozen_utc.txt)"
  ls out/scores/*_all.tsv >/dev/null 2>&1 && stop "a score file already exists before stage 4" || echo "no score file exists yet (checked)"
  echo "== preflight passed"
  ;;
2)
  exec > >(tee $B/logs/stage2_console.log) 2>&1
  [ -s out/pos/pos_table.tsv ] || stop "missing out/pos/pos_table.tsv"
  sha256sum -c PREREG_indepval_v2.sha256 >/dev/null || stop "run stage 0 first (PREREG not frozen / changed)"
  $PYE -I -B scripts/s2_negatives_v2.py; rc=$?
  [ $rc -eq 0 ] || stop "s2_negatives_v2 exit $rc (2 = a check failed; 4 = the pool cannot supply the windows; 5 = charge match failed)"
  ;;
3)
  exec > >(tee $B/logs/stage3_console.log) 2>&1
  [ -s out/neg/neg_eval_easy.tsv ] || stop "run stage 2 first"
  $PYE -I -B scripts/s3_inputs_v2.py || stop "s3_inputs_v2 failed"
  ;;
4)
  exec > >(tee $B/logs/stage4_console.log) 2>&1
  [ -s out/scores/inputs/all.fasta ] || stop "run stage 3 first"
  bash scripts/s4_score_v2.sh || stop "s4_score_v2 failed; see out/STOP_s4.txt and logs/s4_score.log"
  ;;
*) echo "usage: run_stage_v2.sh <0|2|3|4>"; exit 2 ;;
esac
