#!/bin/bash
# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Stage 4 body: hash-checks a fresh copy of the E1 package (without its test-sequence file), validates the public runners, then scores every sequence with E1, APEX, amPEPpy, Macrel, AMPlify, AMP Scanner v2 and ampir.
# Inputs  : out/scores/inputs/*.fasta, the E1 package folder ($E1P), the four environments and the ESM-C snapshot (see scripts/env.example.sh).
# Outputs : out/scores/<model>_all.tsv, out/scores/timing.tsv, out/peers_status.tsv, logs/s4_score.log.
# Runs from this pack alone: no (GPU + external packages)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 627594cf9235f538
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
# indep_val_v2 stage 4: scoring.  Adapted from indep_val_v1 s4_score.sh (same commands, same environments).  Removed: #2, the anchor replay (the in-situ anchor against the earlier
# scores of the 175 batch-1 sequences is done in the analysis step), the GPU sampler.  Added: ampir (env ampir_r).  Models: E1, APEX, amPEPpy, Macrel, AMPlify, AMP Scanner v2, ampir.
# Run (WSL):  bash scripts/s4_score_v2.sh
set -u
B="${IVV_BASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # the pack folder
KPD="${KP:-$B/external}"                          # root of the external inputs that are NOT shipped (docs/HOW_TO_GET_DATA.md)
E1P="${E1P:-$KPD/e1_pack}"                        # the E1 package folder (weights, training table, score_e1.py)
S=$B/out/scores
PYE="${PYE:?set PYE = python of the amp-esmc env (see scripts/env.example.sh)}"
PYA="${PYA:?set PYA = python of the apex_env env}"
TF1="${TF1:?set TF1 = python of the tf1_amp env}"
RS="${RS:?set RS = Rscript of the ampir_r env}"
ESMC="${ESMC:?set ESMC = folder of the ESM-C 600M snapshot}"
W=/tmp/ivv2; AMP=$W/amp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 IVV_STAGE=s4
LOG=$B/logs/s4_score.log
mkdir -p $S/stderr
stamp() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die() { stamp "STOP: $*"; echo "$*" > $B/out/STOP_s4.txt; exit 1; }
: > $LOG; rm -f $B/out/STOP_s4.txt
for f in $S/inputs/*; do grep -q $'\r' "$f" && die "CR character in input $f"; done
NSEQ=$(grep -c '^>' $S/inputs/all.fasta)
stamp "start; sequences $NSEQ (all.fasta sha256 $(sha256sum $S/inputs/all.fasta | cut -d' ' -f1))"
printf "name\tn_rows\twall_s\trows_per_s\tstart_local\tend_local\n" > $S/timing.tsv
# ---- A. fresh copy of the E1 pack (WITHOUT data/test_seq.tsv) + hash check
rm -rf $W; mkdir -p $W
rsync -a --exclude 'data/test_seq.tsv' "$E1P/" "$AMP/" || die "rsync 01 failed"
[ -e "$AMP/data/test_seq.tsv" ] && die "test_seq.tsv present in the 01 copy"
checkhash() { ( cd $AMP && grep -v 'test_seq' SHA256SUMS.txt | sha256sum -c - 2>&1 | awk '{c[$NF]++} END{for(k in c) print "amp '$1' sha256sum -c (test_seq lines excluded):", k, c[k]}' ) | tee -a $LOG; }
checkhash pre; grep -q "FAILED" $LOG && die "pack copy hash check failed (T1)"
grep -q "amp pre sha256sum -c (test_seq lines excluded): OK 24" $LOG || die "amp copy: not OK 24 (T1)"
run() {  # name, nrows, stderr-dir, cmd...   (a failure stops the stage)
  local name=$1; local n=$2; local sd=$3; shift 3
  local t0=$(date +%s.%N); local l0=$(date +"%Y/%m/%d %H:%M:%S.%3N")
  stamp "RUN $name"
  "$@" > $sd/$name.out 2> $sd/$name.err; local rc=$?
  local t1=$(date +%s.%N); local l1=$(date +"%Y/%m/%d %H:%M:%S.%3N")
  local w=$(python3 -c "print(round($t1-$t0,1))")
  stamp "DONE $name rc=$rc wall=${w}s"
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "$n" "$w" "$(python3 -c "print(round($n/max($w,0.1),1))")" "$l0" "$l1" >> $S/timing.tsv
  [ $rc -eq 0 ] || { tail -5 $sd/$name.err | tee -a $LOG; die "$name exit $rc (T2)"; }
}
# ---- B. pre-run validation of the public runners (T6): APEX, amPEPpy, Macrel stop the stage; AMPlify / AMP Scanner / ampir are recorded and left out when they fail
stamp "validate APEX runner"; $PYA -I $B/scripts/run_apex.py --validate 100 > $S/stderr/apex_validate.out 2> $S/stderr/apex_validate.err; tee -a $LOG < $S/stderr/apex_validate.out
python3 - <<PYEOF || die "APEX pre-run validation numbers off (T6)"
import re
t = open("$S/stderr/apex_validate.out").read(); m = re.search(r"VALIDATE mean: .*spearman=([\d.]+)", t); assert float(m.group(1)) > 0.9999
PYEOF
stamp "validate amPEPpy"; $PYE -I $B/scripts/run_ampeppy.py --selfcheck > $S/stderr/ampeppy_selfcheck.out 2> $S/stderr/ampeppy_selfcheck.err; tee -a $LOG < $S/stderr/ampeppy_selfcheck.out
grep -q "max_abs_diff=0 " $S/stderr/ampeppy_selfcheck.out || die "amPEPpy OOB reproduction not exact (T6)"
stamp "validate Macrel runner"; $PYE -I $B/scripts/run_macrel.py --validate > $S/stderr/macrel_validate.out 2> $S/stderr/macrel_validate.err; tee -a $LOG < $S/stderr/macrel_validate.out
grep -q "ORIENT w0_is_NAMP: exact match to 3 decimals in 897/897" $S/stderr/macrel_validate.out || die "Macrel validation failed (T6)"
printf "model\tstatus\treason\n" > $B/out/peers_status.tsv
OKAMP=0; OKSC=0; OKIR=0
if [ -x $TF1 ]; then
  $TF1 $B/scripts/run_amplify.py --validate > $S/stderr/amplify_validate.out 2> $S/stderr/amplify_validate.err; rc=$?; tee -a $LOG < $S/stderr/amplify_validate.out
  if [ $rc -eq 0 ]; then OKAMP=1; printf "AMPlify\tOK\tvalidated\n" >> $B/out/peers_status.tsv; else printf "AMPlify\tFAILED\tvalidation rc=$rc\n" >> $B/out/peers_status.tsv; stamp "AMPlify validation failed: model left out (T6)"; fi
  $TF1 $B/scripts/run_ampscanner.py --validate > $S/stderr/ampscanner_validate.out 2> $S/stderr/ampscanner_validate.err; rc=$?; tee -a $LOG < $S/stderr/ampscanner_validate.out
  if [ $rc -eq 0 ]; then OKSC=1; printf "AMPScannerV2\tOK\tvalidated\n" >> $B/out/peers_status.tsv; else printf "AMPScannerV2\tFAILED\tvalidation rc=$rc\n" >> $B/out/peers_status.tsv; stamp "AMP Scanner validation failed: model left out (T6)"; fi
else printf "AMPlify\tNOT_RUN\ttf1_amp env missing\nAMPScannerV2\tNOT_RUN\ttf1_amp env missing\n" >> $B/out/peers_status.tsv; stamp "tf1_amp env missing"; fi
if [ -x $RS ]; then
  V=$S/stderr/ampir_validate.fasta
  $PYE -I $B/scripts/ampir_validate.py make $V && $RS $B/scripts/run_ampir.R $V $S/stderr/ampir_validate.tsv > $S/stderr/ampir_validate.out 2> $S/stderr/ampir_validate.err; rc=$?
  if [ $rc -eq 0 ]; then $PYE -I $B/scripts/ampir_validate.py auc $S/stderr/ampir_validate.tsv | tee -a $LOG; rc=${PIPESTATUS[0]}; fi
  if [ $rc -eq 0 ]; then OKIR=1; printf "ampir\tOK\tvalidated (sanity)\n" >> $B/out/peers_status.tsv; else printf "ampir\tFAILED\tvalidation rc=$rc\n" >> $B/out/peers_status.tsv; stamp "ampir validation failed: model left out"; fi
else printf "ampir\tNOT_RUN\tampir_r env missing\n" >> $B/out/peers_status.tsv; stamp "ampir_r env missing"; fi
# ---- D. score every sequence of out/scores/inputs
run apex $NSEQ $S/stderr $PYA -I $B/scripts/run_apex.py --input $S/inputs/all.fasta --out $S/apex_all.tsv
run ampeppy $NSEQ $S/stderr $PYE -I $B/scripts/run_ampeppy.py --input $S/inputs/all.fasta --out $S/ampeppy_all.tsv
run macrel $NSEQ $S/stderr $PYE -I $B/scripts/run_macrel.py --input $S/inputs/all.fasta --out $S/macrel_all.tsv
( cd $AMP && run e1_all $NSEQ $S/stderr $PYE -B code/score_e1.py --input $S/inputs/e1_input.fasta --model-dir model --esmc-dir $ESMC --out $S/e1_all.tsv ) || exit 1
[ $OKAMP -eq 1 ] && run amplify $NSEQ $S/stderr $TF1 $B/scripts/run_amplify.py --input $S/inputs/all.fasta --out $S/amplify_all.tsv
[ $OKSC -eq 1 ] && run ampscanner $NSEQ $S/stderr $TF1 $B/scripts/run_ampscanner.py --input $S/inputs/all.fasta --out $S/ampscanner_all.tsv
[ $OKIR -eq 1 ] && run ampir $NSEQ $S/stderr $RS $B/scripts/run_ampir.R $S/inputs/all.fasta $S/ampir_all.tsv
# ---- E. row counts (T3) and post hash check
for f in apex_all ampeppy_all macrel_all e1_all; do n=$(tail -n +2 $S/$f.tsv | wc -l); [ "$n" -eq "$NSEQ" ] || die "$f has $n rows, expected $NSEQ (T3)"; done
[ $OKAMP -eq 1 ] && { n=$(tail -n +2 $S/amplify_all.tsv | wc -l); [ "$n" -eq "$NSEQ" ] || die "amplify_all rows $n != $NSEQ (T3)"; }
[ $OKSC -eq 1 ] && { n=$(tail -n +2 $S/ampscanner_all.tsv | wc -l); [ "$n" -eq "$NSEQ" ] || die "ampscanner_all rows $n != $NSEQ (T3)"; }
[ $OKIR -eq 1 ] && { n=$(tail -n +2 $S/ampir_all.tsv | wc -l); [ "$n" -eq "$NSEQ" ] || die "ampir_all rows $n != $NSEQ (T3)"; }
stamp "row counts OK"
checkhash post; grep -q "FAILED" $LOG && die "pack copy changed during the run (T1)"
grep -q "amp post sha256sum -c (test_seq lines excluded): OK 24" $LOG || die "amp copy after the run: not OK 24 (T1)"
stamp "stage 4 finished"; sha256sum $S/*.tsv | tee -a $LOG
