#!/usr/bin/env bash
# R275 (Q2016): does upstream b13338's fused delta-net prologue (GGML_CUDA_GDN_PROLOGUE=1, llama.cpp #33868 and #34076)
# change Flash-Next's replies or memory on nine P106 cards? One deep-lane load an arm, no warm-up, each with -lv 4 so
# that the server prints llama.cpp's own info lines (among them n_rs_seq and rs_replay, which decide whether the
# prologue can run: it needs the delta-net op with one state snapshot, or upstream's replay rollback). Arms, each the
# v5 preset (release/flash-next-v5/settings.env) with these words added after its own (the later value of a name wins):
#   ref    nothing
#   pro    GGML_CUDA_GDN_PROLOGUE=1
#   pro0   GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1   (upstream's gates in place of the fork's gates block)
#   rp     LLAMA_RS_REPLAY=1                             (upstream's replay rollback, the control for rpro)
#   rpro   LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_PROLOGUE=1    (the replay form, where the prologue's pattern can match)
# Each load answers depth 0 twice, N_PREDICT tokens at temperature 0; the card log and OUT/fit_<load>.txt give every
# card's MiB at the peak and after the load. R273's r273_load.sh (docs/data/2026-12-16_r273_fast_host_input_rig2/run/)
# with this run's arms.
# Run from the repository's root on the operator's machine (only ssh and tar). Env: RIG (ssh alias of the rig), WORK
# (run folder on the rig), BIN (llama-server on the rig), MODEL (shard 1 on the rig), MODEL_DRAFT (the MTP draft on
# the rig), TEXT_LOCAL (the recorded agent text here, proxy.jsonl.bodies.gz); STEP=dry|start|wait|collect (OUT).
# dry also checks that each arm's line is ref's with only its own words added before the binary.
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r275}
export SSH=${SSH:-timeout 600 ssh}
L=bench/deep_lane/remote.sh
ARMS="ref pro pro0 rp rpro"
add_for() {
  case $1 in
    ref) echo "" ;;
    pro) echo "GGML_CUDA_GDN_PROLOGUE=1" ;;
    pro0) echo "GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1" ;;
    rp) echo "LLAMA_RS_REPLAY=1" ;;
    rpro) echo "LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_PROLOGUE=1" ;;
  esac
}
run() {
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  for a in $ARMS; do
    e=$(add_for "$a")
    [ -n "$e" ] && export "ARM_ENV_$a=$e"
    export "ARM_ARGS_$a=-lv 4"
  done
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 WARM=0 DEPTHS=0 N_PREDICT=${N_PREDICT:-256} ARMS="$ARMS" \
    LOADS="${LOADS:-ref1:ref pro1:pro pro01:pro0 rp1:rp rpro1:rpro}" \
    LOAD_TIMEOUT_S=900 DRY=$1 bash $L start
}
line() { grep -A1 " arm $1:" <<< "$2" | tail -n 1 | sed 's/^[0-9:]* *//'; }
case ${STEP:-start} in
dry)
  out=$(run 1 2>&1)
  echo "$out"
  grep -q 'DRY=1: nothing started' <<< "$out" || { echo "R275: the dry run failed"; exit 1; }
  p=$(line ref "$out")
  [ -n "$p" ] || { echo "R275: no line for ref"; exit 1; }
  for a in pro pro0 rp rpro; do
    add=$(add_for $a)
    want=${p/ $BIN / $add $BIN }
    [ "$want" = "$(line $a "$out")" ] && echo "R275: $a is ref plus $add" \
      || { echo "R275: $a differs from ref in more than $add"; exit 1; }
  done
  ;;
start) run 0 ;;
wait) SSH="timeout 3600 ssh" bash $L wait ;;
collect) OUT=${OUT:?} bash $L collect ;;
*) echo "usage: STEP=dry|start|wait|collect r275_load.sh"; exit 1 ;;
esac
