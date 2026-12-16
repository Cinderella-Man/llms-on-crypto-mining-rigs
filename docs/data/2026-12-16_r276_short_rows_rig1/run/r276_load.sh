#!/usr/bin/env bash
# R276 (Q2019): does upstream b13338's one-thread-per-row soft_max and sum_rows for rows of at most 8 values
# (GGML_CUDA_SHORT_ROWS=1, #33187) change Flash-Next's replies or memory on nine P106 cards? Two deep-lane loads, no
# warm-up: `ref1`, the v5 preset as it is, then `short1`, the preset plus the switch. Both add -lv 4, so that the
# server prints llama.cpp's own info lines, among them the fork's switches as read ("switches: N set"). Each load
# answers depth 0 twice, N_PREDICT tokens at temperature 0; the card log and OUT/fit_<load>.txt give every card's MiB
# at the peak and after the load. R273's r273_load.sh (docs/data/2026-12-16_r273_fast_host_input_rig2/run/) with this
# run's arms.
# Run from the repository's root on the operator's machine (only ssh and tar). Env: RIG (ssh alias of the rig), WORK
# (run folder on the rig), BIN (llama-server on the rig), MODEL (shard 1 on the rig), MODEL_DRAFT (the MTP draft on
# the rig), TEXT_LOCAL (the recorded agent text here, proxy.jsonl.bodies.gz); STEP=dry|start|wait|collect (OUT).
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r276}
export SSH=${SSH:-timeout 600 ssh}
L=bench/deep_lane/remote.sh
run() {
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  ARM_ARGS_ref='-lv 4' \
  ARM_ENV_short=GGML_CUDA_SHORT_ROWS=1 ARM_ARGS_short='-lv 4' \
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 WARM=0 DEPTHS=0 N_PREDICT=${N_PREDICT:-256} ARMS='ref short' LOADS='ref1:ref short1:short' \
    LOAD_TIMEOUT_S=900 DRY=$1 bash $L start
}
case ${STEP:-start} in
dry) run 1 ;;
start) run 0 ;;
wait) SSH="timeout 1800 ssh" bash $L wait ;;
collect) OUT=${OUT:?} bash $L collect ;;
*) echo "usage: STEP=dry|start|wait|collect r276_load.sh"; exit 1 ;;
esac
