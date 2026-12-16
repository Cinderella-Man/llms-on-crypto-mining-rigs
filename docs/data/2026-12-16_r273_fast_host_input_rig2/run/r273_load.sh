#!/usr/bin/env bash
# R273 (Q2014): does upstream b13338's asynchronous host-input copy (GGML_SCHED_FAST_HOST_INPUT=1) change Flash-Next's
# replies or memory on nine P106 cards? Two deep-lane loads, no warm-up: `pre`, the v5 preset as it is, then `fast`,
# the preset plus the switch. Both add -lv 4, so that the server prints llama.cpp's own info lines (at the default -lv 3
# it does not): each context's pipeline parallelism and scheduler copies, and the MTP draft's per-size schedulers with
# their input copies ("scheduler for N-token batches ..., M input copies"). The switch acts only in a scheduler with
# one input copy (ggml_backend_sched_copy_input in ggml/src/ggml-backend.cpp); no log line says when it is used. Each
# load answers depth 0 twice, N_PREDICT tokens at temperature 0; the card log and OUT/fit_<load>.txt give every card's
# MiB at the peak and after the load. R272's r272_load.sh with this run's arms.
# Run from the repository's root on the operator's machine (only ssh and tar). Env: RIG (ssh alias of the rig), WORK
# (run folder on the rig), BIN (llama-server on the rig), MODEL (shard 1 on the rig), MODEL_DRAFT (the MTP draft on
# the rig), TEXT_LOCAL (the recorded agent text here, proxy.jsonl.bodies.gz); STEP=dry|start|wait|collect (OUT).
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r273}
export SSH=${SSH:-timeout 600 ssh}
L=bench/deep_lane/remote.sh
run() {
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  ARM_ARGS_pre='-lv 4' \
  ARM_ENV_fast=GGML_SCHED_FAST_HOST_INPUT=1 ARM_ARGS_fast='-lv 4' \
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 WARM=0 DEPTHS=0 N_PREDICT=${N_PREDICT:-256} ARMS='pre fast' LOADS='pre1:pre fast1:fast' \
    LOAD_TIMEOUT_S=900 DRY=$1 bash $L start
}
case ${STEP:-start} in
dry) run 1 ;;
start) run 0 ;;
wait) SSH="timeout 1800 ssh" bash $L wait ;;
collect) OUT=${OUT:?} bash $L collect ;;
*) echo "usage: STEP=dry|start|wait|collect r273_load.sh"; exit 1 ;;
esac
