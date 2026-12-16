#!/usr/bin/env bash
# R272 (Q2013): does upstream b13338's compute-buffer sharing (LLAMA_SHARE_COMPUTE_BUFFERS=1) apply to Flash-Next's v5
# preset on nine P106 cards? Two deep-lane loads, no warm-up: `pre`, the preset as it is, then `sh`, the preset plus
# the switch. Both add -lv 4, so that the server prints llama.cpp's own info lines (at the default -lv 3 it does not):
# "pipeline parallelism enabled" per context, each context's compute buffers per card, and the draft context's
# decision, "sharing the compute buffers of the parent context" or "the parent context uses other backends, not
# sharing its compute buffers". Each load answers depth 0 twice, N_PREDICT tokens at temperature 0; the card log
# and OUT/fit_<load>.txt give every card's MiB at the peak and after the load.
# Run from the repository's root on the operator's machine (only ssh and tar). Env: RIG (ssh alias of the rig), WORK
# (run folder on the rig), BIN (llama-server on the rig), MODEL (shard 1 on the rig), MODEL_DRAFT (the MTP draft on
# the rig), TEXT_LOCAL (the recorded agent text here, proxy.jsonl.bodies.gz); STEP=dry|start|wait|collect (OUT).
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r272}
export SSH=${SSH:-timeout 600 ssh}
L=bench/deep_lane/remote.sh
run() {
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  ARM_ARGS_pre='-lv 4' \
  ARM_ENV_sh=LLAMA_SHARE_COMPUTE_BUFFERS=1 ARM_ARGS_sh='-lv 4' \
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 WARM=0 DEPTHS=0 N_PREDICT=${N_PREDICT:-256} ARMS='pre sh' LOADS='pre1:pre sh1:sh' \
    LOAD_TIMEOUT_S=900 DRY=$1 bash $L start
}
case ${STEP:-start} in
dry) run 1 ;;
start) run 0 ;;
wait) SSH="timeout 1800 ssh" bash $L wait ;;
collect) OUT=${OUT:?} bash $L collect ;;
*) echo "usage: STEP=dry|start|wait|collect r272_load.sh"; exit 1 ;;
esac
