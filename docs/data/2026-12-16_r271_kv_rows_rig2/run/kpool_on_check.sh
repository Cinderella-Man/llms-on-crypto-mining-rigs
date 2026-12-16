#!/usr/bin/env bash
# R271 (Q2012): one deep-lane load of Flash-Next's v5 preset as it is (the k-pool device tables on) with
# LLAMA_KV_ROWS=1 added, upstream b13338's default in the fork's switch: does the server start, or does the QSA graph's
# assert (the row lists without the device tables) stop it while the fused-op probe builds its graph? Depth 0, 32
# tokens, no warm-up. Run from the repository's root on the operator's machine (only ssh and tar); env as r271_lane.sh:
# RIG, WORK, BIN, MODEL, MODEL_DRAFT, TEXT_LOCAL; STEP=start|wait|collect (OUT).
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r271k}
export SSH=${SSH:-timeout 600 ssh}
L=bench/deep_lane/remote.sh
case ${STEP:-start} in
start)
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  ARM_ENV_rk=LLAMA_KV_ROWS=1 \
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 WARM=0 DEPTHS=0 N_PREDICT=32 ARMS=rk LOADS=rk1:rk LOAD_TIMEOUT_S=900 \
    bash $L start
  ;;
wait) SSH="timeout 1800 ssh" bash $L wait ;;
collect) OUT=${OUT:?} bash $L collect ;;
*) echo "usage: STEP=start|wait|collect kpool_on_check.sh"; exit 1 ;;
esac
