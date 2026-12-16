#!/usr/bin/env bash
# R280 (Q2029): Flash-Next's decode and four-token verify step on nine P106 cards with upstream's replay rollback
# (LLAMA_RS_REPLAY=1: one delta-net state a sequence plus the last micro-batch's inputs, replayed after a rollback)
# against the v5 preset as it is (eleven changes, the floor kernel and the gates block among them), on
# pascal-p106-v5 9db04e32e (upstream b13338 merged), through the deep lane (bench/deep_lane/remote.sh): one server a
# load, prompts of exactly DEPTHS tokens cut from recorded agent text, 256 tokens at temperature 0 twice per depth.
# R273's lane (docs/data/2026-12-16_r273_fast_host_input_rig2/run/r273_lane.sh, itself R271's lane a) with this run's
# two arms:
#   ref   the preset (release/flash-next-v5/settings.env) as it is
#   rp    the preset with LLAMA_RS_REPLAY=1
# The word is added after the preset's own (deep_lane.sh's ENVS, run through env). DEPTHS 0 16384; loads
# warm:ref ref1 rp1 rp2 ref2 (warm loads the model's pages into the page cache and is not compared).
# LOADS and DEPTHS override.
# Run from the repository's root on the operator's machine, which runs only ssh and tar; the lane runs detached on the
# rig. Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (the engine's llama-server on the rig),
# MODEL (Swift Q2_0's first shard on the rig), MODEL_DRAFT (the MTP draft on the rig), TEXT_LOCAL (the recorded agent
# text here: the release check's proxy.jsonl.bodies.gz), OUT (here, for collect), SSH (default "timeout 600 ssh";
# wait uses "timeout 10800 ssh").
# STEP=dry|start|wait|status|collect|stop; dry prints every arm's server line and checks that rp's line is ref's
# with only its own word added before the binary.
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r280}
export SSH=${SSH:-timeout 600 ssh}
L=bench/deep_lane/remote.sh
ARMS="ref rp"
RP="LLAMA_RS_REPLAY=1"
lane() {
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  export "ARM_ENV_rp=$RP"
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 PAUSE=0 KEEP_REPLY=1 \
    DEPTHS="${DEPTHS:-0 16384}" N_PREDICT=256 \
    ARMS="$ARMS" \
    LOADS="${LOADS:-warm:ref ref1:ref rp1:rp rp2:rp ref2:ref}" \
    bash $L start
}
line() { grep -A1 " arm $1:" <<< "$2" | tail -n 1 | sed 's/^[0-9:]* *//'; }
case ${STEP:-start} in
dry)
  out=$(DRY=1 lane 2>&1)
  echo "$out"
  grep -q 'DRY=1: nothing started' <<< "$out" || { echo "R280: the dry run failed"; exit 1; }
  p=$(line ref "$out")
  [ -n "$p" ] || { echo "R280: no line for ref"; exit 1; }
  want=${p/ $BIN / $RP $BIN }
  [ "$want" = "$(line rp "$out")" ] && echo "R280: rp is ref plus $RP" \
    || { echo "R280: rp differs from ref in more than $RP"; exit 1; }
  ;;
start) lane ;;
wait) SSH="timeout 10800 ssh" bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "usage: STEP=dry|start|wait|status|collect|stop r280_lane.sh"; exit 1 ;;
esac
