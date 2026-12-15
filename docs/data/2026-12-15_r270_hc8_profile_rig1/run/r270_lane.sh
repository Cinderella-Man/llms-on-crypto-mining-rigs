#!/usr/bin/env bash
# R270 (Q2006): where the 8-bit hyper-connection file (FN17's retype, rebuilt byte for byte by C1237: the
# hyper-connection projections BF16 -> Q8_0, the router F32 -> F16) loses its ~10 ms a decode step against the
# unmodified Swift GSQ-RCO Q2_0 on the v5 preset (R263), on one build (eee615cdb, the v5 preset's), through the deep
# lane (bench/deep_lane/remote.sh): one server a load, a prompt of depth 0, 256 tokens at temperature 0 twice a load.
# The two files alternate in one run through the lane's ARM_MODEL_<arm> (MODEL is the maker's file, HC8 the 8-bit one).
# Arms (the file; the profiler; the draft):
#   pu  maker's; none;  on      the step, unprofiled (the control)
#   hu  8-bit;   none;  on      the step, unprofiled
#   pg  maker's; group; on      every launch group timed, verify passes of 4 tokens (3 drafted)
#   hg  8-bit;   group; on
#   p1  maker's; group; off     every launch group timed, one-token passes
#   h1  8-bit;   group; off
# Loads: warm:pu pu1:pu hu1:hu pg:pg hg:hg p1:p1 h1:h1 hu2:hu pu2:pu (the two step arms around the profiled loads,
# in mirrored order). PAUSE=4 so each request's profile is a separate piece of the trace.
# Run from the root of a copy of this repository on the operator's machine, which runs only ssh and tar; the lane runs
# detached on the rig. Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (llama-server on the rig),
# MODEL (the maker's first shard on the rig), HC8 (the 8-bit file's first shard on the rig), MODEL_DRAFT (the MTP
# draft on the rig), TEXT_LOCAL (the recorded agent text here: the release check's proxy.jsonl.bodies.gz), OUT (here,
# for collect).
# STEP=dry|start|wait|status|collect|stop; dry prints every arm's server line and checks that each arm's line is pu's
# with only its own changes: the 8-bit file after -m, the profiler's words before the binary, and for the draft-off
# arms no draft flags.
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r270}
L=bench/deep_lane/remote.sh
O=$WORK/out
ARMS="pu hu pg hg p1 h1"
group() { echo "GGML_CUDA_PROFILE=$O/gp-$1.csv GGML_CUDA_PROFILE_MODE=group"; }
lane() {
  : "${BIN:?}" "${MODEL:?}" "${HC8:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  export ARM_MODEL_hu="$HC8" ARM_MODEL_hg="$HC8" ARM_MODEL_h1="$HC8"
  export ARM_ENV_pg="$(group pg)" ARM_ENV_hg="$(group hg)"
  export ARM_ENV_p1="$(group p1)" ARM_DRAFT_p1=off
  export ARM_ENV_h1="$(group h1)" ARM_DRAFT_h1=off
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 PAUSE=4 \
    DEPTHS=0 N_PREDICT=256 \
    ARMS="$ARMS" \
    LOADS="${LOADS:-warm:pu pu1:pu hu1:hu pg:pg hg:hg p1:p1 h1:h1 hu2:hu pu2:pu}" \
    bash $L start
}
line() { grep -A1 " arm $1:" <<< "$2" | tail -n 1 | sed 's/^[0-9:]* *//'; }
case ${STEP:-start} in
dry)
  out=$(DRY=1 lane 2>&1)
  echo "$out"
  grep -q 'DRY=1: nothing started' <<< "$out" || { echo "R270: the dry run failed"; exit 1; }
  p=$(line pu "$out")
  [ -n "$p" ] || { echo "R270: no line for pu"; exit 1; }
  [[ $p == *" -m $MODEL "* ]] || { echo "R270: pu does not run the maker's file"; exit 1; }
  ph=${p/ -m $MODEL / -m $HC8 }
  for a in hu pg hg; do
    case $a in
      hu) want=$ph add="the 8-bit file" ;;
      pg) want=${p/ $BIN / $(group pg) $BIN } add="$(group pg)" ;;
      hg) want=${ph/ $BIN / $(group hg) $BIN } add="the 8-bit file and $(group hg)" ;;
    esac
    [ "$want" = "$(line $a "$out")" ] && echo "R270: $a is pu with $add" \
      || { echo "R270: $a differs from pu in more than $add"; exit 1; }
  done
  for a in p1 h1; do
    l=$(line $a "$out")
    m=$MODEL; [ $a = h1 ] && m=$HC8
    [[ $l == *" $BIN -m $m "* ]] && [[ $l == *"$(group $a) "* ]] && [[ $l != *" -md "* ]] && [[ $l != *"--spec-"* ]] \
      && echo "R270: $a runs $(basename "$m") profiled without the draft" \
      || { echo "R270: $a: wrong file, no profiler, or still the draft"; exit 1; }
  done
  ;;
start) lane ;;
wait) bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "usage: STEP=dry|start|wait|status|collect|stop r270_lane.sh"; exit 1 ;;
esac
