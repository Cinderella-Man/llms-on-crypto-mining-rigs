#!/usr/bin/env bash
# R264 (Q1988): the decode step of Flash-Next's v5 preset at depth 0 with C21's fused hyper-connection read
# (GGML_CUDA_HC_FUSED=1) against unset, on one build (pascal-p106-v5-hc-fused, d9493e574), through the deep lane
# (bench/deep_lane/remote.sh): one server a load, a prompt of depth 0, 256 tokens at temperature 0 twice a load.
# Arms (the switch's value; the profiler; the draft):
#   pu  unset; none; on          the step, unprofiled (the control)
#   fu  1;     none; on          the step, unprofiled
#   pg  unset; group; on         every launch group timed, verify passes of 4 tokens (3 drafted)
#   fg  1;     group; on
#   fr  1 with GGML_CUDA_HC_FUSED_RW=2; group; on   kernel 1 at 2 rows a warp (21 blocks) instead of 4 (11 blocks)
#   p1  unset; group; off        every launch group timed, one-token passes
#   f1  1;     group; off
# Loads: warm:pu pu1:pu fu1:fu pg:pg fg:fg fr:fr p1:p1 f1:f1 fu2:fu pu2:pu (the two step arms alternated around the
# profiled loads). PAUSE=4 so each request's profile is a separate piece of the trace.
# Run from the root of a copy of this repository on the operator's machine, which runs only ssh and tar; the lane runs
# detached on the rig. Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (llama-server on the rig),
# MODEL (the first shard on the rig), MODEL_DRAFT (the MTP draft on the rig), TEXT_LOCAL (the recorded agent text
# here: the release check's proxy.jsonl.bodies.gz), OUT (here, for collect).
# STEP=dry|start|wait|status|collect|stop; dry prints every arm's server line and checks that each arm's line is pu's
# with its own words added before the binary (and fewer flags for the draft-off arms).
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r264}
L=bench/deep_lane/remote.sh
O=$WORK/out
ARMS="pu fu pg fg fr p1 f1"
ON=GGML_CUDA_HC_FUSED=1
group() { echo "GGML_CUDA_PROFILE=$O/gp-$1.csv GGML_CUDA_PROFILE_MODE=group"; }
lane() {
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  export ARM_ENV_fu="$ON"
  export ARM_ENV_pg="$(group pg)"
  export ARM_ENV_fg="$(group fg) $ON"
  export ARM_ENV_fr="$(group fr) $ON GGML_CUDA_HC_FUSED_RW=2"
  export ARM_ENV_p1="$(group p1)" ARM_DRAFT_p1=off
  export ARM_ENV_f1="$(group f1) $ON" ARM_DRAFT_f1=off
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 PAUSE=4 \
    DEPTHS=0 N_PREDICT=256 \
    ARMS="$ARMS" \
    LOADS="${LOADS:-warm:pu pu1:pu fu1:fu pg:pg fg:fg fr:fr p1:p1 f1:f1 fu2:fu pu2:pu}" \
    bash $L start
}
line() { grep -A1 " arm $1:" <<< "$2" | tail -n 1 | sed 's/^[0-9:]* *//'; }
case ${STEP:-start} in
dry)
  out=$(DRY=1 lane 2>&1)
  echo "$out"
  grep -q 'DRY=1: nothing started' <<< "$out" || { echo "R264: the dry run failed"; exit 1; }
  p=$(line pu "$out")
  [ -n "$p" ] || { echo "R264: no line for pu"; exit 1; }
  for a in fu pg fg fr; do
    v=ARM_ENV_$a
    case $a in
      fu) add="$ON" ;;
      pg) add="$(group pg)" ;;
      fg) add="$(group fg) $ON" ;;
      fr) add="$(group fr) $ON GGML_CUDA_HC_FUSED_RW=2" ;;
    esac
    want=${p/ $BIN / $add $BIN }
    [ "$want" = "$(line $a "$out")" ] && echo "R264: $a is pu plus $add" \
      || { echo "R264: $a differs from pu in more than $add"; exit 1; }
  done
  for a in p1 f1; do
    l=$(line $a "$out")
    [[ $l == *" $BIN "* ]] && [[ $l != *" -md "* ]] && [[ $l != *"--spec-"* ]] \
      && echo "R264: $a runs without the draft" || { echo "R264: $a still names the draft"; exit 1; }
  done
  ;;
start) lane ;;
wait) bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "usage: STEP=dry|start|wait|status|collect|stop r264_lane.sh"; exit 1 ;;
esac
