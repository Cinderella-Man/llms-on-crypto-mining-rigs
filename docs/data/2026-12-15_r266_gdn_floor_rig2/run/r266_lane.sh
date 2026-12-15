#!/usr/bin/env bash
# R266 (Q1996): the decode step of Flash-Next's v5 preset at depth 0 with C308's two switches, the delta-net update
# toward its state floor (GGML_CUDA_GDN_FLOOR=1, column groups a warp GGML_CUDA_GDN_FLOOR_CG) and the beta/alpha gates
# block as one launch (GGML_CUDA_GDN_AB=1), against unset, on one build (pascal-p106-v5-gdn-floor, c29b65366), through
# the deep lane (bench/deep_lane/remote.sh): one server a load, a prompt of depth 0, 256 tokens at temperature 0 twice
# a load. R264's lane (docs/data/2026-12-15_r264_hc_fused_rig1/run/r264_lane.sh) with C308's arms.
# Arms (the switches; the profiler; the draft):
#   pu  unset;                   none;  on    the step, unprofiled (the control; also the warm-up)
#   pg  unset;                   group; on    every launch group timed, verify passes of 4 tokens (3 drafted)
#   g1  FLOOR=1 AB=1, CG=1;      group; on
#   g2  FLOOR=1 AB=1, CG=2;      group; on    (2 is the default column count)
#   g4  FLOOR=1 AB=1, CG=4;      group; on
#   p1  unset;                   group; off   every launch group timed, one-token passes
#   b1  FLOOR=1 AB=1, CG_BEST;   group; off
#   bu  FLOOR=1 AB=1, CG_BEST;   none;  on    the step, unprofiled
#   fg  FLOOR=1, CG_BEST;        group; on    (the update alone)
#   ag  AB=1;                    group; on    (the gates block alone)
#   rp  unset, LLAMA_RS_REPLAY=1; group; on   (the replay form, C1119)
#   rg  FLOOR=1 AB=1, CG_BEST, LLAMA_RS_REPLAY=1; group; on
# LANE=cg (the default): warm:pu pg:pg g1:g1 g2:g2 g4:g4 p1:p1 b1:b1 (to pick the column count, before the agent pair)
# LANE=rest: warm:pu pg:pg b1:b1 fg:fg ag:ag rp:rp rg:rg bu:bu pu1:pu (after the agent pair, if it can end by 22:00; run with
# CG_BEST set to the column count the first lane picked, and its own WORK and OUT)
# LOADS overrides either. PAUSE=4 so each request's profile is a separate piece of the trace.
# Run from the root of a copy of this repository on the operator's machine, which runs only ssh and tar; the lane runs
# detached on the rig. Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (llama-server on the rig),
# MODEL (the first shard on the rig), MODEL_DRAFT (the MTP draft on the rig), TEXT_LOCAL (the recorded agent text
# here: the release check's proxy.jsonl.bodies.gz), OUT (here, for collect), CG_BEST (the column count for b1, bu, fg,
# rg; default 2).
# STEP=dry|start|wait|status|collect|stop; dry prints every arm's server line and checks that each draft-on arm's line
# is pu's with its own words added before the binary (and that the draft-off arms run without the draft).
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r266}
L=bench/deep_lane/remote.sh
O=$WORK/out
CG=${CG_BEST:-2}
ARMS="pu pg g1 g2 g4 p1 b1 bu fg ag rp rg"
both() { echo "GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_FLOOR_CG=$1 GGML_CUDA_GDN_AB=1"; }
group() { echo "GGML_CUDA_PROFILE=$O/gp-$1.csv GGML_CUDA_PROFILE_MODE=group"; }
add_for() {
  case $1 in
    pu) echo "" ;;
    pg) group pg ;;
    g1) echo "$(group g1) $(both 1)" ;;
    g2) echo "$(group g2) $(both 2)" ;;
    g4) echo "$(group g4) $(both 4)" ;;
    p1) group p1 ;;
    b1) echo "$(group b1) $(both $CG)" ;;
    bu) both $CG ;;
    fg) echo "$(group fg) GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_FLOOR_CG=$CG" ;;
    ag) echo "$(group ag) GGML_CUDA_GDN_AB=1" ;;
    rp) echo "$(group rp) LLAMA_RS_REPLAY=1" ;;
    rg) echo "$(group rg) $(both $CG) LLAMA_RS_REPLAY=1" ;;
  esac
}
case ${LANE:-cg} in
  cg) DEF_LOADS="warm:pu pg:pg g1:g1 g2:g2 g4:g4 p1:p1 b1:b1" ;;
  rest) DEF_LOADS="warm:pu pg:pg b1:b1 fg:fg ag:ag rp:rp rg:rg bu:bu pu1:pu" ;;
  *) echo "R266: LANE=cg|rest"; exit 1 ;;
esac
lane() {
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  for a in $ARMS; do
    [ "$a" = pu ] && continue
    export "ARM_ENV_$a=$(add_for $a)"
  done
  export ARM_DRAFT_p1=off ARM_DRAFT_b1=off
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 PAUSE=4 \
    DEPTHS=0 N_PREDICT=256 \
    ARMS="$ARMS" \
    LOADS="${LOADS:-$DEF_LOADS}" \
    bash $L start
}
line() { grep -A1 " arm $1:" <<< "$2" | tail -n 1 | sed 's/^[0-9:]* *//'; }
case ${STEP:-start} in
dry)
  out=$(DRY=1 lane 2>&1)
  echo "$out"
  grep -q 'DRY=1: nothing started' <<< "$out" || { echo "R266: the dry run failed"; exit 1; }
  p=$(line pu "$out")
  [ -n "$p" ] || { echo "R266: no line for pu"; exit 1; }
  for a in pg g1 g2 g4 bu fg ag rp rg; do
    add=$(add_for $a)
    want=${p/ $BIN / $add $BIN }
    [ "$want" = "$(line $a "$out")" ] && echo "R266: $a is pu plus $add" \
      || { echo "R266: $a differs from pu in more than $add"; exit 1; }
  done
  for a in p1 b1; do
    l=$(line $a "$out")
    [[ $l == *" $(add_for $a) $BIN "* ]] && [[ $l != *" -md "* ]] && [[ $l != *"--spec-"* ]] \
      && echo "R266: $a runs without the draft, with $(add_for $a)" || { echo "R266: $a still names the draft"; exit 1; }
  done
  ;;
start) lane ;;
wait) bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "usage: STEP=dry|start|wait|status|collect|stop r266_lane.sh"; exit 1 ;;
esac
