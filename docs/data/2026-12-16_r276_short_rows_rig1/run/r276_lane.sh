#!/usr/bin/env bash
# R276 (Q2019): Flash-Next's decode and four-token verify step on nine P106 cards with upstream b13338's
# one-thread-per-row soft_max and sum_rows for rows of at most 8 values (GGML_CUDA_SHORT_ROWS=1, #33187) against the v5
# preset as it is, on pascal-p106-v5 at 9db04e32e (upstream b13338 merged), through the deep lane
# (bench/deep_lane/remote.sh): one server a load, prompts of exactly DEPTHS tokens cut from recorded agent text, 256
# tokens at temperature 0 twice per depth. R271's two lanes (docs/data/2026-12-16_r271_kv_rows_rig2/run/r271_lane.sh)
# with this run's arms:
#   ref    the preset (release/flash-next-v5/settings.env) as it is
#   short  the preset with GGML_CUDA_SHORT_ROWS=1
# Each word is added after the preset's own (deep_lane.sh's ENVS, run through env).
# LANE=a (the step as it runs, no profiler): DEPTHS 0 16384; loads warm:ref ref1 short1 short2 ref2 (warm reads the
#   model's pages into the page cache and is not compared).
# LANE=b (every launch group timed, GGML_CUDA_PROFILE_MODE=group, PAUSE=4 so each request is one piece of the trace):
#   DEPTHS 0; g<arm> with the draft on (verify passes of 4 tokens: 3 drafted), d<arm> with the draft off (one-token
#   passes); loads gref1 gshort1 dshort1 dref1.
# LOADS and DEPTHS override either lane's.
# Run from the repository's root on the operator's machine, which runs only ssh and tar; the lane runs detached on the
# rig. Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (llama-server on the rig), MODEL (Swift
# Q2_0's first shard on the rig), MODEL_DRAFT (the MTP draft on the rig), TEXT_LOCAL (the recorded agent text here:
# the release check's proxy.jsonl.bodies.gz), OUT (here, for collect), SSH (default "timeout 600 ssh"; wait uses
# "timeout 10800 ssh").
# STEP=dry|start|wait|status|collect|stop; dry prints every arm's server line and checks that each arm's line is the
# control's with only its own words added before the binary (and that the d arms run without the draft).
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r276}
export SSH=${SSH:-timeout 600 ssh}
L=bench/deep_lane/remote.sh
O=$WORK/out
SHORT="GGML_CUDA_SHORT_ROWS=1"
group() { echo "GGML_CUDA_PROFILE=$O/gp-$1.csv GGML_CUDA_PROFILE_MODE=group"; }
case ${LANE:-a} in
  a) ARMS="ref short"; DEF_DEPTHS="0 16384"; PAUSE=0
     DEF_LOADS="warm:ref ref1:ref short1:short short2:short ref2:ref" ;;
  b) ARMS="gref gshort dref dshort"; DEF_DEPTHS="0"; PAUSE=4
     DEF_LOADS="gref1:gref gshort1:gshort dshort1:dshort dref1:dref" ;;
  *) echo "R276: LANE=a|b"; exit 1 ;;
esac
add_for() {  # the words an arm adds to the preset's environment
  case $1 in
    ref) echo "" ;;
    short) echo "$SHORT" ;;
    gref|dref) group "$1" ;;
    gshort|dshort) echo "$(group "$1") $SHORT" ;;
  esac
}
lane() {
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  for a in $ARMS; do
    e=$(add_for "$a")
    [ -n "$e" ] && export "ARM_ENV_$a=$e"
    case $a in d*) export "ARM_DRAFT_$a=off" ;; esac
  done
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 PAUSE=$PAUSE KEEP_REPLY=1 \
    DEPTHS="${DEPTHS:-$DEF_DEPTHS}" N_PREDICT=256 \
    ARMS="$ARMS" \
    LOADS="${LOADS:-$DEF_LOADS}" \
    bash $L start
}
line() { grep -A1 " arm $1:" <<< "$2" | tail -n 1 | sed 's/^[0-9:]* *//'; }
case ${STEP:-start} in
dry)
  out=$(DRY=1 lane 2>&1)
  echo "$out"
  grep -q 'DRY=1: nothing started' <<< "$out" || { echo "R276: the dry run failed"; exit 1; }
  if [ "${LANE:-a}" = a ]; then
    p=$(line ref "$out")
    [ -n "$p" ] || { echo "R276: no line for ref"; exit 1; }
    want=${p/ $BIN / $SHORT $BIN }
    [ "$want" = "$(line short "$out")" ] && echo "R276: short is ref plus $SHORT" \
      || { echo "R276: short differs from ref in more than $SHORT"; exit 1; }
  else
    p=$(line gref "$out")
    [ -n "$p" ] || { echo "R276: no line for gref"; exit 1; }
    want=${p/ $(group gref) / $(group gshort) $SHORT }
    [ "$want" = "$(line gshort "$out")" ] && echo "R276: gshort is gref with $(group gshort) $SHORT" \
      || { echo "R276: gshort differs from gref in more than $SHORT"; exit 1; }
    for a in dref dshort; do
      l=$(line $a "$out")
      [[ $l == *" $(add_for $a) $BIN "* ]] && [[ $l != *" -md "* ]] && [[ $l != *"--spec-"* ]] \
        && echo "R276: $a runs without the draft, with $(add_for $a)" || { echo "R276: $a still names the draft"; exit 1; }
    done
    pd=$(line dref "$out")
    want=${pd/ $(group dref) / $(group dshort) $SHORT }
    [ "$want" = "$(line dshort "$out")" ] && echo "R276: dshort is dref with $(group dshort) $SHORT" \
      || { echo "R276: dshort differs from dref in more than $SHORT"; exit 1; }
  fi
  ;;
start) lane ;;
wait) SSH="timeout 10800 ssh" bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "usage: STEP=dry|start|wait|status|collect|stop r276_lane.sh"; exit 1 ;;
esac
