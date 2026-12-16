#!/usr/bin/env bash
# R271 (Q2012): Flash-Next's decode and four-token verify step on nine P106 cards with upstream b13338's attention
# through K/V row lists (LLAMA_KV_ROWS=1, llama.cpp #33007) against the v5 preset as it is, on the upstream-b13338
# candidate (pascal-p106-v5-b13338, 9db04e32e), through the deep lane (bench/deep_lane/remote.sh): one server a load,
# prompts of exactly DEPTHS tokens cut from recorded agent text, 256 tokens at temperature 0 twice per depth.
# The candidate's QSA graph asserts that the row lists run without the fork's k-pool device tables, so the rows arm
# turns those three switches off, and a third arm turns them off without the row lists, to separate the two effects:
#   ref   the preset (release/flash-next-v5/settings.env) as it is
#   rows  the preset with LLAMA_KV_ROWS=1 and LLAMA_QSA_KPOOL_DEV=0 LLAMA_QSA_KPOOL_STAGE=0 LLAMA_QSA_POOL_MASK_DEV=0
#   kp0   the preset with the three k-pool switches at 0, no row lists
# Each word is added after the preset's own, so the later value of a name wins (deep_lane.sh's ENVS, run through env).
# LANE=a (the step as it runs, no profiler): DEPTHS 0 8192 16384; loads warm:ref ref1 rows1 kp01 kp02 rows2 ref2.
# LANE=b (every launch group timed, GGML_CUDA_PROFILE_MODE=group, PAUSE=4 so each request is one piece of the trace):
#   DEPTHS 0 8192; g<arm> with the draft on (verify passes of 4 tokens: 3 drafted), d<arm> with the draft off
#   (one-token passes); loads gref1 grows1 gkp01 gref2 dref1 dkp01 (gref2 the control's repeat, for a spread).
# LOADS and DEPTHS override either lane's.
# Run on 2026-12-16: LANE=a only. Its server logs showed the row lists turned off on the P106 (the fused-op probe found
# no CUDA kernel for them on compute 6.1), so LANE=b had no row-list attention to profile and did not run.
# Run from the repository's root on the operator's machine, which runs only ssh and tar; the lane runs detached on the
# rig. Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (the candidate's llama-server on the rig),
# MODEL (Swift Q2_0's first shard on the rig), MODEL_DRAFT (the MTP draft on the rig), TEXT_LOCAL (the recorded agent
# text here: the release check's proxy.jsonl.bodies.gz), OUT (here, for collect), SSH (default "timeout 600 ssh";
# wait uses "timeout 10800 ssh").
# STEP=dry|start|wait|status|collect|stop; dry prints every arm's server line and checks that each arm's line is ref's
# with only its own words added before the binary (and that the d arms run without the draft).
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r271}
export SSH=${SSH:-timeout 600 ssh}
L=bench/deep_lane/remote.sh
O=$WORK/out
KP0="LLAMA_QSA_KPOOL_DEV=0 LLAMA_QSA_KPOOL_STAGE=0 LLAMA_QSA_POOL_MASK_DEV=0"
ROWS="LLAMA_KV_ROWS=1 $KP0"
group() { echo "GGML_CUDA_PROFILE=$O/gp-$1.csv GGML_CUDA_PROFILE_MODE=group"; }
case ${LANE:-a} in
  a) ARMS="ref rows kp0"; DEF_DEPTHS="0 8192 16384"; PAUSE=0
     DEF_LOADS="warm:ref ref1:ref rows1:rows kp01:kp0 kp02:kp0 rows2:rows ref2:ref" ;;
  b) ARMS="gref1 grows1 gkp01 gref2 dref1 dkp01"; DEF_DEPTHS="0 8192"; PAUSE=4
     DEF_LOADS="gref1:gref1 grows1:grows1 gkp01:gkp01 gref2:gref2 dref1:dref1 dkp01:dkp01" ;;
  *) echo "R271: LANE=a|b"; exit 1 ;;
esac
add_for() {  # the words an arm adds to the preset's environment
  case $1 in
    ref) echo "" ;;
    rows) echo "$ROWS" ;;
    kp0) echo "$KP0" ;;
    gref*|dref*) group "$1" ;;
    grows*|drows*) echo "$(group "$1") $ROWS" ;;
    gkp0*|dkp0*) echo "$(group "$1") $KP0" ;;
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
  grep -q 'DRY=1: nothing started' <<< "$out" || { echo "R271: the dry run failed"; exit 1; }
  if [ "${LANE:-a}" = a ]; then base=ref; else base=; fi
  if [ -n "$base" ]; then
    p=$(line ref "$out")
    [ -n "$p" ] || { echo "R271: no line for ref"; exit 1; }
    for a in rows kp0; do
      add=$(add_for $a)
      want=${p/ $BIN / $add $BIN }
      [ "$want" = "$(line $a "$out")" ] && echo "R271: $a is ref plus $add" \
        || { echo "R271: $a differs from ref in more than $add"; exit 1; }
    done
  else
    p=$(line gref1 "$out")
    [ -n "$p" ] || { echo "R271: no line for gref1"; exit 1; }
    for a in grows1 gkp01 gref2; do
      add=$(add_for $a)
      want=${p/ $(group gref1) / $add }
      [ "$want" = "$(line $a "$out")" ] && echo "R271: $a is gref1 with $add" \
        || { echo "R271: $a differs from gref1 in more than $add"; exit 1; }
    done
    for a in dref1 dkp01; do
      l=$(line $a "$out")
      [[ $l == *" $(add_for $a) $BIN "* ]] && [[ $l != *" -md "* ]] && [[ $l != *"--spec-"* ]] \
        && echo "R271: $a runs without the draft, with $(add_for $a)" || { echo "R271: $a still names the draft"; exit 1; }
    done
  fi
  ;;
start) lane ;;
wait) SSH="timeout 10800 ssh" bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "usage: STEP=dry|start|wait|status|collect|stop r271_lane.sh"; exit 1 ;;
esac
