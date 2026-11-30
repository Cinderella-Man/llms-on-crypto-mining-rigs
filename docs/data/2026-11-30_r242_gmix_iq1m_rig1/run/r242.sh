#!/usr/bin/env bash
# R242 (Q1914): does IQ1_M on MMQ (C1179's GGML_CUDA_MMQ_IQ1_M=1) close gmix-q2's prompt gap?
# C1139's lanes (../../2026-11-26_c1139_gmix_prompt_rig1/run/c1139.sh) on the build of the fork's
# pascal-p106-v5-iq1m-mmq-mtok (b6e99bd11: C1179's switch beside C1138's GGML_CUDA_MTOK_IQ_FAST), with the same deep
# lane, recorded text and preset as C1139 (release/flash-next-v5/settings.env as at public commit 26e6575a).
# One change to C1139's arms and one arm added:
#   g arms   gmix-q2 with GGML_CUDA_MTOK_IQ_FAST=2 and now GGML_CUDA_MMQ_IQ1_M=1 (IQ1_M's prompt products on MMQ)
#   ou       gmix-q2 with GGML_CUDA_MTOK_IQ_FAST=2 only (the switch off), no profiler: gmix-q2's replies and prompt
#            times on this build without the switch, against gu's with it
# The p arms are pmix-q2-fast as in C1139 (it has no IQ1_M, so the switch would do nothing there).
# Lane 1 (default): depths 0 8192 9216, loads warm:pu pg gg ph gh pu1 gu1 ou1. Lane 2: DEPTHS="0 8192 8704"
# LOADS="gg2:gg pg2:pg gu2:gu pu2:pu" (the 8,704 prime reads 1,028 tokens in micro-batches of 64).
# Run from the root of a copy of this repository on the operator's machine, which runs only ssh and tar; the lane runs
# detached on the rig. Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (llama-server on the rig),
# MODEL (pmix-q2-fast's first shard on the rig), GMIX (gmix-q2's first shard on the rig), MODEL_DRAFT (the MTP draft on
# the rig), TEXT_LOCAL (the recorded agent text here: the release check's proxy.jsonl.bodies.gz), OUT (here, for
# collect), DEPTHS, LOADS.
# STEP=dry|start|wait|status|collect|stop; dry prints every arm's server line and checks that each g arm's line is
# its p arm's plus both switches (before the binary) and "-m GMIX" (at the end), and ou's is pu's plus
# GGML_CUDA_MTOK_IQ_FAST=2 and "-m GMIX".
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r242}
L=bench/deep_lane/remote.sh
O=$WORK/out
ARMS="pu gu pg gg ph gh ou"
MTOK=GGML_CUDA_MTOK_IQ_FAST=2
FAST="$MTOK GGML_CUDA_MMQ_IQ1_M=1"
host() { echo "GGML_CUDA_PROFILE_HOST=$O/hp-$1.csv LLAMA_STEP_TRACE=$O/st-$1.jsonl"; }
group() { echo "GGML_CUDA_PROFILE=$O/gp-$1.csv GGML_CUDA_PROFILE_MODE=group"; }
lane() {
  : "${BIN:?}" "${MODEL:?}" "${GMIX:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  for a in $ARMS; do
    case $a in
      ?u) env_a= ;;
      ?g) env_a=$(group "$a") ;;
      ?h) env_a=$(host "$a") ;;
    esac
    case $a in
      g?) env_a="${env_a:+$env_a }$FAST"; export "ARM_ARGS_$a=-m $GMIX" ;;
      o?) env_a="${env_a:+$env_a }$MTOK"; export "ARM_ARGS_$a=-m $GMIX" ;;
    esac
    [ -n "$env_a" ] && export "ARM_ENV_$a=$env_a"
  done
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 SAMPLER_PASS=1 PAUSE=4 \
    DEPTHS="${DEPTHS:-0 8192 9216}" N_PREDICT=256 \
    ARMS="$ARMS" \
    LOADS="${LOADS:-warm:pu pg:pg gg:gg ph:ph gh:gh pu1:pu gu1:gu ou1:ou}" \
    bash $L start
}
line() { grep -A1 " arm $1:" <<< "$2" | tail -n 1 | sed 's/^[0-9:]* *//'; }
case ${STEP:-start} in
dry)
  out=$(DRY=1 lane 2>&1)
  echo "$out"
  grep -q 'DRY=1: nothing started' <<< "$out" || { echo "R242: the dry run failed"; exit 1; }
  for x in u g h; do
    p=$(line "p$x" "$out"); g=$(line "g$x" "$out")
    want=${p//-p$x./-g$x.}  # the profile files carry the arm's name
    want="${want/ $BIN / $FAST $BIN } -m $GMIX"
    [ -n "$p" ] && [ "$want" = "$g" ] && echo "R242: g$x is p$x plus $FAST and -m GMIX" \
      || { echo "R242: g$x differs from p$x in more than $FAST and -m GMIX"; exit 1; }
  done
  p=$(line pu "$out"); o=$(line ou "$out")
  [ -n "$p" ] && [ "${p/ $BIN / $MTOK $BIN } -m $GMIX" = "$o" ] && echo "R242: ou is pu plus $MTOK and -m GMIX" \
    || { echo "R242: ou differs from pu in more than $MTOK and -m GMIX"; exit 1; }
  ;;
start) lane ;;
wait) bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "usage: STEP=dry|start|wait|status|collect|stop r242.sh"; exit 1 ;;
esac
