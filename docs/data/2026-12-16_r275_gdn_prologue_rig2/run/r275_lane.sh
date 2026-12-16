#!/usr/bin/env bash
# R275 (Q2016): Flash-Next's four-token verify step and one-token decode at depth 0 with every launch group timed
# (GGML_CUDA_PROFILE_MODE=group), with upstream b13338's fused delta-net prologue (GGML_CUDA_GDN_PROLOGUE=1) against the
# v5 preset, on the upstream-b13338 candidate (pascal-p106-v5-b13338, 9db04e32e), through the deep lane
# (bench/deep_lane/remote.sh): one server a load, a prompt of depth 0, 256 tokens at temperature 0 twice a load,
# PAUSE=4 so that each request is one piece of the trace. R266's lane (docs/data/2026-12-15_r266_gdn_floor_rig2/run/
# r266_lane.sh) with this run's arms; the kernel names in the trace show which path took the delta-net's gates.
# Arms (the words added after the preset's own, the later value of a name winning; the draft):
#   gref*   nothing;                                                       on   the preset, verify passes of 4 tokens
#   gpro    GGML_CUDA_GDN_PROLOGUE=1;                                      on
#   gpro0   GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1;                   on   upstream's gates, not the fork's block
#   grp     LLAMA_RS_REPLAY=1;                                             on   upstream's replay rollback (control)
#   grpro   LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_PROLOGUE=1;                    on   the replay form, where the pattern can match
#   dref    nothing;                                                       off  one-token passes
#   dpro    GGML_CUDA_GDN_PROLOGUE=1;                                      off
#   dnf     LLAMA_GDN_FUSE=0;                                              off  without the fork's fused conv (C20), which
#                                                                                 L2-normalizes q and k inside the conv op
#   dnfpro  LLAMA_GDN_FUSE=0 GGML_CUDA_GDN_PROLOGUE=1;                     off  (the gates block's order still on)
# LANE=b, after LANE=a showed that the prologue never ran with the gates block's graph order (GGML_CUDA_GDN_AB=1 builds
# the gates before the q/k norms, and the prologue's gathering looks for its nodes in the order q norm, k norm, gates):
#   grpro0  LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1;  on   upstream's own path: the prologue runs
#   grp2    LLAMA_RS_REPLAY=1;                                             on   grp's repeat, for the replay arms' spread
#   grpro02 as grpro0;                                                     on   grpro0's repeat
#   dnfpro0 LLAMA_GDN_FUSE=0 GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1;   off  the one-token form where it runs
# Every arm also gets GGML_CUDA_PROFILE=<WORK>/out/gp-<arm>.csv GGML_CUDA_PROFILE_MODE=group.
# Loads (LOADS overrides): LANE=a (the default) gref1 gpro gpro0 grp grpro gref2 dref1 dpro dnf dnfpro, no warm-up load
# (r275_load.sh's five loads ran just before on the same boot); gref2 is gref1's repeat, for one load's spread.
# LANE=b grpro0 grp2 grpro02 dnfpro0, right after LANE=a on the same boot, with its own WORK.
# Run from the repository's root on the operator's machine, which runs only ssh and tar; the lane runs detached on the
# rig. Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (llama-server on the rig), MODEL (the first
# shard on the rig), MODEL_DRAFT (the MTP draft on the rig), TEXT_LOCAL (the recorded agent text here: the release
# check's proxy.jsonl.bodies.gz), OUT (here, for collect).
# STEP=dry|start|wait|status|collect|stop; dry prints every arm's server line and checks that each draft-on arm's line
# is gref1's with its own words in place of gref1's profile words (and that the draft-off arms run without the draft).
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r275}
export SSH=${SSH:-timeout 600 ssh}
L=bench/deep_lane/remote.sh
O=$WORK/out
case ${LANE:-a} in
  a) ARMS="gref1 gpro gpro0 grp grpro gref2 dref1 dpro dnf dnfpro"; CHECK_G="gpro gpro0 grp grpro gref2"; CHECK_D="dpro dnf dnfpro" ;;
  b) ARMS="gref1 dref1 grpro0 grp2 grpro02 dnfpro0"; CHECK_G="grpro0 grp2 grpro02"; CHECK_D="dnfpro0"
     DEF_LOADS="grpro0:grpro0 grp2:grp2 grpro02:grpro02 dnfpro0:dnfpro0" ;;
  *) echo "R275: LANE=a|b"; exit 1 ;;
esac
group() { echo "GGML_CUDA_PROFILE=$O/gp-$1.csv GGML_CUDA_PROFILE_MODE=group"; }
words() {
  case $1 in
    gref*|dref*) echo "" ;;
    gpro|dpro) echo "GGML_CUDA_GDN_PROLOGUE=1" ;;
    gpro0) echo "GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1" ;;
    grp|grp2) echo "LLAMA_RS_REPLAY=1" ;;
    grpro0|grpro02) echo "LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1" ;;
    dnfpro0) echo "LLAMA_GDN_FUSE=0 GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1" ;;
    grpro) echo "LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_PROLOGUE=1" ;;
    dnf) echo "LLAMA_GDN_FUSE=0" ;;
    dnfpro) echo "LLAMA_GDN_FUSE=0 GGML_CUDA_GDN_PROLOGUE=1" ;;
  esac
}
add_for() { local w; w=$(words "$1"); echo "$(group "$1")${w:+ $w}"; }
lane() {
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  for a in $ARMS; do
    export "ARM_ENV_$a=$(add_for "$a")"
    case $a in d*) export "ARM_DRAFT_$a=off" ;; esac
  done
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 WARM=0 PAUSE=4 KEEP_REPLY=1 \
    DEPTHS=0 N_PREDICT=256 \
    ARMS="$ARMS" \
    LOADS="${LOADS:-${DEF_LOADS:-$(for a in $ARMS; do printf '%s:%s ' "$a" "$a"; done)}}" \
    LOAD_TIMEOUT_S=900 \
    bash $L start
}
line() { grep -A1 " arm $1:" <<< "$2" | tail -n 1 | sed 's/^[0-9:]* *//'; }
case ${STEP:-start} in
dry)
  out=$(DRY=1 lane 2>&1)
  echo "$out"
  grep -q 'DRY=1: nothing started' <<< "$out" || { echo "R275: the dry run failed"; exit 1; }
  p=$(line gref1 "$out")
  [ -n "$p" ] || { echo "R275: no line for gref1"; exit 1; }
  for a in $CHECK_G; do
    want=${p/ $(group gref1) / $(add_for $a) }
    [ "$want" = "$(line $a "$out")" ] && echo "R275: $a is gref1 with $(add_for $a)" \
      || { echo "R275: $a differs from gref1 in more than $(add_for $a)"; exit 1; }
  done
  d=$(line dref1 "$out")
  [[ $d != *" -md "* ]] && [[ $d != *"--spec-"* ]] || { echo "R275: dref1 still names the draft"; exit 1; }
  for a in $CHECK_D; do
    want=${d/ $(group dref1) / $(add_for $a) }
    [ "$want" = "$(line $a "$out")" ] && echo "R275: $a is dref1 with $(add_for $a), without the draft" \
      || { echo "R275: $a differs from dref1 in more than $(add_for $a)"; exit 1; }
  done
  ;;
start) lane ;;
wait) SSH="timeout 5400 ssh" bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "usage: STEP=dry|start|wait|status|collect|stop r275_lane.sh"; exit 1 ;;
esac
