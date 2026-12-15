#!/usr/bin/env bash
# R265 (Q1109), the diagnostic: Flash-Next's step with C624's two draft windows in flight (LLAMA_SPEC_LOOKAHEAD=1) at
# the floors 0.2 (the default) and 0 (a guess on every chain), against the switch unset, on nine P106 cards. R268's
# method (docs/data/2026-12-15_r268_replay_profile_rig2/run/r268.sh) on the v5 preset (release/flash-next-v5/
# settings.env) exactly: one detached deep-lane run (bench/deep_lane: prompts of exactly DEPTHS tokens cut from
# recorded agent text, each depth primed, then the whole prompt twice at temperature 0, 256 tokens, and once with the
# preset's sampler), with only the switch and the profilers' own variables added per arm:
#   pre, la, la0      the preset; + LLAMA_SPEC_LOOKAHEAD=1; + LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0.
#                     No profiler: the step as it runs
#   hpre*, hla*, hla0*  the same + GGML_CUDA_PROFILE_HOST (each card's host and GPU time per graph evaluation, nothing
#                     synchronized, so a call's two micro-batches still overlap across the cards) + LLAMA_STEP_TRACE
#                     (the server's, drafter's and contexts' host marks per step, with each step's verified tokens and
#                     accepted drafts: a guessed step verifies 8 tokens, a held guess accepts 4 or more)
#   gpre, gla, gla0   the same + GGML_CUDA_PROFILE with GGML_CUDA_PROFILE_MODE=group (every launch group timed with
#                     events, the stream synchronized after every evaluation, so a call's micro-batches run one after
#                     another: each card's work, not the overlap). One load each
# Each profiled load is its own arm, so that every load writes its own profile files.
# Loads: warm:pre (depth 0 only, untimed), then pre1 la1 la01 hpre1 hla1 hla01 gpre gla gla0, then the unprofiled and
# host-profiled loads again in the other order: la02 la2 pre2 hla02 hla2 hpre2.
# LANE=floor5, the second run (the floor 0.5, tried because the first run lost at the floors 0.2 and 0): la5
# (LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0.5) and the preset, alternated, with one host-profiled la5 load:
# warm:pre la51 pre3 hla51 la52 pre4.
# PAUSE=4 leaves four idle seconds before every request, so each trace cuts into one piece per request.
# Run from the repository's root on the operator's machine, which runs only ssh and tar; the lane runs detached on the
# rig. Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (the build's llama-server on the rig),
# MODEL (Swift Q2_0's first shard on the rig), MODEL_DRAFT (the MTP draft on the rig), TEXT_LOCAL (the recorded agent
# text here: the release check's proxy.jsonl.bodies.gz), OUT (here, for collect), DEPTHS (default 0 4096),
# SSH (default "timeout 600 ssh"; wait uses "timeout 10800 ssh").
# STEP=start|wait|status|collect|stop; DRY=1 with start prints every arm's server line and starts none.
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r265}
[ -n "${DRY:-}" ] && export DRY
export SSH=${SSH:-timeout 600 ssh}
L=bench/deep_lane/remote.sh
O=$WORK/out
LA=LLAMA_SPEC_LOOKAHEAD=1
LA0="LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0"
LA5="LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0.5"
ARMS="pre la la0 hpre1 hla1 hla01 hpre2 hla2 hla02 gpre gla gla0"
LOADS="warm:pre pre1:pre la1:la la01:la0 hpre1:hpre1 hla1:hla1 hla01:hla01 gpre:gpre gla:gla gla0:gla0 la02:la0 la2:la pre2:pre hla02:hla02 hla2:hla2 hpre2:hpre2"
if [ "${LANE:-}" = floor5 ]; then
  ARMS="pre la5 hla51"
  LOADS="warm:pre la51:la5 pre3:pre hla51:hla51 la52:la5 pre4:pre"
fi
host() { echo "GGML_CUDA_PROFILE_HOST=$O/hp-$1.csv LLAMA_STEP_TRACE=$O/st-$1.jsonl"; }
group() { echo "GGML_CUDA_PROFILE=$O/gp-$1.csv GGML_CUDA_PROFILE_MODE=group"; }
case ${STEP:-start} in
start)
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  export ARM_ENV_la=$LA ARM_ENV_la0=$LA0 ARM_ENV_la5=$LA5
  for a in $ARMS; do
    case $a in
      h*) e=$(host "$a") ;;
      g*) e=$(group "$a") ;;
      *) continue ;;
    esac
    case $a in
      ?la0*) e="$LA0 $e" ;;
      ?la5*) e="$LA5 $e" ;;
      ?la*) e="$LA $e" ;;
    esac
    export "ARM_ENV_$a=$e"
  done
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 SAMPLER_PASS=1 PAUSE=4 KEEP_REPLY=1 \
    DEPTHS="${DEPTHS:-0 4096}" N_PREDICT=256 \
    ARMS="$ARMS" LOADS="$LOADS" \
    bash $L start
  ;;
wait) SSH="timeout 10800 ssh" bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
esac
