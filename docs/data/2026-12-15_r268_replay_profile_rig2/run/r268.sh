#!/usr/bin/env bash
# R268 (Q1999): Flash-Next's four-token verify profiled on nine P106 cards with upstream's replay rollback
# (LLAMA_RS_REPLAY=1) and with it unset, to find where the replay's estimated 4 to 6 ms a step went (R267 measured
# 0.59 ms a step on the coding agent). R121's method (docs/data/2026-11-17_r121_flash_step_map/run/r121.sh) on the v5
# preset (release/flash-next-v5/settings.env) exactly, one detached deep-lane run (bench/deep_lane: prompts of exactly
# DEPTHS tokens cut from recorded agent text, each depth primed, then the whole prompt twice at temperature 0, 256
# tokens, and once with the preset's sampler), with only the replay switch and the profilers' own variables added per
# arm:
#   pre, rsr       the preset; the preset with LLAMA_RS_REPLAY=1. No profiler: the step as it runs
#   hpre*, hrsr*   the same + GGML_CUDA_PROFILE_HOST (each card's host time and GPU time per graph evaluation, nothing
#                  synchronized) + LLAMA_STEP_TRACE (the server's, drafter's and contexts' host marks per step)
#   gpre*, grsr*   the same + GGML_CUDA_PROFILE with GGML_CUDA_PROFILE_MODE=group (every launch group timed with
#                  events, the stream synchronized after every evaluation): the kernels
# Each profiled load is its own arm, so that every load writes its own profile files.
# Loads: warm:pre (depth 0 only, untimed), then gpre1 grsr1 pre1 rsr1 hpre1 hrsr1, then the same six in the other order
# of each pair: grsr2 gpre2 rsr2 pre2 hrsr2 hpre2.
# PAUSE=4 leaves four idle seconds before every request, so each trace cuts into one piece per request.
# Run from the repository's root on the operator's machine, which runs only ssh and tar; the lane runs detached on the
# rig. Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (the build's llama-server on the rig),
# MODEL (Swift Q2_0's first shard on the rig), MODEL_DRAFT (the MTP draft on the rig), TEXT_LOCAL (the recorded agent
# text here: the release check's proxy.jsonl.bodies.gz), OUT (here, for collect), DEPTHS (default 0 4096),
# SSH (default "timeout 600 ssh"; wait uses "timeout 10800 ssh").
# STEP=start|wait|status|collect|stop; DRY=1 with start prints every arm's server line and starts none.
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r268}
[ -n "${DRY:-}" ] && export DRY
export SSH=${SSH:-timeout 600 ssh}
L=bench/deep_lane/remote.sh
O=$WORK/out
RS=LLAMA_RS_REPLAY=1
ARMS="pre rsr hpre1 hrsr1 hpre2 hrsr2 gpre1 grsr1 gpre2 grsr2"
host() { echo "GGML_CUDA_PROFILE_HOST=$O/hp-$1.csv LLAMA_STEP_TRACE=$O/st-$1.jsonl"; }
group() { echo "GGML_CUDA_PROFILE=$O/gp-$1.csv GGML_CUDA_PROFILE_MODE=group"; }
case ${STEP:-start} in
start)
  : "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
  export ARM_ENV_rsr=$RS
  for a in $ARMS; do
    case $a in
      h*) e=$(host "$a") ;;
      g*) e=$(group "$a") ;;
      *) continue ;;
    esac
    case $a in ?rsr*) e="$RS $e" ;; esac
    export "ARM_ENV_$a=$e"
  done
  PRESET=release/flash-next-v5/settings.env \
  BIN=$BIN MODEL=$MODEL MODEL_DRAFT=$MODEL_DRAFT DRAFT=on TEXT_LOCAL=$TEXT_LOCAL TAG='^t1swift/' \
    WD_ENV=MIN_AVAIL_MB=60 SAMPLER_PASS=1 PAUSE=4 KEEP_REPLY=1 \
    DEPTHS="${DEPTHS:-0 4096}" N_PREDICT=256 \
    ARMS="$ARMS" \
    LOADS="warm:pre gpre1:gpre1 grsr1:grsr1 pre1:pre rsr1:rsr hpre1:hpre1 hrsr1:hrsr1 grsr2:grsr2 gpre2:gpre2 rsr2:rsr pre2:pre hrsr2:hrsr2 hpre2:hpre2" \
    bash $L start
  ;;
wait) SSH="timeout 10800 ssh" bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
esac
