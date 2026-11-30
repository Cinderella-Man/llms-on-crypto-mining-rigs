#!/usr/bin/env bash
# R258 (Q1937, the rig half of C1196): does R245's sampled Flash-Next reply part again between loads of the same
# settings, and why. R245's load r49a wrote another reply than r49b for the sampled request at 3,328 tokens (seed 1002)
# after 19 equal tokens. C1196's reading (docs/research/notes/sampled_repeat.md, "The replay") ranks three causes:
#   1. the card's top-k hands over its candidates in an order that varies at an exact tie of two logits
#      (GGML_CUDA_TOP_K_SORT=1 sorts them; off in R245);
#   2. a race where host work overlaps the cards' (four host switches overlap work);
#   3. card memory read before anything writes it (differs between loads, never within one).
# This is R245's run/r245.sh (docs/data/2026-11-26_r245_flash_ratio2/) on the deep lane, unchanged, with R245's build
# and R245's preset file (public 602ba0cf: _NSM=10, _MIN_RATIO=0.5), and the step dump (LLAMA_SPEC_DUMP) on every load:
# one line per verify step with the draft's tokens and its candidates' probabilities, the tokens taken and the target's
# 8 most probable tokens with their probabilities at temperature 1. The dump adds a host copy a step: text, not speed.
# Requests per load (DEPTHS="0 3328 3328 3328 3328 3328"): the client's warm-up, depth 0's two greedy passes and its
# sampled request (seed 1001), then five rounds at 3,328 tokens (prime, two greedy passes, a sampled request with seeds
# 1002 to 1006). The first round at 3,328 is R245's parting request at R245's history.
# Arms (an arm's settings follow the preset's in the server's environment, so its =0 values win):
#   c   R245's control
#   t   c with GGML_CUDA_TOP_K_SORT=1 (candidate 1 off)
#   s   c with LLAMA_VERIFY_PREPARE, LLAMA_MTP_CATCHUP_OVERLAP, LLAMA_SERVER_YIELD and LLAMA_DRAFT_PREFETCH at 0 (the host
#       part of candidate 2 off)
# Loads ca ta sa cb, no warm-up load. ca and cb append to one dump file, dump_c.jsonl; each line's "run" (the server's
# start time) tells them apart. run/dump_cmp.py pairs two loads' steps.
# Run from the repository's root on a machine that runs only ssh and tar; everything timed runs detached on the rig.
# Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (R245's llama-server on the rig: fork eee615cdb),
# MODEL (the model's first shard on the rig; the other shards beside it), MODEL_DRAFT (the MTP draft on the rig),
# TEXT_LOCAL (the recorded agent text here: the release check's proxy.jsonl.bodies.gz, as R245), PRESET (R245's preset
# file here: git show 602ba0cf:release/flash-next-v5/settings.env), OUT (here, for collect). STEP:
#   dry      the lane's server lines, nothing started
#   start    bench/deep_lane on the rig, detached
#   wait     returns when the lane has ended; status: its last lines
#   collect  the lane's results and the dumps to OUT; WORK is removed on the rig (CLEAN=0 keeps it)
# The tables then run where OUT is (this folder's README has the commands).
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
WORK=${WORK:-/tmp/r258}
export RIG WORK
[ -n "${DRY:-}" ] && export DRY
L=bench/deep_lane/remote.sh
common() {
  export PRESET=${PRESET:?PRESET=<R245s preset file: git show 602ba0cf:release/flash-next-v5/settings.env>} \
    BIN=${BIN:?} MODEL=${MODEL:?} MODEL_DRAFT=${MODEL_DRAFT:?} DRAFT=on TEXT_LOCAL=${TEXT_LOCAL:?} \
    TAG='^t1swift/' SAMPLER_PASS=1 N_PREDICT=256 KEEP_REPLY=1 DEPTHS="0 3328 3328 3328 3328 3328" WARM=0 \
    ENV_ADD="LLAMA_SPEC_DUMP_NGRAM=0" ARMS="c t s" \
    ARM_ENV_c="LLAMA_SPEC_DUMP=$WORK/out/dump_c.jsonl" \
    ARM_ENV_t="GGML_CUDA_TOP_K_SORT=1 LLAMA_SPEC_DUMP=$WORK/out/dump_t.jsonl" \
    ARM_ENV_s="LLAMA_VERIFY_PREPARE=0 LLAMA_MTP_CATCHUP_OVERLAP=0 LLAMA_SERVER_YIELD=0 LLAMA_DRAFT_PREFETCH=0 LLAMA_SPEC_DUMP=$WORK/out/dump_s.jsonl" \
    LOADS="ca:c ta:t sa:s cb:c"
}
case ${STEP:-start} in
dry) common; DRY=1 bash $L start ;;
start) common; bash $L start ;;
wait) bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "STEP=dry|start|wait|status|collect|stop"; exit 1 ;;
esac
