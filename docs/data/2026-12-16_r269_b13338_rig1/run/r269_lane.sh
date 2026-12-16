#!/usr/bin/env bash
# R269 (Q2003, the rig check of upstream b13338 merged into v5, the last gate before pascal-p106-v5 moves): is Flint
# Pascal Q8 GGUF (p065) or Ornith-1.5-122B Pascal N2P GGUF (valid1) slower, or does it give other greedy replies, on
# the candidate than on the base? The deep lane (bench/deep_lane) on one P106 rig with two builds in one run: arm `ref`
# the base pascal-p106-v5 357ead6d8, arm `new` the candidate pascal-p106-v5-b13338 9db04e32e, each with its own
# llama-server (ARM_BIN_ref, ARM_BIN_new) and the same server line, the model's v5 preset as it is (PRESET: Flint's
# release/flint-v5/settings.env, 262,144 tokens, -ub 128, --pipe-depth 4; Ornith's release/ornith-v5/settings.env,
# 49,152 tokens, -ub 512, the 8-bit attention cache; neither names a draft file). Loads on one boot, alternated: warm
# (ref, untimed), ref1, new1, ref2, new2. Depths 0 and 8,192 (the prompt read at 8,192 is the prime), 256 tokens at
# temperature 0 twice per depth, then once with the preset's sampler (SAMPLER_PASS=1), every reply kept
# (KEEP_REPLY=1). The RAM watchdog at its defaults guards each server and logs the host's swap and MemAvailable every
# second (ram_watchdog-<load>.tsv); the quiet check before each load logs them at the load's start (quiet_<load>.txt).
# R260's run script (docs/data/2026-12-15_r260_flint_b12723/run/r260.sh) as it is, with the preset a variable and this
# run's names.
# Run from the repository's root on a machine that runs only ssh and tar; everything timed runs detached on the rig.
# Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), REF_BIN and NEW_BIN (the two builds' llama-server on
# the rig), MODEL (the model file on the rig), TEXT_LOCAL (the recorded agent text here, as R257's and R260's), PRESET
# (default release/flint-v5/settings.env), OUT (here, for collect), SSH (default ssh; e.g. "timeout 600 ssh").
# STEP: dry, start, wait, status, collect, stop. STEP=start makes the dry run first and starts only when the two arms'
# lines are the same but for the binary.
# Tables afterwards: python3 -I docs/data/2026-12-16_r269_b13338_rig1/run/lane_tables.py OUT --model NAME, and
# python3 -I docs/data/2026-12-16_r269_b13338_rig1/run/lane_mem.py OUT.
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r269}
L=bench/deep_lane/remote.sh
common() {
  export PRESET=${PRESET:-release/flint-v5/settings.env} BIN=${REF_BIN:?REF_BIN=<base llama-server on the rig>} \
    ARM_BIN_ref=$REF_BIN ARM_BIN_new=${NEW_BIN:?NEW_BIN=<candidate llama-server on the rig>} \
    MODEL=${MODEL:?} DRAFT=off TEXT_LOCAL=${TEXT_LOCAL:?} \
    TAG='^t1swift/' SAMPLER_PASS=1 N_PREDICT=256 KEEP_REPLY=1 DEPTHS="0 8192" \
    ARMS="ref new" LOADS="warm:ref ref1:ref new1:new ref2:ref new2:new"
}
dry() {  # the dry run's console to $1; 0 when it shows two lines that differ only in the binary
  DRY=1 bash $L start > "$1" 2>&1
  cat "$1"
  grep -q 'DRY=1: nothing started' "$1" || { echo "the dry run failed"; return 1; }
  lines=$(grep -E '^[0-9:]+ +env .* -m ' "$1")
  [ "$(echo "$lines" | wc -l)" = 2 ] || { echo "not two server lines"; return 1; }
  [ "$(echo "$lines" | grep -c -F " $REF_BIN -m ")" = 1 ] && [ "$(echo "$lines" | grep -c -F " $NEW_BIN -m ")" = 1 ] \
    || { echo "the two arms do not run the two builds"; return 1; }
  [ "$(echo "$lines" | sed -e "s|$REF_BIN|BIN|" -e "s|$NEW_BIN|BIN|" -e 's/^[0-9:]* *//' | sort -u | wc -l)" = 1 ] \
    || { echo "the two lines differ in more than the binary"; return 1; }
  echo "dry run: two lines, the same but for the binary"
}
case ${STEP:-start} in
dry) common; dry "${OUT:-.}/lane-dry.console" ;;
start) common; mkdir -p "${OUT:-.}"; dry "${OUT:-.}/lane-dry.console" && bash $L start ;;
wait) bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "STEP=dry|start|wait|status|collect|stop"; exit 1 ;;
esac
