#!/usr/bin/env bash
# R257 (Q1975): is Qwen3.8-Flash-Next's decode step slower on upstream b12723 merged into v5 than on b12674, or was the
# 1.1 % of the coding-agent check (Q1851, gate 12d) the host's swap? The deep lane (bench/deep_lane) on one P106 rig
# with two builds in one run: arm `ref` the b12674 candidate (eee615cdb), arm `new` the b12723 candidate (caf27fdae),
# each with its own llama-server (ARM_BIN_ref, ARM_BIN_new) and the same server line, the v5 preset as it is
# (release/flash-next-v5/settings.env: the Swift Q2_0 file with its n-gram table shard and the MTP draft, 131,072 tokens,
# -ub 256, the mailbox for hops up to 64 KiB). Loads on one boot, alternated: warm (ref, untimed), ref1, new1, ref2, new2.
# Depths 0, 4,096 and 8,192 (the prompt read at each depth is the prime), 256 tokens at temperature 0 twice per depth,
# then once with the preset's sampler (SAMPLER_PASS=1), every reply kept (KEEP_REPLY=1). The RAM watchdog at its
# defaults guards each server and logs the host's swap and MemAvailable every second (ram_watchdog-<load>.tsv); the
# quiet check before each load logs them at the load's start (quiet_<load>.txt).
# Run from the repository's root on a machine that runs only ssh and tar; everything timed runs detached on the rig.
# Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), REF_BIN and NEW_BIN (the two builds' llama-server on
# the rig), MODEL (the model's first shard on the rig; the other shards beside it), MODEL_DRAFT (the MTP draft on the
# rig), TEXT_LOCAL (the recorded agent text here, as the hop lanes of 2026-11-28), PRESET (default
# release/flash-next-v5/settings.env), OUT (here, for collect). STEP: dry, start, wait, status, collect, stop.
# STEP=start makes the dry run first and starts only when the two arms' lines are the same but for the binary.
# Tables afterwards: python3 -I docs/data/2026-11-30_r257_b12723_step/run/r257_tables.py OUT.
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
export RIG WORK=${WORK:-/tmp/r257}
L=bench/deep_lane/remote.sh
common() {
  export PRESET=${PRESET:-release/flash-next-v5/settings.env} BIN=${REF_BIN:?REF_BIN=<b12674 llama-server on the rig>} \
    ARM_BIN_ref=$REF_BIN ARM_BIN_new=${NEW_BIN:?NEW_BIN=<b12723 llama-server on the rig>} \
    MODEL=${MODEL:?} MODEL_DRAFT=${MODEL_DRAFT:?} DRAFT=on TEXT_LOCAL=${TEXT_LOCAL:?} \
    TAG='^t1swift/' SAMPLER_PASS=1 N_PREDICT=256 KEEP_REPLY=1 DEPTHS="0 4096 8192" \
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
dry) common; dry "${OUT:-.}/r257-dry.console" ;;
start) common; mkdir -p "${OUT:-.}"; dry "${OUT:-.}/r257-dry.console" && bash $L start ;;
wait) bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "STEP=dry|start|wait|status|collect|stop"; exit 1 ;;
esac
