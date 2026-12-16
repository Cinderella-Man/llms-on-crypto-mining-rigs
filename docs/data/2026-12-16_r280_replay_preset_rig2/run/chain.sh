#!/usr/bin/env bash
# R280 (Q2029) as one detached chain on the operator's machine: the coding-agent check (launch_agent.sh: ref, rp,
# ref2, rp2), then the deep lane (r280_lane.sh: warm ref1 rp1 rp2 ref2 at depths 0 and 16,384), the lane started only
# if it ends before the rig's evening stop (LANE_BY, default 21:30: the lane takes ~28 minutes) and only on a quiet rig
# (no compute app, no llama process). R276's chain (the agent check, then the lane) with this run's steps.
# Env: R (the run folder here, holding repo/, a git archive of the commit under test), RIG (the rig's ssh alias), BIN
# (the engine's llama-server on the rig), MODEL, MODEL_DRAFT, TEXT_LOCAL (as r280_lane.sh), LANE_BY (HHMM).
# Results: R/agent, R/lane; log R/chain.log; done marker R/chain.done; the rig's state at the end R/final_state.txt.
#   setsid -f nohup env R=... RIG=... BIN=... MODEL=... MODEL_DRAFT=... TEXT_LOCAL=... bash chain.sh \
#     >> R/chain.log 2>&1 < /dev/null
set -uo pipefail
: "${R:?}" "${RIG:?}" "${BIN:?}" "${MODEL:?}" "${MODEL_DRAFT:?}" "${TEXT_LOCAL:?}"
LANE_BY=${LANE_BY:-2130}
cd "$R/repo" || exit 1
say() { echo "$(date +%H:%M:%S) $*"; }
D=docs/data/2026-12-16_r280_replay_preset_rig2/run
export RIG BIN MODEL MODEL_DRAFT TEXT_LOCAL
quiet() {
  timeout 120 ssh "$RIG" "n=\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); \
    p=\$(ps -eo comm | grep -c -x -E 'llama-server|llama-bench|llama-cli'); echo apps=\$n llama=\$p; [ \$n = 0 ] && [ \$p = 0 ]"
}
say "agent check: start"
WORK=$R RIG=$RIG bash $D/launch_agent.sh >> "$R/run.log" 2>&1 < /dev/null
say "agent check: $(cat "$R/agent/done" 2>/dev/null || echo 'no done file')"
if [ "$(date +%H%M)" -gt "$LANE_BY" ]; then
  say "lane: not started, past $LANE_BY (it would not end by 22:00)"
elif ! q=$(quiet); then
  say "lane: rig not quiet ($q), not started"
elif ! WORK=/var/tmp/r280l STEP=dry bash $D/r280_lane.sh > "$R/dry-lane.txt" 2>&1; then
  say "lane: dry run failed, not started: $(tail -n 1 "$R/dry-lane.txt")"
else
  say "lane: dry run passed: $(grep '^R280:' "$R/dry-lane.txt" | tr '\n' ';')"
  say "lane: start"
  WORK=/var/tmp/r280l STEP=start bash $D/r280_lane.sh > "$R/start-lane.txt" 2>&1
  WORK=/var/tmp/r280l STEP=wait bash $D/r280_lane.sh > "$R/wait-lane.txt" 2>&1
  say "lane: wait ended: $(tail -n 1 "$R/wait-lane.txt")"
  WORK=/var/tmp/r280l OUT=$R/lane STEP=collect bash $D/r280_lane.sh > "$R/collect-lane.txt" 2>&1
  say "lane: collected: $(tail -n 1 "$R/collect-lane.txt")"
fi
{ date -Is
  timeout 120 ssh "$RIG" "ps -eo comm | grep -x -E 'llama-server|llama-bench|llama-cli' || echo 'no llama process'
    nvidia-smi --query-gpu=index,memory.used,pstate,power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader
    grep -E 'MemAvailable|SwapTotal|SwapFree' /proc/meminfo; printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'
    ls -d /var/tmp/r280* 2> /dev/null || echo 'no /var/tmp/r280*'; ls /dev/shm; df -h / | tail -n 1"
} > "$R/final_state.txt" 2>&1
say "chain done"
date -Is > "$R/chain.done"
