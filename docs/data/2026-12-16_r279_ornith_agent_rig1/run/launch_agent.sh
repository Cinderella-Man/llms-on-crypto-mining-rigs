#!/usr/bin/env bash
# R279 (Q2003, the backward check of upstream b13338 merged into v5 on Ornith): the coding-agent check of Ornith's v5
# preset as it stands (release/ornith-v5/settings.env) on two builds, arm `ref` the base pascal-p106-v5 357ead6d8 and arm
# `new` the candidate pascal-p106-v5-b13338 9db04e32e, each with its own llama-server. Four runs alternated on one rig
# and boot, ref, new, ref2, new2, the laptop as the client; then one report over the four.
# R269's launcher (docs/data/2026-12-16_r269_b13338_rig1/run/launch_agent.sh) with Ornith's settings from C1118's
# (docs/data/2026-11-30_c1118_ornith_agent_b12723/run/ornith_preset.sh). preset_agent.sh does not fit Ornith: it needs an
# MTP draft (-lm dio, -md) and a line that begins with the harness's temperature 1.0, where Ornith's preset has no draft
# and samples at temperature 0.6. So each run calls the release check (release_check_s12.sh) itself, as C1118 did:
# the harness's run line, then the preset's own arguments after it (the later --temp wins), the preset's environment,
# the makers' sampling on every request, 49,152 tokens, a 12-minute cap a task and a 50-minute budget a run. The script
# stops if the preset file no longer holds the environment and arguments it was written for. Only the binary differs
# between the runs.
# WORK is a local folder holding repo/, a snapshot of this repository (git archive of the commit under test); the run's
# files go to WORK/agent-r279, the client's to WORK/agent-client. RIG is the rig's ssh alias; MODEL Ornith's file on the
# rig; BUILDS the rig's folder of unpacked builds.
#   WORK=... RIG=rig MODEL=... BUILDS=... DRY=1 bash launch_agent.sh
#   setsid -f nohup env WORK=... RIG=rig MODEL=... BUILDS=... bash launch_agent.sh >> <run.log> 2>&1 < /dev/null
# Ports 8282 (rig loopback), 8379 and 18879 (laptop loopback); the harness's own container prefix (from CLIENT_OUT), so
# another agent check on the same client at the same time is fine.
set -uo pipefail
: "${WORK:?WORK=<a local folder with repo/>}" "${RIG:?RIG=rig|rig2}" "${MODEL:?MODEL=<Ornith-1.5-122B-N2P-N3P-valid1-headQ5_0.gguf on the rig>}"
BUILDS=${BUILDS:-/opt/llama-builds}
RUN_BY=${RUN_BY:-20:45}  # no run starts later: load ~11 min + a 50-minute budget + one 12-minute task ends by 22:00
W=$WORK/agent-r279
REF_BIN=$BUILDS/llama.cpp-20261215-357ead6d8-pascal-p106-v5-land-batch4/bin/llama-server
NEW_BIN=$BUILDS/llama.cpp-20261216-9db04e32e-pascal-p106-v5-b13338/bin/llama-server
RIGSUB=/var/tmp/r279-ornith-agent
RP=8282 LP=8379 PP=18879
RUNS="ref:$REF_BIN new:$NEW_BIN ref2:$REF_BIN new2:$NEW_BIN"
RC=docs/data/2026-11-03_flash_next_mtp/run/release_check_s12.sh
mkdir -p "$W/out"
cd "$WORK/repo" || exit 1
# the preset as it stands since 2026-11-26 (C1118's check, word for word)
V5_ENV="GGML_CUDA_KEEPALIVE=decode GGML_CUDA_KEEPALIVE_EAGER=1 LLAMA_SERVER_YIELD=2 LLAMA_SAMPLING_TOP_K_ROWS=1"
V5_ENV="$V5_ENV GGML_CUDA_HOP_STAGED=1 GGML_CUDA_GRAPHS_FORCE=1 GGML_CUDA_MMID_GLU_UNFUSE=2 LLAMA_SERVER_TEXT_REUSE=1"
V5_ENV="$V5_ENV GGML_CUDA_FATTN_TILE_PASCAL_MIN=1 GGML_CUDA_FATTN_DEC_PASCAL=4 GGML_CUDA_FATTN_TILE_PASCAL_KDP=1"
V5_ARGS="-ngl 99 -fa on -c 49152 -np 1 -bs --ctx-checkpoints 4 --cache-ram 0 --jinja --reasoning-format deepseek"
V5_ARGS="$V5_ARGS --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 -b 4096 -ub 512 -ts 6,6,6,6,5,5,5,5,6 -fit off"
V5_ARGS="$V5_ARGS --ctx-checkpoints-vram 4 --ctx-checkpoints-incall -ctk q8_0 -ctv q8_0"
# shellcheck disable=SC1091
. release/ornith-v5/settings.env || exit 1
[ "$PRESET_ENV" = "$V5_ENV" ] || { echo "the v5 preset's environment changed: $PRESET_ENV"; exit 9; }
[ "$PRESET_ARGS" = "$V5_ARGS" ] || { echo "the v5 preset's arguments changed: $PRESET_ARGS"; exit 9; }
# the harness's line first (-ngl 99 -fa on -c 49152 -np 1 -bs --ctx-checkpoints 4 --cache-ram 0 --jinja
# --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --metrics --no-webui), then these
ARM_ARGS="--temp 0.6 -b 4096 -ub 512 -ts 6,6,6,6,5,5,5,5,6 -fit off --ctx-checkpoints-vram 4 --ctx-checkpoints-incall"
ARM_ARGS="$ARM_ARGS -ctk q8_0 -ctv q8_0"
export BENCH=$PWD/bench/agent_check RIG CLIENT=local MODEL CTX=49152 TIME_CAP_MIN=12 CPU_SHARES=256 \
  SAMPLING='{"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0}' \
  RIG_LOGDIR=$RIGSUB/agent-logs RIG_PORT=$RP RELAY_PORT=$LP PROXY_PORT=$PP REL_ENV="$PRESET_ENV" \
  CLIENT_DIR=$WORK/agent-client/r279-ornith-bench CLIENT_OUT=$WORK/agent-client/r279-ornith
unset PREFIX STEPS ARMS REPORT_ARMS BIN NEW
say() { echo "$(date +%H:%M:%S) $*"; }
common="-ngl 99 -fa on -c 49152 -np 1 -bs --ctx-checkpoints 4 --cache-ram 0 --jinja --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --metrics --no-webui"
for r in $RUNS; do
  printf '%s %s %s %s %s\n' "${r%%:*}" "$PRESET_ENV" "${r#*:}" "$common" "$ARM_ARGS"
done | sed "s|$BUILDS/|<builds>/|" > "$W/dry_lines.txt"
if [ "${DRY:-0}" = 1 ]; then
  cat "$W/dry_lines.txt"
  exit 0
fi
echo $$ > "$W/driver.pid"
date -Is > "$W/launched_at"
rig_state() {
  timeout 120 ssh "$RIG" "uptime -s; ps -eo comm | grep -x -E 'llama-server|llama-bench|llama-cli' || echo 'no llama process'
    nvidia-smi --query-compute-apps=pid,name --format=csv,noheader
    nvidia-smi --query-gpu=index,memory.used,pstate,power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader
    grep -E 'MemAvailable|SwapTotal|SwapFree' /proc/meminfo; printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'; $1"
}
{ date -Is
  rig_state "md5sum $REF_BIN $NEW_BIN; df -h / | tail -n 1; ls -lL $MODEL"
} > "$W/start_state.txt" 2>&1
# the bench files to the client (preset_agent.sh's step files; the sandbox image is the client's cached one)
say "files: bench files to $CLIENT_DIR"
mkdir -p "$CLIENT_DIR"
tar -C bench --exclude=__pycache__ -cf - agent_check task_results.py paired_tasks.py -C ../scripts realloc_counts.py \
  | tar -C "$CLIENT_DIR" -xf - || { say "files: copy failed"; echo "failed at files" > "$W/done"; exit 1; }
for r in $RUNS; do
  arm=${r%%:*} bin=${r#*:}
  if [ "$(date +%H%M)" -gt "${RUN_BY/:/}" ]; then
    say "run $arm not started, past $RUN_BY (it would not end before the rig's evening stop)"
    echo "stopped before $arm (past $RUN_BY)" > "$W/done"
    exit 1
  fi
  say "run $arm: $bin"
  env REL_BIN="$bin" "ARGS_$arm=$ARM_ARGS" "BUDGET_MIN_$arm=50" ARMS="$arm" STEPS=run \
    timeout 5400 bash $RC "$W/out/agent-$arm" > "$W/out/agent-$arm.console" 2>&1
  rc=$?
  say "run $arm: exit $rc"
  if [ "$rc" != 0 ] || ! grep -q "client arm $arm done" "$W/out/agent-$arm.console"; then
    say "run $arm did not finish (exit $rc); no later run starts"
    echo "failed at $arm (exit $rc)" > "$W/done"
    exit 1
  fi
done
say "report: ref new ref2 new2"
ARMS="ref new ref2 new2" STEPS="report collect" timeout 1800 bash $RC "$W/out/agent" > "$W/out/agent-report.console" 2>&1
echo "exit $?" > "$W/done"
{ date -Is
  rig_state "rmdir $RIGSUB 2> /dev/null; ls -d $RIGSUB 2> /dev/null || echo 'rig folder removed'"
} > "$W/end_state.txt" 2>&1
say "R279_DONE: $(cat "$W/done")"
