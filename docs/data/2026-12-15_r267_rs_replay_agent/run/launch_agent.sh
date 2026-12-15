#!/usr/bin/env bash
# R267 (Q1852): the coding-agent check of Flash-Next's v5 preset as it stands against the same preset with
# LLAMA_RS_REPLAY=1 (upstream's replay of the accepted draft tokens instead of a recurrent-state copy for each drafted
# token), through bench/agent_check/preset_agent.sh: four runs alternated on one rig, engine and boot, arms
# "pre rsr pre2 rsr2", on C1119's tree 5a1238905 (pascal-p106-v5-rs-replay), the laptop as the client with its own
# container prefix, client folders and ports. A copy of R247's launcher
# (docs/data/2026-11-30_r247_flash_ratio045_agent/run/launch_agent.sh) with this run's folder, names, build and
# ports. WORK is a local folder holding repo/, a snapshot of this repository (git archive of the commit under test);
# the run's files go to WORK/agent-TAG, the client's to WORK/agent-client. RIG is the rig's ssh alias; the model
# files sit under /mnt/models on the rig.
#   WORK=... TAG=rsr CAND_ENV="LLAMA_RS_REPLAY=1" RIG=rig2 DRY=1 bash launch_agent.sh
#   setsid -f nohup env WORK=... TAG=rsr CAND_ENV="LLAMA_RS_REPLAY=1" RIG=rig2 bash launch_agent.sh >> <run.log> 2>&1 < /dev/null
# Ports 8284 (rig loopback), 8338 and 18838 (laptop loopback): not R247's sets (8318/18818, 8328/18828) nor R248's
# (8308/18808), so a check on rig 1 through the same client never shares them.
set -uo pipefail
: "${WORK:?WORK=<a local folder with repo/>}" "${TAG:?TAG=<arm name, a-z0-9>}" "${CAND_ENV:?CAND_ENV=<NAME=VALUE ...>}" "${RIG:?RIG=rig|rig2}"
H=$WORK
W=$WORK/agent-$TAG
NEW=llama.cpp-20261215-5a1238905-pascal-p106-v5-rs-replay
RIGSUB=/var/tmp/r267-agent-$TAG
RP=8284 LP=8338 PP=18838
mkdir -p "$W"
cd "$H/repo" || exit 1
export ARMS="pre $TAG pre2 ${TAG}2" AGENT_BY=21:00 PREFIX=acr-r267-$TAG RIG=$RIG CLIENT=local \
  MODEL=/mnt/models/flash_next/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  DRAFT=/mnt/models/flash_next/mtp-Qwen3.8-Flash-Next-draft.gguf \
  NEW=$NEW RIGDIR=$RIGSUB OUT=$W/out RIG_PORT=$RP RELAY_PORT=$LP PROXY_PORT=$PP \
  CLIENT_DIR=$WORK/agent-client/r267-$TAG-bench \
  CLIENT_OUT=$WORK/agent-client/r267-$TAG \
  STEPS="files agent report"
export "ENV_$TAG=$CAND_ENV" "ENV_${TAG}2=$CAND_ENV"
unset BIN PRESET REPORT_ARMS
if [ "${DRY:-0}" = 1 ]; then
  bash bench/agent_check/preset_agent.sh
  exit $?
fi
echo $$ > "$W/driver.pid"
date -Is > "$W/launched_at"
{ date -Is
  timeout 120 ssh "$RIG" "uptime -s; ps -eo comm | grep -x -E 'llama-server|llama-bench|llama-cli' || echo 'no llama process'
    nvidia-smi --query-gpu=index,memory.used,pstate,power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader
    grep -E 'MemAvailable|SwapTotal|SwapFree' /proc/meminfo; md5sum /opt/llama-builds/$NEW/bin/llama-server
    printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'; df -h / | tail -n 1"
} > "$W/start_state.txt" 2>&1
timeout 14400 bash bench/agent_check/preset_agent.sh
echo "exit $?" > "$W/done"
{ date -Is
  timeout 120 ssh "$RIG" "ps -eo comm | grep -x -E 'llama-server|llama-bench|llama-cli' || echo 'no llama process'
    nvidia-smi --query-gpu=index,memory.used,pstate,power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader
    grep -E 'MemAvailable|SwapTotal|SwapFree' /proc/meminfo; printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'
    ls -d $RIGSUB 2> /dev/null || echo 'rig folder removed'"
} > "$W/end_state.txt" 2>&1
