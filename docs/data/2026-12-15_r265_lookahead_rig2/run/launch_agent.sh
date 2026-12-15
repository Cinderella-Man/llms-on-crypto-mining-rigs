#!/usr/bin/env bash
# R265 (Q1109): the coding-agent check of Flash-Next's v5 preset as it stands against the same preset with C624's two
# draft windows in flight (LLAMA_SPEC_LOOKAHEAD=1, at the floor CAND_ENV names), through
# bench/agent_check/preset_agent.sh: four runs alternated on one rig, engine and boot, arms "pre TAG pre2 TAG2", on
# C624's tree 239a146a4 (pascal-p106-v5-lookahead), the laptop as the client with its own container prefix, client
# folders and ports. A copy of R267's launcher (docs/data/2026-12-15_r267_rs_replay_agent/run/launch_agent.sh) with
# this run's folder, names and build, and R247's port sets (PORTS 1 or 2, so a check on the other rig through the same
# client never shares them). WORK is a local folder holding repo/, a snapshot of this repository (git archive of the
# commit under test); the run's files go to WORK/agent-TAG, the client's to WORK/agent-client. RIG is the rig's ssh
# alias; the model files sit under /mnt/models on the rig.
#   WORK=... TAG=la CAND_ENV="LLAMA_SPEC_LOOKAHEAD=1" RIG=rig2 PORTS=2 DRY=1 bash launch_agent.sh
#   setsid -f nohup env WORK=... TAG=la CAND_ENV="LLAMA_SPEC_LOOKAHEAD=1" RIG=rig2 PORTS=2 bash launch_agent.sh >> <run.log> 2>&1 < /dev/null
set -uo pipefail
: "${WORK:?WORK=<a local folder with repo/>}" "${TAG:?TAG=<arm name, a-z0-9>}" "${CAND_ENV:?CAND_ENV=<NAME=VALUE ...>}" "${RIG:?RIG=rig|rig2}" "${PORTS:?PORTS=1|2}"
H=$WORK
W=$WORK/agent-$TAG
NEW=llama.cpp-20261215-239a146a4-pascal-p106-v5-lookahead
RIGSUB=/var/tmp/r265-agent-$TAG
case $PORTS in
1) RP=8282 LP=8318 PP=18818 ;;
2) RP=8283 LP=8328 PP=18828 ;;
*) echo "PORTS=1|2"; exit 1 ;;
esac
mkdir -p "$W"
cd "$H/repo" || exit 1
export ARMS="pre $TAG pre2 ${TAG}2" AGENT_BY=21:00 PREFIX=acr-r265-$TAG RIG=$RIG CLIENT=local \
  MODEL=/mnt/models/flash_next/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  DRAFT=/mnt/models/flash_next/mtp-Qwen3.8-Flash-Next-draft.gguf \
  NEW=$NEW RIGDIR=$RIGSUB OUT=$W/out RIG_PORT=$RP RELAY_PORT=$LP PROXY_PORT=$PP \
  CLIENT_DIR=$WORK/agent-client/r265-$TAG-bench \
  CLIENT_OUT=$WORK/agent-client/r265-$TAG \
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
