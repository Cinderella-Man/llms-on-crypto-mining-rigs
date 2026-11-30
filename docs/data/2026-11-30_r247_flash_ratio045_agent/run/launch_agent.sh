#!/usr/bin/env bash
# R247 (Q1935): the coding-agent check of Flash-Next's v5 preset as it stands (GGML_CUDA_FATTN_SPARSE_PASCAL_MIN_RATIO
# 0.45, the hop chunks and the mailbox in) against the same preset with the ratio at 0.5, through
# bench/agent_check/preset_agent.sh: four runs alternated on one rig, engine and boot, arms "pre c05 pre2 c052"
# (C1175's design), on the tree eee615cdb (pascal-p106-v5-cand-b12674, the lanes' build), the laptop as the client
# with its own container prefix, client folders and ports. The launcher of the agent checks in
# docs/data/2026-11-28_hop_speedup/ with this run's folder, names and a 4-hour timeout. WORK is a local folder holding
# repo/, a snapshot of this repository (git archive of the commit under test); the run's files go to WORK/agent-TAG,
# the client's to WORK/agent-client. RIG is the rig's ssh alias; the model files sit under /mnt/models on the rig.
#   WORK=... TAG=c05 CAND_ENV="GGML_CUDA_FATTN_SPARSE_PASCAL_MIN_RATIO=0.5" RIG=rig2 PORTS=2 DRY=1 bash launch_agent.sh
#   setsid -f nohup env WORK=... TAG=... CAND_ENV=... RIG=... PORTS=2 bash launch_agent.sh >> <run.log> 2>&1 < /dev/null
# PORTS 1 or 2 picks a port and prefix set, so two checks never share them.
set -uo pipefail
: "${WORK:?WORK=<a local folder with repo/>}" "${TAG:?TAG=<arm name, a-z0-9>}" "${CAND_ENV:?CAND_ENV=<NAME=VALUE ...>}" "${RIG:?RIG=rig|rig2}" "${PORTS:?PORTS=1|2}"
H=$WORK
W=$WORK/agent-$TAG
NEW=llama.cpp-20261124-eee615cdb-pascal-p106-v5-cand-b12674
RIGSUB=/var/tmp/r247-agent-$TAG
case $PORTS in
1) RP=8282 LP=8318 PP=18818 ;;
2) RP=8283 LP=8328 PP=18828 ;;
*) echo "PORTS=1|2"; exit 1 ;;
esac
mkdir -p "$W"
cd "$H/repo" || exit 1
export ARMS="pre $TAG pre2 ${TAG}2" AGENT_BY=21:00 PREFIX=acr-r247-$TAG RIG=$RIG CLIENT=local \
  MODEL=/mnt/models/flash_next/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  DRAFT=/mnt/models/flash_next/mtp-Qwen3.8-Flash-Next-draft.gguf \
  NEW=$NEW RIGDIR=$RIGSUB OUT=$W/out RIG_PORT=$RP RELAY_PORT=$LP PROXY_PORT=$PP \
  CLIENT_DIR=$WORK/agent-client/r247-$TAG-bench \
  CLIENT_OUT=$WORK/agent-client/r247-$TAG \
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
