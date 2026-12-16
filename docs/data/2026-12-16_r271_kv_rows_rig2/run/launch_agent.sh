#!/usr/bin/env bash
# R271 (Q2012): the coding-agent check of Flash-Next's v5 preset as it stands against the same preset with upstream
# b13338's attention through K/V row lists (LLAMA_KV_ROWS=1, which needs the fork's three k-pool device switches off)
# and, as the third arm, the k-pool switches off without the row lists, through bench/agent_check/preset_agent.sh: runs
# alternated on one rig, engine and boot, on the upstream-b13338 candidate (pascal-p106-v5-b13338, 9db04e32e), the
# operator's machine as the client with its own container prefix, client folders and ports. R267's launcher
# (docs/data/2026-12-15_r267_rs_replay_agent/run/launch_agent.sh) with this run's folder, names, build, ports and arms.
# WORK is a local folder holding repo/, a snapshot of this repository (git archive of the commit under test); the
# run's files go to WORK/agent, the client's to WORK/agent-client. RIG is the rig's ssh alias; the model files sit
# under /mnt/models on the rig.
#   WORK=... RIG=rig2 DRY=1 bash launch_agent.sh
#   setsid -f nohup env WORK=... RIG=rig2 bash launch_agent.sh >> <run.log> 2>&1 < /dev/null
# Arms (ARMS, default "pre rows kp0 kp02 rows2 pre2"):
#   pre*   the preset unchanged
#   rows*  LLAMA_KV_ROWS=1 LLAMA_QSA_KPOOL_DEV=0 LLAMA_QSA_KPOOL_STAGE=0 LLAMA_QSA_POOL_MASK_DEV=0
#   kp0*   LLAMA_QSA_KPOOL_DEV=0 LLAMA_QSA_KPOOL_STAGE=0 LLAMA_QSA_POOL_MASK_DEV=0
# preset_agent.sh replaces each named variable of the preset's PRESET_ENV with the arm's value, or appends it.
# Ports 8285 (rig loopback), 8348 and 18848 (operator loopback): not R269's set (8282, 8318, 18818) nor R267's (8284,
# 8338, 18838), so a check on the other rig through the same client never shares them.
# Not run on 2026-12-16: the row lists turned themselves off on the P106 (no CUDA kernel for them on compute 6.1), so
# rows and kp0 run the same graph, and the deep lane already classed both a loss (README.md). Ready for a check of the
# k-pool tables off, if one is wanted.
set -uo pipefail
: "${WORK:?WORK=<a local folder with repo/>}" "${RIG:?RIG=rig|rig2}"
H=$WORK
W=$WORK/agent
NEW=llama.cpp-20261216-9db04e32e-pascal-p106-v5-b13338
RIGSUB=/var/tmp/r271-agent
RP=8285 LP=8348 PP=18848
KP0="LLAMA_QSA_KPOOL_DEV=0 LLAMA_QSA_KPOOL_STAGE=0 LLAMA_QSA_POOL_MASK_DEV=0"
ROWS="LLAMA_KV_ROWS=1 $KP0"
mkdir -p "$W"
cd "$H/repo" || exit 1
export ARMS=${ARMS:-pre rows kp0 kp02 rows2 pre2} AGENT_BY=21:00 PREFIX=acr-r271 RIG=$RIG CLIENT=local \
  MODEL=/mnt/models/flash_next/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  DRAFT=/mnt/models/flash_next/mtp-Qwen3.8-Flash-Next-draft.gguf \
  NEW=$NEW RIGDIR=$RIGSUB OUT=$W/out RIG_PORT=$RP RELAY_PORT=$LP PROXY_PORT=$PP \
  CLIENT_DIR=$WORK/agent-client/r271-bench \
  CLIENT_OUT=$WORK/agent-client/r271 \
  STEPS="files agent report"
for a in $ARMS; do
  case $a in
    rows*) export "ENV_$a=$ROWS" ;;
    kp0*) export "ENV_$a=$KP0" ;;
  esac
done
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
timeout 18000 bash bench/agent_check/preset_agent.sh
echo "exit $?" > "$W/done"
{ date -Is
  timeout 120 ssh "$RIG" "ps -eo comm | grep -x -E 'llama-server|llama-bench|llama-cli' || echo 'no llama process'
    nvidia-smi --query-gpu=index,memory.used,pstate,power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader
    grep -E 'MemAvailable|SwapTotal|SwapFree' /proc/meminfo; printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'
    ls -d $RIGSUB 2> /dev/null || echo 'rig folder removed'"
} > "$W/end_state.txt" 2>&1
