#!/usr/bin/env bash
# R273 (Q2014): the coding-agent check of Flash-Next's v5 preset as it stands against the same preset with upstream
# b13338's asynchronous host-input copy (GGML_SCHED_FAST_HOST_INPUT=1), through bench/agent_check/preset_agent.sh:
# four runs alternated on one rig, engine and boot (pre, fast, pre2, fast2), on the upstream-b13338 candidate
# (pascal-p106-v5-b13338, 9db04e32e), the operator's machine as the client with its own container prefix, client
# folders and ports. R271's launcher (docs/data/2026-12-16_r271_kv_rows_rig2/run/launch_agent.sh) with this run's
# folder, names, ports and arms.
# WORK is a local folder holding repo/, a snapshot of this repository (git archive of the commit under test); the
# run's files go to WORK/agent, the client's to WORK/agent-client. RIG is the rig's ssh alias; MODELS the folder on the
# rig holding swift_q2_0/ (shards 1-3) and the MTP draft; BUILDS the rig's folder of unpacked builds.
#   WORK=... RIG=rig2 DRY=1 bash launch_agent.sh
#   setsid -f nohup env WORK=... RIG=rig2 bash launch_agent.sh >> <run.log> 2>&1 < /dev/null
# Arms (ARMS, default "pre fast pre2 fast2"):
#   pre*   the preset unchanged
#   fast*  GGML_SCHED_FAST_HOST_INPUT=1 (appended to the preset's PRESET_ENV, which lacks it)
# Ports 8286 (rig loopback), 8358 and 18858 (operator loopback): not R269's set (8282, 8318, 18818), R267's (8284,
# 8338, 18838) nor R271's (8285, 8348, 18848), so a check on the other rig through the same client never shares them.
set -uo pipefail
: "${WORK:?WORK=<a local folder with repo/>}" "${RIG:?RIG=rig|rig2}"
MODELS=${MODELS:-/mnt/models/flash_next}
BUILDS=${BUILDS:-/opt/llama-builds}
H=$WORK
W=$WORK/agent
NEW=llama.cpp-20261216-9db04e32e-pascal-p106-v5-b13338
RIGSUB=/var/tmp/r273-agent
RP=8286 LP=8358 PP=18858
FAST="GGML_SCHED_FAST_HOST_INPUT=1"
mkdir -p "$W"
cd "$H/repo" || exit 1
export ARMS=${ARMS:-pre fast pre2 fast2} AGENT_BY=21:00 PREFIX=acr-r273 RIG=$RIG CLIENT=local \
  MODEL=$MODELS/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  DRAFT=$MODELS/mtp-Qwen3.8-Flash-Next-draft.gguf \
  NEW=$NEW RIGDIR=$RIGSUB OUT=$W/out RIG_PORT=$RP RELAY_PORT=$LP PROXY_PORT=$PP \
  CLIENT_DIR=$WORK/agent-client/r273-bench \
  CLIENT_OUT=$WORK/agent-client/r273 \
  STEPS="files agent report"
for v in $(compgen -v | grep -E '^(ENV|SET)_[a-z0-9]+$'); do unset "$v"; done
for a in $ARMS; do
  case $a in
    fast*) export "ENV_$a=$FAST" ;;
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
    grep -E 'MemAvailable|SwapTotal|SwapFree' /proc/meminfo; md5sum $BUILDS/$NEW/bin/llama-server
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
