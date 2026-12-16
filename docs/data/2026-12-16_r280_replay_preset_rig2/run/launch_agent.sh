#!/usr/bin/env bash
# R280 (Q2029): the coding-agent check of Flash-Next's v5 preset as it stands (eleven changes) against the same preset
# with upstream's replay rollback (LLAMA_RS_REPLAY=1), through bench/agent_check/preset_agent.sh: four runs alternated
# on one rig, engine and boot (ref, rp, ref2, rp2), on pascal-p106-v5 9db04e32e (upstream b13338 merged), the
# operator's machine as the client with its own container prefix, client folders and ports. R273's launcher
# (docs/data/2026-12-16_r273_fast_host_input_rig2/run/launch_agent.sh) with this run's folder, names, ports and arms.
# WORK is a local folder holding repo/, a snapshot of this repository (git archive of the commit under test); the
# run's files go to WORK/agent, the client's to WORK/agent-client. RIG is the rig's ssh alias; MODELS the folder on the
# rig holding swift_q2_0/ (shards 1-3) and the MTP draft; BUILDS the rig's folder of unpacked builds.
#   WORK=... RIG=rig2 DRY=1 bash launch_agent.sh
#   setsid -f nohup env WORK=... RIG=rig2 bash launch_agent.sh >> <run.log> 2>&1 < /dev/null
# Arms (ARMS, default "ref rp ref2 rp2"):
#   ref*  the preset unchanged
#   rp*   LLAMA_RS_REPLAY=1 (appended to the preset's PRESET_ENV, which lacks it)
# Ports 8288 (rig loopback), 8378 and 18878 (operator loopback): not R273's set (8286, 8358, 18858) nor R276's (8287,
# 8368, 18868, run from the same client on the other rig at the same time), so the two checks never share them.
set -uo pipefail
: "${WORK:?WORK=<a local folder with repo/>}" "${RIG:?RIG=rig|rig2}"
MODELS=${MODELS:-/mnt/models/flash_next}
BUILDS=${BUILDS:-/opt/llama-builds}
H=$WORK
W=$WORK/agent
NEW=llama.cpp-20261216-9db04e32e-pascal-p106-v5-b13338
RIGSUB=/var/tmp/r280-agent
RP=8288 LP=8378 PP=18878
REPLAY="LLAMA_RS_REPLAY=1"
mkdir -p "$W"
cd "$H/repo" || exit 1
export ARMS=${ARMS:-ref rp ref2 rp2} AGENT_BY=${AGENT_BY:-21:00} PREFIX=acr-r280 RIG=$RIG CLIENT=local \
  MODEL=$MODELS/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  DRAFT=$MODELS/mtp-Qwen3.8-Flash-Next-draft.gguf \
  NEW=$NEW RIGDIR=$RIGSUB OUT=$W/out RIG_PORT=$RP RELAY_PORT=$LP PROXY_PORT=$PP \
  CLIENT_DIR=$WORK/agent-client/r280-bench \
  CLIENT_OUT=$WORK/agent-client/r280 \
  STEPS="files agent report"
for v in $(compgen -v | grep -E '^(ENV|SET)_[a-z0-9]+$'); do unset "$v"; done
for a in $ARMS; do
  case $a in
    rp*) export "ENV_$a=$REPLAY" ;;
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
