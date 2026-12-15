#!/usr/bin/env bash
# R263 (Q1986): the coding-agent check of Flash-Next's v5 preset as it stands on two files: the 8-bit hyper-connection
# file (FN17's retype, rebuilt byte for byte by C1237: the hyper-connection projections BF16 -> Q8_0, the router
# F32 -> F16, Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-hcq8) against the unmodified Swift GSQ-RCO Q2_0 the preset serves.
# Through bench/agent_check/preset_agent.sh: four runs alternated on one rig, engine and boot, pre (unmodified), hc8,
# pre2, hc82, on the tree eee615cdb (pascal-p106-v5-cand-b12674, the build the v5 preset runs on), the laptop as the
# client. preset_agent.sh takes one MODEL a call, so each run is its own call (ARMS=<run> MODEL=<its first shard>) into
# the same OUT, RIGDIR and CLIENT_OUT, the first with STEPS="files agent"; then one call with STEPS=report over the four
# runs. The preset's line is the same in all four runs (no ENV_ or SET_), only -m differs. A copy of R264's launcher
# (docs/data/2026-12-15_r264_hc_fused_rig1/run/launch_agent.sh) with this run's folder, names, build and files.
# WORK is a local folder holding repo/, a snapshot of this repository (git archive of the commit under test); the
# run's files go to WORK/agent-hc8, the client's to WORK/agent-client. RIG is the rig's ssh alias; MODELS the folder
# on the rig holding swift_q2_0/, swift_q2_0_hcq8/ (each with shards 1-2 and shard 3, the n-gram table, as a link) and
# the MTP draft.
#   WORK=... RIG=rig DRY=1 bash launch_agent.sh
#   setsid -f nohup env WORK=... RIG=rig bash launch_agent.sh >> <run.log> 2>&1 < /dev/null
# Ports 8282 (rig loopback), 8318 and 18818 (laptop loopback); the harness's own container prefix (from CLIENT_OUT).
set -uo pipefail
: "${WORK:?WORK=<a local folder with repo/>}" "${RIG:?RIG=rig|rig2}"
MODELS=${MODELS:-/mnt/models/flash_next}
W=$WORK/agent-hc8
NEW=llama.cpp-20261124-eee615cdb-pascal-p106-v5-cand-b12674
RIGSUB=/var/tmp/r263-agent-hc8
RP=8282 LP=8318 PP=18818
PRE=$MODELS/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf
HC8=$MODELS/swift_q2_0_hcq8/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-hcq8-00001-of-00003.gguf
RUNS="pre:$PRE hc8:$HC8 pre2:$PRE hc82:$HC8"
mkdir -p "$W"
cd "$WORK/repo" || exit 1
export AGENT_BY=21:00 RIG CLIENT=local DRAFT=$MODELS/mtp-Qwen3.8-Flash-Next-draft.gguf \
  NEW=$NEW RIGDIR=$RIGSUB OUT=$W/out RIG_PORT=$RP RELAY_PORT=$LP PROXY_PORT=$PP \
  CLIENT_DIR=$WORK/agent-client/r263-hc8-bench \
  CLIENT_OUT=$WORK/agent-client/r263-hc8
unset BIN PRESET REPORT_ARMS PREFIX ARMS MODEL STEPS
for v in $(compgen -v | grep -E '^(ENV|SET)_[a-z0-9]+$'); do unset "$v"; done
say() { echo "$(date +%H:%M:%S) $*"; }
if [ "${DRY:-0}" = 1 ]; then
  for r in $RUNS; do say "run ${r%%:*}: MODEL=${r#*:}"; done
  ARMS="pre hc8 pre2 hc82" bash bench/agent_check/preset_agent.sh
  exit $?
fi
echo $$ > "$W/driver.pid"
date -Is > "$W/launched_at"
rig_state() {
  timeout 120 ssh "$RIG" "uptime -s; ps -eo comm | grep -x -E 'llama-server|llama-bench|llama-cli' || echo 'no llama process'
    nvidia-smi --query-gpu=index,memory.used,pstate,power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader
    grep -E 'MemAvailable|SwapTotal|SwapFree' /proc/meminfo; printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'; $1"
}
{ date -Is
  rig_state "md5sum /opt/llama-builds/$NEW/bin/llama-server; df -h / | tail -n 1
    ls -lL $PRE ${PRE%-00001-of-00003.gguf}-0000[23]-of-00003.gguf $HC8 ${HC8%-00001-of-00003.gguf}-0000[23]-of-00003.gguf"
} > "$W/start_state.txt" 2>&1
steps="files agent"
for r in $RUNS; do
  arm=${r%%:*} model=${r#*:}
  say "run $arm: MODEL=$model, STEPS=$steps"
  ARMS=$arm MODEL=$model STEPS=$steps timeout 5400 bash bench/agent_check/preset_agent.sh > "$W/call-$arm.txt" 2>&1
  rc=$?
  cat "$W/call-$arm.txt"
  if [ "$rc" != 0 ] || ! grep -q "arm $arm: exit 0" "$W/call-$arm.txt"; then
    say "run $arm did not finish (call exit $rc); no later run starts"
    echo "failed at $arm (call exit $rc)" > "$W/done"
    exit 1
  fi
  steps=agent
done
say "report: pre hc8 pre2 hc82"
ARMS=pre MODEL=$PRE STEPS=report REPORT_ARMS="pre hc8 pre2 hc82" timeout 1800 bash bench/agent_check/preset_agent.sh
echo "exit $?" > "$W/done"
{ date -Is
  rig_state "ls -d $RIGSUB 2> /dev/null || echo 'rig folder removed'"
} > "$W/end_state.txt" 2>&1
