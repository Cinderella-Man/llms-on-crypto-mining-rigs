#!/usr/bin/env bash
# R269 (Q2003, the rig check of upstream b13338 merged into v5, the last gate before pascal-p106-v5 moves): the
# coding-agent check of Flash-Next's v5 preset as it stands (release/flash-next-v5/settings.env) on two builds, arm
# `ref` the base pascal-p106-v5 357ead6d8 and arm `new` the candidate pascal-p106-v5-b13338 9db04e32e, each with its own
# llama-server. Through bench/agent_check/preset_agent.sh: four runs alternated on one rig and boot, ref, new, ref2,
# new2, the laptop as the client. preset_agent.sh takes one binary a call (BIN), so each run is its own call
# (ARMS=<run> BIN=<its llama-server>) into the same OUT, RIGDIR and CLIENT_OUT, the first with STEPS="files agent";
# then one call with STEPS=report over the four runs. The preset's line is the same in all four runs (no ENV_ or SET_),
# only the binary differs. A copy of R263's launcher (docs/data/2026-12-15_r263_hc8_agent_rig1/run/launch_agent.sh)
# with this run's folder, names and builds, one model and two binaries instead of two models and one binary.
# WORK is a local folder holding repo/, a snapshot of this repository (git archive of the commit under test); the
# run's files go to WORK/agent-b13338, the client's to WORK/agent-client. RIG is the rig's ssh alias; MODELS the folder
# on the rig holding swift_q2_0/ (shards 1-3) and the MTP draft; BUILDS the rig's folder of unpacked builds.
#   WORK=... RIG=rig DRY=1 bash launch_agent.sh
#   setsid -f nohup env WORK=... RIG=rig bash launch_agent.sh >> <run.log> 2>&1 < /dev/null
# Ports 8282 (rig loopback), 8318 and 18818 (laptop loopback); the harness's own container prefix (from CLIENT_OUT).
set -uo pipefail
: "${WORK:?WORK=<a local folder with repo/>}" "${RIG:?RIG=rig|rig2}"
MODELS=${MODELS:-/mnt/models/flash_next}
BUILDS=${BUILDS:-/opt/llama-builds}
W=$WORK/agent-b13338
REF_BIN=$BUILDS/llama.cpp-20261215-357ead6d8-pascal-p106-v5-land-batch4/bin/llama-server
NEW_BIN=$BUILDS/llama.cpp-20261216-9db04e32e-pascal-p106-v5-b13338/bin/llama-server
RIGSUB=/var/tmp/r269-agent-b13338
RP=8282 LP=8318 PP=18818
MODEL=$MODELS/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf
RUNS="ref:$REF_BIN new:$NEW_BIN ref2:$REF_BIN new2:$NEW_BIN"
mkdir -p "$W"
cd "$WORK/repo" || exit 1
export AGENT_BY=21:00 RIG CLIENT=local DRAFT=$MODELS/mtp-Qwen3.8-Flash-Next-draft.gguf MODEL \
  RIGDIR=$RIGSUB OUT=$W/out RIG_PORT=$RP RELAY_PORT=$LP PROXY_PORT=$PP \
  CLIENT_DIR=$WORK/agent-client/r269-b13338-bench \
  CLIENT_OUT=$WORK/agent-client/r269-b13338
unset BIN NEW PRESET REPORT_ARMS PREFIX ARMS STEPS
for v in $(compgen -v | grep -E '^(ENV|SET)_[a-z0-9]+$'); do unset "$v"; done
say() { echo "$(date +%H:%M:%S) $*"; }
if [ "${DRY:-0}" = 1 ]; then
  for r in $RUNS; do
    arm=${r%%:*}
    say "run $arm: BIN=${r#*:}"
    ARMS=$arm BIN=${r#*:} bash bench/agent_check/preset_agent.sh || exit 1
  done
  exit 0
fi
echo $$ > "$W/driver.pid"
date -Is > "$W/launched_at"
rig_state() {
  timeout 120 ssh "$RIG" "uptime -s; ps -eo comm | grep -x -E 'llama-server|llama-bench|llama-cli' || echo 'no llama process'
    nvidia-smi --query-gpu=index,memory.used,pstate,power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader
    grep -E 'MemAvailable|SwapTotal|SwapFree' /proc/meminfo; printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'; $1"
}
{ date -Is
  rig_state "md5sum $REF_BIN $NEW_BIN; df -h / | tail -n 1
    ls -lL $MODEL ${MODEL%-00001-of-00003.gguf}-0000[23]-of-00003.gguf $DRAFT"
} > "$W/start_state.txt" 2>&1
steps="files agent"
for r in $RUNS; do
  arm=${r%%:*} bin=${r#*:}
  say "run $arm: BIN=$bin, STEPS=$steps"
  ARMS=$arm BIN=$bin STEPS=$steps timeout 5400 bash bench/agent_check/preset_agent.sh > "$W/call-$arm.txt" 2>&1
  rc=$?
  cat "$W/call-$arm.txt"
  if [ "$rc" != 0 ] || ! grep -q "arm $arm: exit 0" "$W/call-$arm.txt"; then
    say "run $arm did not finish (call exit $rc); no later run starts"
    echo "failed at $arm (call exit $rc)" > "$W/done"
    exit 1
  fi
  steps=agent
done
say "report: ref new ref2 new2"
ARMS=ref BIN=$REF_BIN STEPS=report REPORT_ARMS="ref new ref2 new2" timeout 1800 bash bench/agent_check/preset_agent.sh
echo "exit $?" > "$W/done"
{ date -Is
  rig_state "ls -d $RIGSUB 2> /dev/null || echo 'rig folder removed'"
} > "$W/end_state.txt" 2>&1
