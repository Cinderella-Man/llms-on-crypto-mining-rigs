#!/bin/bash
# One arm of the Strata-on-P106 feasibility runs on the quality machine: Strata's main engine through its line protocol
# (run_strata.py), with the arm's environment and engine arguments. Holds ${LOCK:-$WORK/.lock}  while
# it runs, and a RAM watchdog (kills the engine under 6 GiB of MemAvailable).
#   arm.sh LABEL EXE "ENV=... ENV2=..." "SIZES" GEN -- <engine args>
# Results: $WORK/runs/<LABEL>/ (results.jsonl, engine.err, mem.tsv, summary.txt, env.txt).
set -u
label=${1:?}; exe=${2:?}; envs=${3:-}; sizes=${4:-512:1,4096:1}; gen=${5:-128}; shift 5; [ "${1:-}" = -- ] && shift
B=${WORK:?WORK=<a work folder on a fast disk>}
R=$B/runs/$label; rm -rf "$R"; mkdir -p "$R"
until mkdir ${LOCK:-$WORK/.lock} 2>/dev/null; do sleep 15; done
echo "strata-p106 (Strata on nine P106, feasibility) $(date +%F_%T) $label" > ${LOCK:-$WORK/.lock}/owner
cleanup() { rm -rf ${LOCK:-$WORK/.lock}; kill $WD 2>/dev/null; }
trap cleanup EXIT
{ echo "label $label"; echo "exe $exe $(sha256sum "$exe" | cut -c1-12)"; echo "env $envs"; echo "args $*"; date
  head -n 1 /proc/driver/nvidia/version; nvidia-smi --query-gpu=index,pci.bus_id,memory.used --format=csv,noheader; free -g | head -n 2; } > "$R/env.txt" 2>&1
( while :; do a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [ "$a" -lt 6 ] && { echo "$(date +%T) WATCHDOG: $a GiB available, engine killed"; pkill -9 -x strata; }
    sleep 2; done ) > "$R/watchdog.log" 2>&1 &
WD=$!
(
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  for e in $envs; do export "$e"; done
  export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:/usr/local/cuda-12.9/targets/x86_64-linux/lib
  ulimit -l unlimited
  # CAP=3G: the driver and the engine inside a memory cgroup of that size with no swap (the rig's host, est.)
  PRE=""; [ -n "${CAP:-}" ] && PRE="systemd-run --scope --quiet --unit=strata-p106-$label -p MemoryMax=$CAP -p MemorySwapMax=0 --"
  # CPUS=0,1: the driver and the engine on those CPUs only (the rig's two-core Celeron, est.)
  [ -n "${CPUS:-}" ] && PRE="$PRE taskset -c $CPUS"
  timeout 3600 $PRE python3 -I $B/run/run_strata.py "$R" "$exe" ${IDS:?IDS=<a file of comma-separated token ids of real text>} --sizes "$sizes" --gen "$gen" -- "$@"
) > "$R/out.txt" 2>&1
echo "exit $?" >> "$R/out.txt"
