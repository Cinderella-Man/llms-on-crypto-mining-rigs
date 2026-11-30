#!/usr/bin/env bash
# Q996's S, part (b) (row R253, 2026-11-30): how much of a tensor-split token on nine P106-090 cards is the host.
# Qwen3.6-35B-A3B Q4_K_M generation (tg32, the 2026-11-28 run's test, and tg256, long enough for a card log) in
# layer split and tensor split, each with CUDA graphs on (the build's default) and off (GGML_CUDA_DISABLE_GRAPHS=1).
# The same build and arguments as 2026-11-28's run/tensor_bench.sh (Q1950): fork pascal-p106-v5-tp-drmshare
# 41d48f303 linked with NCCL 2.32.6, -ngl 99 -fa 1 -lm dio -ts 1/1/1/1/1/1/1/1/1, fused GDN steps off, the all-reduce
# through NCCL with NCCL_BUFFSIZE=1048576; -p 0 (no prompt tests). While each arm runs, nvidia-smi logs every card's
# utilization once a second (the share of the second in which a kernel ran on it); llama-bench --progress marks when
# each generation run starts, and both its outputs are time-stamped, so run/host_share.py takes each card's busy
# share over tg256's three timed runs alone. The logger is one more process on the rig's two-core host (one query of
# nine cards a second).
# Arms, each one process (one model load), REPS repetitions of each test:
#   layer     -sm layer
#   tensor    -sm tensor
#   tensorng  -sm tensor, GGML_CUDA_DISABLE_GRAPHS=1
#   layerng   -sm layer,  GGML_CUDA_DISABLE_GRAPHS=1
# Run from a machine that runs only ssh and tar. Env: RIG, BENCH_BIN (local llama-bench of that build), MODEL (the
# GGUF on the rig), OUT (local folder), RDIR (rig folder, default /var/tmp/tensor-host, removed at the end), TS, TG
# (default 32,256), REPS (default 3), ARMS (default "layer tensor tensorng layerng"), CARDLOG (default 1; 0 runs the
# arms without the card log, to price the logger itself).
set -uo pipefail
: "${RIG:?}" "${BENCH_BIN:?}" "${MODEL:?}" "${OUT:?}"
RDIR=${RDIR:-/var/tmp/tensor-host}
TS=${TS:-1/1/1/1/1/1/1/1/1}
TG=${TG:-32,256}
REPS=${REPS:-3}
ARMS=${ARMS:-layer tensor tensorng layerng}
CARDLOG=${CARDLOG:-1}
mkdir -p "$OUT"
log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/console.txt"; }

log "idle check"
timeout 60 ssh "$RIG" "ps -eo comm | grep -x -E 'llama-server|llama-bench|llama-cli|test-backend-op' && echo NOT_IDLE || echo idle
  nvidia-smi --query-gpu=index,memory.used,clocks.sm --format=csv,noheader; grep MemAvailable /proc/meminfo
  printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'" > "$OUT/start_state.txt" 2>&1
cat "$OUT/start_state.txt"
grep -q NOT_IDLE "$OUT/start_state.txt" && { log "the rig is not idle: stop"; exit 1; }
timeout 600 ssh "$RIG" "rm -rf $RDIR && mkdir -p $RDIR/out && cat > $RDIR/llama-bench && chmod +x $RDIR/llama-bench && md5sum $RDIR/llama-bench" < "$BENCH_BIN" | tee "$OUT/md5_rig.txt" || exit 1

# time-stamps every line of stdin (epoch seconds) into file $1
stamp='ts() { while IFS= read -r l; do printf "%s %s\n" "$(date +%s.%N)" "$l"; done > "$1"; }'
for arm in $ARMS; do
  case $arm in
    layer) A="-sm layer"; E="" ;;
    tensor) A="-sm tensor"; E="" ;;
    tensorng) A="-sm tensor"; E="GGML_CUDA_DISABLE_GRAPHS=1" ;;
    layerng) A="-sm layer"; E="GGML_CUDA_DISABLE_GRAPHS=1" ;;
    *) log "unknown arm $arm"; continue ;;
  esac
  if [ "$CARDLOG" = 1 ]; then
    LOGGER="nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,clocks.sm,pstate --format=csv,noheader -l 1 > out/$arm.gpu.csv 2>&1 &"
  else
    LOGGER="sleep 7200 &"  # no card log; a stand-in for the kill below
  fi
  log "arm $arm: $A ${E:-(no extra variable)}, card log $CARDLOG"
  timeout 1800 ssh "$RIG" "cd $RDIR && $stamp
    $LOGGER
    smi=\$!
    date +%s.%N > out/$arm.t0
    env LLAMA_GDN_FUSE=0 GGML_CUDA_GDN_FUSE=0 NCCL_DEBUG=WARN NCCL_BUFFSIZE=1048576 $E \
      ./llama-bench -m $MODEL -ngl 99 -fa 1 -lm dio -ts $TS $A -p 0 -n $TG -r $REPS -o md --progress \
      > >(ts out/$arm.md) 2> >(ts out/$arm.err)
    rc=\$?
    date +%s.%N > out/$arm.t1
    sleep 2; kill \$smi
    echo exit \$rc; grep -E '\| *tg' out/$arm.md | cut -d' ' -f2-; grep -iE 'nccl version|out of memory|error' out/$arm.err | head -4" \
    2>&1 | tee -a "$OUT/console.txt"
done

log "collect, clean up"
timeout 300 ssh "$RIG" "tar -C $RDIR -cf - out" | tar -C "$OUT" -xf - || exit 1
timeout 60 ssh "$RIG" "rm -rf $RDIR; ps -eo comm | grep -x -E 'llama-bench|nvidia-smi' || echo 'no llama-bench, no logger'
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'" > "$OUT/end_state.txt" 2>&1
cat "$OUT/end_state.txt"
log "done"
