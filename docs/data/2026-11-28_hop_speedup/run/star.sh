#!/usr/bin/env bash
# The star all-reduce through pinned host memory on the rig (2026-11-28, registry Q996): bench/star_allreduce, every
# card a persistent kernel, the host summing, against NCCL's ring (run/allreduce.sh). Arms, each one process:
#   s9     all nine cards, 4 blocks a card
#   s9k1   all nine cards, 1 block a card
#   s9k5   all nine cards, 5 blocks a card (one per SM of a P106)
#   s4     cards 0-3 (one switch), 4 blocks
#   s2     cards 3 and 4 (a switch to the chipset card), 4 blocks
# Sizes per card: 5,120 B (one token's 2,560 values in BF16), 20,480 (a four-token verify pass), 81,920, 327,680 (a
# 64-token micro-batch) and 1,310,720 (a 256-token micro-batch), sent as F32 values.
# Run from a machine that runs only ssh and tar. Env: RIG, BIN (local star_allreduce), OUT (local folder), RDIR (rig
# folder, default /var/tmp/star, removed at the end), ARMS (default all), ROUNDS (default 2000).
set -uo pipefail
: "${RIG:?}" "${BIN:?}" "${OUT:?}"
RDIR=${RDIR:-/var/tmp/star}
ARMS=${ARMS:-s9 s9k1 s9k5 s4 s2}
ROUNDS=${ROUNDS:-2000}
mkdir -p "$OUT"
log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/console.txt"; }
log "idle check"
timeout 60 ssh "$RIG" "ps -eo comm | grep -x -E 'llama-server|llama-bench|llama-cli|all_reduce_perf|star_allreduce' && echo NOT_IDLE || echo idle
  nvidia-smi --query-gpu=index,memory.used,clocks.sm --format=csv,noheader; grep MemAvailable /proc/meminfo
  printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'" > "$OUT/start_state.txt" 2>&1
cat "$OUT/start_state.txt"
grep -q NOT_IDLE "$OUT/start_state.txt" && { log "the rig is not idle: stop"; exit 1; }
timeout 300 ssh "$RIG" "rm -rf $RDIR && mkdir -p $RDIR/out && cat > $RDIR/star_allreduce && chmod +x $RDIR/star_allreduce && md5sum $RDIR/star_allreduce" < "$BIN" | tee "$OUT/md5_rig.txt" || exit 1
for arm in $ARMS; do
  case $arm in
    s9) C=0,1,2,3,4,5,6,7,8; K=4 ;;
    s9k1) C=0,1,2,3,4,5,6,7,8; K=1 ;;
    s9k5) C=0,1,2,3,4,5,6,7,8; K=5 ;;
    s4) C=0,1,2,3; K=4 ;;
    s2) C=3,4; K=4 ;;
    *) log "unknown arm $arm"; continue ;;
  esac
  log "arm $arm: cards $C, $K blocks a card"
  timeout 600 ssh "$RIG" "cd $RDIR && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C timeout 500 ./star_allreduce -k $K -r $ROUNDS \
    > out/$arm.csv 2> out/$arm.err; echo exit \$?; cat out/$arm.csv" 2>&1 | tee -a "$OUT/console.txt"
done
log "collect, clean up"
timeout 300 ssh "$RIG" "tar -C $RDIR -cf - out" | tar -C "$OUT" -xf - || exit 1
timeout 60 ssh "$RIG" "rm -rf $RDIR; ps -eo comm | grep -x star_allreduce || echo 'none left'
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'" > "$OUT/end_state.txt" 2>&1
cat "$OUT/end_state.txt"
log "done"
