#!/usr/bin/env bash
# One NCCL all-reduce, and one send and receive between two cards, on nine P106-090 cards (2026-11-28, registry Q996
# and Q1940): the time tensor split would pay 96 times a pass. The cards have no peer-to-peer, so NCCL moves the data
# through host memory (its shared memory transport); four cards behind each ASM1184e switch share its PCIe 1.0 x1 uplink.
# Tools: NVIDIA's nccl-tests (all_reduce_perf, sendrecv_perf; https://github.com/NVIDIA/nccl-tests, BSD licence), built
# with MPI=0 against a static NCCL 2.32.6 for compute 6.1 (NCCL_HOME holding nccl.h, nccl_device.h and libnccl.a;
# CUDARTLIB=cudart_static; NVCC_GENCODE="-gencode=arch=compute_61,code=sm_61"), so the rig needs only the driver.
# Sizes of interest, 2,560 values a token: 5,120 B (one token in BF16), 20,480 B (a four-token verify pass), 327,680 B
# (a 64-token micro-batch), 1,310,720 B (a 256-token micro-batch).
# Arms, each one process (cards by PCI order; card 4 sits on a chipset root port, cards 0-3 and 5-8 behind two switches):
#   ar9       all_reduce_perf over the nine cards, BF16, 4 KiB to 4 MiB
#   ar9f32    the same in F32
#   ar9graph  the same as ar9, each batch of iterations launched as a CUDA graph (-G), as the engine launches
#   ar4       all_reduce_perf over cards 0-3 (one switch), BF16
#   ar9def    ar9 with NCCL's default buffer size and channel count (the other arms use the hop lane's 1 MiB and 2)
#   sr01      sendrecv_perf, cards 0 and 1 (inside one switch)
#   sr34      sendrecv_perf, cards 3 and 4 (a switch to the chipset card)
#   sr05      sendrecv_perf, cards 0 and 5 (across the two switches)
# NCCL's latency settings, each an ar9 with one change (run as ARMS="ar9 arLL arLL128 arSimple arTree arTreeLL arMemcpy
# arCh1 sr34 sr34memcpy" on 2026-11-28):
#   arLL      NCCL_PROTO=LL (8-byte flag+data stores, the low-latency protocol)
#   arLL128   NCCL_PROTO=LL128
#   arSimple  NCCL_PROTO=Simple
#   arTree    NCCL_ALGO=Tree (inside one machine a chain)
#   arTreeLL  NCCL_ALGO=Tree NCCL_PROTO=LL
#   arMemcpy  NCCL_SHM_USE_CUDA_MEMCPY=1: the shared memory transport moves data with the cards' copy engines
#   arCh1     NCCL_MAX_NCHANNELS=1 (one channel instead of two)
#   sr34memcpy sr34 with NCCL_SHM_USE_CUDA_MEMCPY=1
# Run from a machine that runs only ssh and tar. Env: RIG, BIN_DIR (local folder holding both binaries), OUT (local
# folder), RDIR (rig folder, default /var/tmp/allreduce, removed at the end), ARMS (default all), ITERS (default 50).
set -uo pipefail
: "${RIG:?}" "${BIN_DIR:?}" "${OUT:?}"
RDIR=${RDIR:-/var/tmp/allreduce}
ARMS=${ARMS:-ar9 ar9f32 ar9graph ar4 ar9def sr01 sr34 sr05}
ITERS=${ITERS:-50}
mkdir -p "$OUT"
log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/console.txt"; }

log "idle check"
timeout 60 ssh "$RIG" "ps -eo comm | grep -x -E 'llama-server|llama-bench|llama-cli|all_reduce_perf|sendrecv_perf' && echo NOT_IDLE || echo idle
  nvidia-smi --query-gpu=index,pci.bus_id,memory.used,clocks.sm --format=csv,noheader; grep MemAvailable /proc/meminfo
  printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'" > "$OUT/start_state.txt" 2>&1
cat "$OUT/start_state.txt"
grep -q NOT_IDLE "$OUT/start_state.txt" && { log "the rig is not idle: stop"; exit 1; }
for b in all_reduce_perf sendrecv_perf; do
  timeout 600 ssh "$RIG" "mkdir -p $RDIR/out && cat > $RDIR/$b && chmod +x $RDIR/$b && md5sum $RDIR/$b" < "$BIN_DIR/$b" \
    | tee -a "$OUT/md5_rig.txt" || exit 1
done

SMALL="NCCL_BUFFSIZE=1048576 NCCL_MAX_NCHANNELS=2"
for arm in $ARMS; do
  E="$SMALL"
  case $arm in
    ar9) C=0,1,2,3,4,5,6,7,8; X="./all_reduce_perf -g 9 -b 4K -e 4M -f 2 -d bfloat16" ;;
    ar9f32) C=0,1,2,3,4,5,6,7,8; X="./all_reduce_perf -g 9 -b 4K -e 4M -f 2 -d float" ;;
    ar9graph) C=0,1,2,3,4,5,6,7,8; X="./all_reduce_perf -g 9 -b 4K -e 4M -f 2 -d bfloat16 -G 10" ;;
    ar4) C=0,1,2,3; X="./all_reduce_perf -g 4 -b 4K -e 4M -f 2 -d bfloat16" ;;
    ar9def) C=0,1,2,3,4,5,6,7,8; E=""; X="./all_reduce_perf -g 9 -b 4K -e 4M -f 2 -d bfloat16" ;;
    sr01) C=0,1; X="./sendrecv_perf -g 2 -b 4K -e 4M -f 2 -d bfloat16" ;;
    sr34) C=3,4; X="./sendrecv_perf -g 2 -b 4K -e 4M -f 2 -d bfloat16" ;;
    sr05) C=0,5; X="./sendrecv_perf -g 2 -b 4K -e 4M -f 2 -d bfloat16" ;;
    arLL) C=0,1,2,3,4,5,6,7,8; X="./all_reduce_perf -g 9 -b 4K -e 4M -f 2 -d bfloat16"; E="$SMALL NCCL_PROTO=LL" ;;
    arLL128) C=0,1,2,3,4,5,6,7,8; X="./all_reduce_perf -g 9 -b 4K -e 4M -f 2 -d bfloat16"; E="$SMALL NCCL_PROTO=LL128" ;;
    arSimple) C=0,1,2,3,4,5,6,7,8; X="./all_reduce_perf -g 9 -b 4K -e 4M -f 2 -d bfloat16"; E="$SMALL NCCL_PROTO=Simple" ;;
    arTree) C=0,1,2,3,4,5,6,7,8; X="./all_reduce_perf -g 9 -b 4K -e 4M -f 2 -d bfloat16"; E="$SMALL NCCL_ALGO=Tree" ;;
    arTreeLL) C=0,1,2,3,4,5,6,7,8; X="./all_reduce_perf -g 9 -b 4K -e 4M -f 2 -d bfloat16"; E="$SMALL NCCL_ALGO=Tree NCCL_PROTO=LL" ;;
    arMemcpy) C=0,1,2,3,4,5,6,7,8; X="./all_reduce_perf -g 9 -b 4K -e 4M -f 2 -d bfloat16"; E="$SMALL NCCL_SHM_USE_CUDA_MEMCPY=1" ;;
    arCh1) C=0,1,2,3,4,5,6,7,8; X="./all_reduce_perf -g 9 -b 4K -e 4M -f 2 -d bfloat16"; E="NCCL_BUFFSIZE=1048576 NCCL_MAX_NCHANNELS=1" ;;
    sr34memcpy) C=3,4; X="./sendrecv_perf -g 2 -b 4K -e 4M -f 2 -d bfloat16"; E="$SMALL NCCL_SHM_USE_CUDA_MEMCPY=1" ;;
    *) log "unknown arm $arm"; continue ;;
  esac
  log "arm $arm: cards $C, ${E:-NCCL defaults}, $X"
  timeout 600 ssh "$RIG" "cd $RDIR && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C NCCL_DEBUG=INFO \
    NCCL_DEBUG_SUBSYS=INIT,GRAPH $E $X -w 10 -n $ITERS > out/$arm.txt 2> out/$arm.err; echo exit \$?; \
    grep -E '^ +[0-9]+ ' out/$arm.txt | awk '{print \$1, \$6, \$10}'; grep -E 'wrong|Avg bus' out/$arm.txt | tail -2; \
    grep -m3 -E 'via (SHM|P2P|NET)' out/$arm.txt out/$arm.err; grep MemAvailable /proc/meminfo" 2>&1 | tee -a "$OUT/console.txt"
done

log "collect, clean up"
timeout 300 ssh "$RIG" "tar -C $RDIR -cf - out" | tar -C "$OUT" -xf - || exit 1
timeout 60 ssh "$RIG" "rm -rf $RDIR; ps -eo comm | grep -x -E 'all_reduce_perf|sendrecv_perf' || echo 'none left'
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'" > "$OUT/end_state.txt" 2>&1
cat "$OUT/end_state.txt"
log "done"
