#!/bin/bash
# Where Strata's host memory comes from: the nine-stage arm (no-JIT build) under gdb, with glibc's mmap threshold at
# 64 KiB so every big malloc is an mmap of its own; every readable or writable mmap of 8 MiB or more and every pinned host allocation
# (cuMemHostAlloc / cuMemAllocHost) of 16 MiB or more prints its size and a short backtrace. The engine gets STOP right
# after READY, so this covers the load. Output: $WORK/runs/hostmem-gdb/gdb.log
set -u
B=${WORK:?WORK=<a work folder on a fast disk>}
M=$B/models/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf
R=$B/runs/hostmem-gdb; rm -rf "$R"; mkdir -p "$R"
until mkdir ${LOCK:-$WORK/.lock} 2>/dev/null; do sleep 15; done
echo "strata-p106 host memory under gdb $(date +%F_%T)" > ${LOCK:-$WORK/.lock}/owner
trap 'rm -rf ${LOCK:-$WORK/.lock}' EXIT
cat > "$R/cmds.gdb" <<'EOF'
set pagination off
set confirm off
set breakpoint pending on
set print thread-events off
set print inferior-events off
handle SIGPIPE nostop noprint
handle SIGUSR1 nostop noprint
break mmap if $rsi >= 8388608 && $rdx != 0
commands
silent
printf "== mmap %lu bytes\n", $rsi
bt 45
continue
end
break cuMemHostAlloc if $rsi >= 16777216
commands
silent
printf "== cuMemHostAlloc %lu bytes\n", $rsi
bt 45
continue
end
break cuMemAllocHost_v2 if $rsi >= 16777216
commands
silent
printf "== cuMemAllocHost %lu bytes\n", $rsi
bt 45
continue
end
run
EOF
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2 STRATA_EMULATE_CC=61 STRATA_SPLIT_REPEAT_DEV=1
export MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536
export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:/usr/local/cuda-12.9/targets/x86_64-linux/lib
( sleep 240; echo STOP ) | timeout 1200 gdb -batch -x "$R/cmds.gdb" --args $B/build-sm61x86-p9/strata --serve \
  --pack $B/pack-swift-q2_0 --native $M --expert-profile $B/src-0231/terminal/data/expert-profile.bin \
  --expert-cache auto --mmap-experts --conversation-cache-mib 0 --prompt-cache 0 --pcie-frac 0 --adapt-every 0 \
  --vram-reserve-mib 500 --spec 4 --prefill 512 --ple-io direct --max-context 16384 \
  --layer-split 6,12,18,23,28,33,38,43 --split-device 1,1,1,1,2,2,2,2 > "$R/gdb.log" 2>&1
echo "exit $?" >> "$R/gdb.log"
