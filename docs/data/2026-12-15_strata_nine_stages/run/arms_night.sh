#!/bin/bash
# The night's arms (2026-12-15), Strata's main engine on the quality machine's three RTX 3090s with the Pascal code paths
# (STRATA_EMULATE_CC=61 on a compute_61 PTX build), UkisAI's Swift-1.5 GSQ-RCO Q2_0 (the v5 preset's file), every
# routed expert held on the cards (--mmap-experts: no copy in RAM), greedy, windows of up to 4 tokens with Strata's own
# n-gram drafts (no MTP drafter: Strata's needs its own MTP pack), prompt chunks of 512.
#   arms_night.sh e4    three stages, one per card (layers 0-15, 16-31, 32-47): the stock engine (the n-gram table in RAM,
#                       which the residency policy chose by itself on a 121 GB host)
#   arms_night.sh e4d   as e4 with the table read from the disk (--ple-io direct), as the rig would need
#   arms_night.sh e5    nine stages, one on CUDA0 and four on each other card (a stage may not share the primary card), the rig's split (6,6,6,5,5,5,5,5,5 layers): the patched engine
#   arms_night.sh e5m   as e5 inside a 3 GiB memory cgroup (MemoryMax, no swap): the rig's 4 GB host less the system
#   arms_night.sh e5m4  as e5 inside a 4 GiB cgroup (e5m was killed at 3 GiB: anon 2.6 GiB + pinned 0.55 GiB)
#   arms_night.sh e5r   as e5 on two CPUs (taskset) with MALLOC_ARENA_MAX=2, in a 4 GiB cgroup: closer to the rig's host
#   arms_night.sh e5r3  as e5r in a 3 GiB cgroup
#   arms_night.sh e5x   as e5r with the Pascal device code built as sm_86 SASS too (compute_61 -> sm_86): no JIT on the 3090
#   arms_night.sh e5x3  as e5x in a 3 GiB cgroup
#   arms_night.sh e5y   as e5x with glibc's mmap threshold at 64 KiB (freed big blocks go back to the system at once)
#   arms_night.sh e5y3  as e5y in a 3 GiB cgroup
#   arms_night.sh e1    one GPU, one stage (experts the card cannot hold read from the mapped file): host memory of one CUDA context
#   arms_night.sh e2    two GPUs, two stages: host memory of two contexts
#   arms_night.sh e5mtp as e5 (no-JIT build) with our Swift MTP head as Strata's drafter (run/mtp_swift_rt.py)
#   arms_night.sh e5pw  as e5mtp with two windows in flight (--pipeline-windows 2)
#   arms_night.sh e5s2  as e5x uncapped with windows of at most 2 tokens (fewer captured window graphs): host memory
#   arms_night.sh e5pwt as e5pw with STRATA_DECODE_TIMING=1: how many guessed windows held (counts; its times are a 3090's)
#   arms_night.sh e5lazy as e5x uncapped with CUDA's lazy module and data loading; e1lazy the same on one card
#   arms_night.sh e5lazy3 as e5lazy in a 3 GiB cgroup; e5lazy2 in 2,560 MiB
#   arms_night.sh e5b   as e5 at 131,072 tokens of context (the preset's)
#   arms_night.sh e5b256 as e5b with prompt chunks of 256 (smaller prompt buffers on each stage)
#   arms_night.sh e5bm  as e5b inside the 3 GiB cgroup
set -u
B=${WORK:?WORK=<a work folder on a fast disk>}
M=$B/models/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf
COMMON="--pack $B/pack-swift-q2_0 --native $M --expert-profile $B/src-0231/terminal/data/expert-profile.bin
  --expert-cache auto --mmap-experts --conversation-cache-mib 0 --prompt-cache 0 --pcie-frac 0 --adapt-every 0
  --vram-reserve-mib 500 --spec 4 --prefill 512"
E3="STRATA_EMULATE_CC=61 CUDA_VISIBLE_DEVICES=0,1,2 CUDA_CACHE_MAXSIZE=4294967296"
E9="STRATA_EMULATE_CC=61 STRATA_SPLIT_REPEAT_DEV=1 CUDA_VISIBLE_DEVICES=0,1,2 CUDA_CACHE_MAXSIZE=4294967296"
NINE="--layer-split 6,12,18,23,28,33,38,43 --split-device 1,1,1,1,2,2,2,2"
case ${1:?} in
  e4)   bash $B/run/arm.sh e4-3stage-sm61 $B/build-sm61/strata "$E3" "512:1,4096:1" 128 -- \
          $COMMON --max-context 16384 --layer-split 16,32 --split-device 1,2 ;;
  e4d)  bash $B/run/arm.sh e4d-3stage-disk-sm61 $B/build-sm61/strata "$E3" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 --layer-split 16,32 --split-device 1,2 ;;
  e5)   bash $B/run/arm.sh e5-9stage-sm61 $B/build-sm61-p9/strata "$E9" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e5m)  CAP=3G bash $B/run/arm.sh e5m-9stage-3g-sm61 $B/build-sm61-p9/strata "$E9" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e5m4) CAP=4G bash $B/run/arm.sh e5m4-9stage-4g-sm61 $B/build-sm61-p9/strata "$E9" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e5r)  CAP=4G CPUS=0,1 bash $B/run/arm.sh e5r-9stage-2cpu-4g-sm61 $B/build-sm61-p9/strata "$E9 MALLOC_ARENA_MAX=2" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e5r3) CAP=3G CPUS=0,1 bash $B/run/arm.sh e5r3-9stage-2cpu-3g-sm61 $B/build-sm61-p9/strata "$E9 MALLOC_ARENA_MAX=2" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e5x)  CAP=4G CPUS=0,1 bash $B/run/arm.sh e5x-9stage-nojit-2cpu-4g $B/build-sm61x86-p9/strata "$E9 MALLOC_ARENA_MAX=2" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e5x3) CAP=3G CPUS=0,1 bash $B/run/arm.sh e5x3-9stage-nojit-2cpu-3g $B/build-sm61x86-p9/strata "$E9 MALLOC_ARENA_MAX=2" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e5y)  CAP=4G CPUS=0,1 bash $B/run/arm.sh e5y-9stage-nojit-mmapthr-4g $B/build-sm61x86-p9/strata "$E9 MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e5y3) CAP=3G CPUS=0,1 bash $B/run/arm.sh e5y3-9stage-nojit-mmapthr-3g $B/build-sm61x86-p9/strata "$E9 MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e1)   CPUS=0,1 bash $B/run/arm.sh e1-1gpu-nojit $B/build-sm61x86-p9/strata "STRATA_EMULATE_CC=61 CUDA_VISIBLE_DEVICES=1 MALLOC_ARENA_MAX=2" "512:1" 32 -- \
          $COMMON --ple-io direct --max-context 16384 ;;
  e2)   CPUS=0,1 bash $B/run/arm.sh e2-2gpu-nojit $B/build-sm61x86-p9/strata "STRATA_EMULATE_CC=61 CUDA_VISIBLE_DEVICES=1,2 MALLOC_ARENA_MAX=2" "512:1" 32 -- \
          $COMMON --ple-io direct --max-context 16384 --layer-split 24 --split-device 1 ;;
  e5mtp) bash $B/run/arm.sh e5mtp-9stage-mtp $B/build-sm61x86-p9/strata "$E9" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE --mtp $B/mtp-swift-rt ;;
  e5pw) bash $B/run/arm.sh e5pw-9stage-mtp-pipe2 $B/build-sm61x86-p9/strata "$E9" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE --mtp $B/mtp-swift-rt --pipeline-windows 2 ;;
  e5s2) CPUS=0,1 bash $B/run/arm.sh e5s2-9stage-spec2 $B/build-sm61x86-p9/strata "$E9 MALLOC_ARENA_MAX=2" "512:1,4096:1" 128 -- \
          ${COMMON/--spec 4/--spec 2} --ple-io direct --max-context 16384 $NINE ;;
  e5pwt) bash $B/run/arm.sh e5pwt-9stage-mtp-pipe2-counts $B/build-sm61x86-p9/strata "$E9 STRATA_DECODE_TIMING=1" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE --mtp $B/mtp-swift-rt --pipeline-windows 2 ;;
  e5lazy) CPUS=0,1 bash $B/run/arm.sh e5lazy-9stage-lazy $B/build-sm61x86-p9/strata "$E9 MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY CUDA_MODULE_DATA_LOADING=LAZY" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e1lazy) CPUS=0,1 bash $B/run/arm.sh e1lazy-1gpu-lazy $B/build-sm61x86-p9/strata "STRATA_EMULATE_CC=61 CUDA_VISIBLE_DEVICES=1 MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY CUDA_MODULE_DATA_LOADING=LAZY" "512:1" 32 -- \
          $COMMON --ple-io direct --max-context 16384 ;;
  e5lazy3) CAP=3G CPUS=0,1 bash $B/run/arm.sh e5lazy3-9stage-lazy-3g $B/build-sm61x86-p9/strata "$E9 MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY CUDA_MODULE_DATA_LOADING=LAZY" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e5lazy2) CAP=2560M CPUS=0,1 bash $B/run/arm.sh e5lazy2-9stage-lazy-2560m $B/build-sm61x86-p9/strata "$E9 MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY CUDA_MODULE_DATA_LOADING=LAZY" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 16384 $NINE ;;
  e5b)  bash $B/run/arm.sh e5b-9stage-131k-sm61 $B/build-sm61-p9/strata "$E9" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 131072 $NINE ;;
  e5b256) bash $B/run/arm.sh e5b256-9stage-131k-chunk256-sm61 $B/build-sm61-p9/strata "$E9" "512:1,4096:1" 128 -- \
          ${COMMON/--prefill 512/--prefill 256} --ple-io direct --max-context 131072 $NINE ;;
  e5bm) CAP=3G bash $B/run/arm.sh e5bm-9stage-131k-3g-sm61 $B/build-sm61-p9/strata "$E9" "512:1,4096:1" 128 -- \
          $COMMON --ple-io direct --max-context 131072 $NINE ;;
  *) echo "arm?"; exit 2 ;;
esac
