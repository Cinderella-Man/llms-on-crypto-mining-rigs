#!/usr/bin/env bash
# Tensor split against layer split on nine P106-090 cards (2026-11-28, registry Q1940), with llama.cpp's all-reduce
# through NCCL. In a layer split one card works at a time and hands its residual to the next (8 hops a pass); in a
# tensor split every card holds a ninth of every layer and the cards add up their partial results twice a layer
# (96 all-reduces a token for Flash-Next's 48 layers), which on a board without peer-to-peer go through host memory
# (NCCL's shared memory transport). On three RTX 3090s with PCIe 4.0 links tensor split reads prompts much faster;
# this measures it on PCIe 1.0 x1 links.
# Engine: a build linked with NCCL (scripts/build_llamacpp_docker.sh with NCCL_ROOT); for the tensorbf arm the fork
# branch pascal-p106-v5-tp-drmshare, whose llama-bench runs each arm in one process. Flash-Next's fused GDN steps (LLAMA_GDN_FUSE, GGML_CUDA_GDN_FUSE) stop the
# tensor split (registry Q877), so every arm runs with both off, the layer split too, so that only the split differs.
# No preset switches: llama-bench's defaults, the same in every arm. Arms, each one process, REPS repetitions:
#   layer    -sm layer
#   tensor   -sm tensor, the all-reduce through NCCL (the build's first choice)
#   tensorbf -sm tensor through NCCL with every all-reduce in BF16 (GGML_CUDA_NCCL_BF16_MIN_NE=0, from the owner's
#            llama.cpp-drmshare, ported in fork branch pascal-p106-v5-tp-drmshare: on links through host memory BF16 won
#            at every size there); needs that build
#   tensor0  -sm tensor, GGML_CUDA_ALLREDUCE=none: the Meta backend's own exchange, no NCCL (what a build without NCCL
#            gets on Pascal)
#   tensorac -sm tensor through NCCL, all-reduces issued asynchronously (GGML_META_ASYNC_AR=1) and each layer's output
#            projection and FFN in 2 token chunks, so one chunk's all-reduce overlaps the next chunk's work
#            (LLAMA_TP_CHUNKS=2; qwen35 models only: Qwen3.6-35B-A3B, the Qwen3.8 dense models); needs that build
# For Qwen3.6-35B-A3B (2026-11-28, Q1950) the run used TS=1/1/1/1/1/1/1/1/1 and ARMS="layer tensor tensorbf tensor0
# tensorac": the file fits nine 6 GB cards in either split.
# Measures pp (prompt reading of PP tokens) and tg (generation of TG tokens), tokens per second, per arm.
# Run from a machine that runs only ssh and tar. Env: RIG, BENCH_BIN (local llama-bench of that build), MODEL (first
# shard on the rig), OUT (local folder), RDIR (rig folder, default /var/tmp/tensor-bench, removed at the end), TS
# (default the v5 preset's 6/6/6/6/5/6/5/6/3), PP (default 512,2048), TG (default 32), REPS (default 3), ARMS (default
# "layer tensor tensorbf tensor0"; tensorac on request).
set -uo pipefail
: "${RIG:?}" "${BENCH_BIN:?}" "${MODEL:?}" "${OUT:?}"
RDIR=${RDIR:-/var/tmp/tensor-bench}
TS=${TS:-6/6/6/6/5/6/5/6/3}
PP=${PP:-512,2048}
TG=${TG:-32}
REPS=${REPS:-3}
ARMS=${ARMS:-layer tensor tensorbf tensor0}
mkdir -p "$OUT"
log() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/console.txt"; }

log "idle check"
timeout 60 ssh "$RIG" "ps -eo comm | grep -x -E 'llama-server|llama-bench|llama-cli' && echo NOT_IDLE || echo idle
  nvidia-smi --query-gpu=index,memory.used,clocks.sm --format=csv,noheader; grep MemAvailable /proc/meminfo" > "$OUT/start_state.txt" 2>&1
cat "$OUT/start_state.txt"
grep -q NOT_IDLE "$OUT/start_state.txt" && { log "the rig is not idle: stop"; exit 1; }
timeout 600 ssh "$RIG" "rm -rf $RDIR && mkdir -p $RDIR/out && cat > $RDIR/llama-bench && chmod +x $RDIR/llama-bench && md5sum $RDIR/llama-bench" < "$BENCH_BIN" | tee "$OUT/md5_rig.txt" || exit 1

for arm in $ARMS; do
  case $arm in
    layer) A="-sm layer"; E="" ;;
    tensor) A="-sm tensor"; E="" ;;
    tensorbf) A="-sm tensor"; E="GGML_CUDA_NCCL_BF16_MIN_NE=0" ;;
    tensor0) A="-sm tensor"; E="GGML_CUDA_ALLREDUCE=none" ;;
    tensorac) A="-sm tensor"; E="GGML_META_ASYNC_AR=1 LLAMA_TP_CHUNKS=2" ;;
    *) log "unknown arm $arm"; continue ;;
  esac
  log "arm $arm: $A ${E:-(no extra variable)}"
  timeout 2400 ssh "$RIG" "cd $RDIR && env LLAMA_GDN_FUSE=0 GGML_CUDA_GDN_FUSE=0 NCCL_DEBUG=WARN NCCL_BUFFSIZE=1048576 $E \
    ./llama-bench -m $MODEL -ngl 99 -fa 1 -lm dio -ts $TS $A -p $PP -n $TG -r $REPS -o md > out/$arm.md 2> out/$arm.err; \
    echo exit \$?; grep -E '^\|' out/$arm.md | tail -n +3; grep -iE 'allreduce|nccl version|out of memory|error' out/$arm.err | head -4" \
    2>&1 | tee -a "$OUT/console.txt"
done

log "collect, clean up"
timeout 300 ssh "$RIG" "tar -C $RDIR -cf - out" | tar -C "$OUT" -xf - || exit 1
timeout 60 ssh "$RIG" "rm -rf $RDIR; ps -eo comm | grep -x llama-bench || echo 'no llama-bench'
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; printf 'Xid lines: '; dmesg | grep -c 'NVRM: Xid'" > "$OUT/end_state.txt" 2>&1
cat "$OUT/end_state.txt"
log "done"
