#!/usr/bin/env bash
# C1222: the candidate against the base on one card newer than the P106, both built by run/builds.sh (CUDA
# architecture 61 only: sm_61 code and its compute-6.1 PTX, which the driver compiles for the newer card; the host takes
# the P106's kernel tables, the highest compiled architecture being 610). CUDA_FORCE_PTX_JIT=1 is not set: it also asks
# cuBLAS for PTX that cuBLAS does not ship (C1221). Every Miner Llama switch unset unless an arm names it.
#   1. test-llama-archs, every architecture the base's src/llama-arch.cpp names, each in its own process (a model that
#      aborts stops only its own run), seed SEED, base and candidate side by side ($OUT/archs/{base,cand}-1.log, an
#      "arch <name> rc=<code>" line after each model). On one card the rows are that card, the CPU, and the Meta
#      backend (tensor split over that one card). Each run has its own TMPDIR: test-llama-archs writes its models to
#      a fixed name in the temporary folder (test-llama-archs-<n>.gguf), so two runs sharing one truncate each other's
#      files (bus errors, failed roundtrips).
#   2. qwen35 with the candidate's token chunks forced (LLAMA_TP_CHUNKS=2, LLAMA_TP_CHUNK_MIN=1, so test-llama-archs'
#      short batches are cut), without and with GGML_META_ASYNC_AR=1: the chunked graph runs in the Meta rows only
#      ($OUT/archs/chunks-1.log, $OUT/archs/chunksasync-1.log).
#   3. test-backend-ops in test mode (each case on the card against the CPU) for the operators on the merged code's
#      paths: CPY (the F32/BF16 conversions of the asynchronous all-reduce), ADD, MUL, CONCAT, RMS_NORM and MUL_MAT (the
#      chunked graph), arm "default" (the fork's own kernel choices for the card); MUL_MAT again in arm "pascal" (the
#      Pascal kernels on any card, GGML_CUDA_MMVQ_PASCAL=2, with the v5 Flash-Next preset's kernel switches). SQL output
#      ($OUT/tbo/<build>-<arm>.sql, .err, .exit), the only format with the pass flag.
# STEPS (default "archs tbo") picks the parts. Done: $OUT/done. Nothing here is timed.
#
#   BASE=<unpacked base build> CAND=<unpacked candidate build> SRC=<llama.cpp clone holding both> OUT=<folder> \
#       [BASE_SHA=2d839da1d...] [CAND_SHA=9d98ef1d5...] [GPU=0] [SEED=42] bash v100_check.sh
set -uo pipefail
: "${BASE:?}" "${CAND:?}" "${SRC:?}" "${OUT:?}"
BASE_SHA=${BASE_SHA:-2d839da1d8b7ae1dc0098acb8d4e0897d06757e7}
CAND_SHA=${CAND_SHA:-9d98ef1d5c0a5e76bd496cf83ffaf15579d1a286}
GPU=${GPU:-0}
SEED=${SEED:-42}
STEPS=${STEPS-archs tbo}
export CUDA_VISIBLE_DEVICES=$GPU
export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-$OUT/jitcache} CUDA_CACHE_MAXSIZE=4294967296
mkdir -p "$OUT/archs" "$OUT/tbo" "$CUDA_CACHE_PATH"
rm -f "$OUT/done"
say() { echo "$(date +%H:%M:%S) $*"; }

ARCHS=$(git -C "$SRC" show "$BASE_SHA:src/llama-arch.cpp" | grep -oE '\{ *LLM_ARCH_[A-Z0-9_]+, *"[^"]+" *\}' \
    | sed -E 's/.*"([^"]+)".*/\1/' | grep -E '^[A-Za-z0-9_.-]+$' | tr '\n' ' ')
[ "$(git -C "$SRC" show "$CAND_SHA:src/llama-arch.cpp" | md5sum)" = "$(git -C "$SRC" show "$BASE_SHA:src/llama-arch.cpp" | md5sum)" ] \
    || say "src/llama-arch.cpp differs between the base and the candidate"
say "$(wc -w <<< "$ARCHS") architectures"

# test-llama-archs once per model into $2 ($1: the build), env settings from $3 on
archs_each() {
    local bin=$1/bin/test-llama-archs out=$2 a tmp
    shift 2
    tmp=$OUT/tmp/$(basename "$out" .log)
    mkdir -p "$tmp"
    : > "$out"
    for a in ${ONLY:-$ARCHS}; do
        env TMPDIR="$tmp" "$@" nice -n 19 timeout 900 "$bin" -a "^$a\$" -s "$SEED" >> "$out" 2>&1
        echo "arch $a rc=$?" >> "$out"
    done
    say "$(basename "$out"): $(grep -c '^arch .* rc=0$' "$out") of $(grep -c '^arch ' "$out") models exit 0;"\
        "not 0: $(grep '^arch ' "$out" | grep -v ' rc=0$' | sed 's/^arch //' | tr '\n' ' ')"
}
if [[ " $STEPS " == *" archs "* ]]; then
    archs_each "$BASE" "$OUT/archs/base-1.log" &
    archs_each "$CAND" "$OUT/archs/cand-1.log" &
    wait
    ONLY=qwen35 archs_each "$CAND" "$OUT/archs/chunks-1.log" LLAMA_TP_CHUNKS=2 LLAMA_TP_CHUNK_MIN=1
    ONLY=qwen35 archs_each "$CAND" "$OUT/archs/chunksasync-1.log" LLAMA_TP_CHUNKS=2 LLAMA_TP_CHUNK_MIN=1 GGML_META_ASYNC_AR=1
    rm -rf "$OUT/tmp"
fi

KERNEL_ENV=(GGML_CUDA_MMVQ_PASCAL=2 GGML_CUDA_MMVQ_PASCAL_KCOL_SMEM=32768 GGML_CUDA_MMVQ_PASCAL_KCOL_TABLE=0
    GGML_CUDA_MMVQ_PASCAL_DMT=1 GGML_CUDA_MMVQ_PASCAL_Q5K_MT=1 GGML_CUDA_MMVQ_PASCAL_Q3K_MT=1
    GGML_CUDA_MMVQ_PASCAL_Q6K_MT=1 GGML_CUDA_MMVF_F32_MT=1 GGML_CUDA_MMVQ_PASCAL_KCOL_EXACT=1
    GGML_CUDA_MMVQ_PASCAL_KCOL_SKIP=q4_0,q5_0)
tbo() {
    local b=$1 arm=$2 ops=$3 dir=$BASE
    shift 3
    [ "$b" = cand ] && dir=$CAND
    env "$@" nice -n 19 "$dir/bin/test-backend-ops" test -b CUDA0 -o "$ops" --output sql \
        > "$OUT/tbo/$b-$arm.sql" 2> "$OUT/tbo/$b-$arm.err"
    echo $? > "$OUT/tbo/$b-$arm.exit"
    say "test-backend-ops $b $arm: exit $(cat "$OUT/tbo/$b-$arm.exit"), $(grep -c '^INSERT' "$OUT/tbo/$b-$arm.sql") results"
}
if [[ " $STEPS " == *" tbo "* ]]; then
    for b in base cand; do
        tbo "$b" default CPY,ADD,MUL,CONCAT,RMS_NORM,MUL_MAT
        tbo "$b" pascal MUL_MAT "${KERNEL_ENV[@]}"
    done
fi
date -Is > "$OUT/done"
