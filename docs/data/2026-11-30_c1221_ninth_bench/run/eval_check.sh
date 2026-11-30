#!/usr/bin/env bash
# C1221: test_ninth's cases in eval mode (each product on the card against the CPU), on a card newer than the P106
# running the P106's compute-6.1 PTX: a build with CUDA architecture 61 only holds sm_61 code and its PTX, so the
# driver compiles the PTX for the newer card, and the host takes the P106's kernel tables (the highest compiled
# architecture is 610). CUDA_FORCE_PTX_JIT=1 is not used: it also asks cuBLAS for PTX that cuBLAS does not ship, and
# cublasCreate then fails ("resource allocation failed"). Two arms:
#   default: the kernels the fork picks for that card;
#   pascal:  the Pascal kernels on any card (GGML_CUDA_MMVQ_PASCAL=2) with the v5 Flash-Next preset's kernel switches
#            (release/flash-next-v5/settings.env), the 1- and 4-token kernels a P106 takes in the timed run.
# In both arms a card with FP16 tensor cores (a V100) gives dense quantized products of 64 tokens or more to cuBLAS,
# where a P106 runs MMQ; expert products (MUL_MAT_ID) take MMQ at every size on both. Forcing MMQ for the dense ones
# needs a build with -DGGML_CUDA_FORCE_MMQ=ON (a compile option, not a variable).
# Writes $OUT/eval_<arm>.sql (test-backend-ops' SQL output, its only format with the pass flag), .err and .exit,
# then a pass count per arm (tbo_sql.py, beside this script).
#
#   BIN=<unpacked build>/bin OUT=<folder> [GPU=0] bash eval_check.sh
set -uo pipefail
: "${BIN:?}" "${OUT:?}"
GPU=${GPU:-0}
mkdir -p "$OUT"
KERNEL_ENV="GGML_CUDA_MMVQ_PASCAL_KCOL_SMEM=32768 GGML_CUDA_MMVQ_PASCAL_KCOL_TABLE=0 GGML_CUDA_MMVQ_PASCAL_DMT=1"
KERNEL_ENV="$KERNEL_ENV GGML_CUDA_MMVQ_PASCAL_Q5K_MT=1 GGML_CUDA_MMVQ_PASCAL_Q3K_MT=1 GGML_CUDA_MMVQ_PASCAL_Q6K_MT=1"
KERNEL_ENV="$KERNEL_ENV GGML_CUDA_MMVF_F32_MT=1 GGML_CUDA_MMVQ_PASCAL_KCOL_EXACT=1 GGML_CUDA_MMVQ_PASCAL_KCOL_SKIP=q4_0,q5_0"
for arm in default pascal; do
    extra=""
    [ "$arm" = pascal ] && extra="GGML_CUDA_MMVQ_PASCAL=2 $KERNEL_ENV"
    # shellcheck disable=SC2086
    env $extra CUDA_VISIBLE_DEVICES="$GPU" GGML_TEST_NINTH=1 \
        "$BIN/test-backend-ops" test -b CUDA0 -o MUL_MAT,MUL_MAT_ID -p '^ninth=' --output sql \
        > "$OUT/eval_$arm.sql" 2> "$OUT/eval_$arm.err"
    echo $? > "$OUT/eval_$arm.exit"
    echo "$arm: $(python3 -I "$(dirname "$0")/tbo_sql.py" --summary "$OUT/eval_$arm.sql")"
done
