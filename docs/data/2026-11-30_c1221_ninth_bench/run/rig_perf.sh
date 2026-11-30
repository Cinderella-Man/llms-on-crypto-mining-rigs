#!/usr/bin/env bash
# Q996's S, part (a), on the rig: test_ninth's 144 cases timed on one P106, nothing else running on the rig. Each case is
# one weight product of a Flash-Next or Qwen3.6-35B-A3B layer in full or at one card's share of nine under tensor
# split, at 1, 4 and 256 tokens (cases.tsv says which products each case stands for). The v5 Flash-Next preset's
# kernel switches choose the 2-8-token kernels, as in the release; CUDA graphs as the preset runs them
# (GGML_CUDA_GRAPHS_FORCE=1). GGML_TEST_RAW_QUANT=1 fills the quantized weights with random bytes: quantizing a full
# expert tensor from floats would need ~3.4 GB of the rig's 4 GB of host memory, and the values do not change the
# time. Writes $OUT/perf.sql (test-backend-ops' SQL output, one row a case: time_us is one run of the
# product; run/tbo_sql.py makes it a TSV), perf.err and perf.exit.
#
#   BIN=<unpacked bundle>/bin OUT=<folder> [GPU=0] bash rig_perf.sh
set -uo pipefail
: "${BIN:?}" "${OUT:?}"
GPU=${GPU:-0}
mkdir -p "$OUT"
KERNEL_ENV="GGML_CUDA_MMVQ_PASCAL_KCOL_SMEM=32768 GGML_CUDA_MMVQ_PASCAL_KCOL_TABLE=0 GGML_CUDA_MMVQ_PASCAL_DMT=1"
KERNEL_ENV="$KERNEL_ENV GGML_CUDA_MMVQ_PASCAL_Q5K_MT=1 GGML_CUDA_MMVQ_PASCAL_Q3K_MT=1 GGML_CUDA_MMVQ_PASCAL_Q6K_MT=1"
KERNEL_ENV="$KERNEL_ENV GGML_CUDA_MMVF_F32_MT=1 GGML_CUDA_MMVQ_PASCAL_KCOL_EXACT=1 GGML_CUDA_MMVQ_PASCAL_KCOL_SKIP=q4_0,q5_0"
KERNEL_ENV="$KERNEL_ENV GGML_CUDA_GRAPHS_FORCE=1"
date -Is > "$OUT/perf.start"
# shellcheck disable=SC2086
env $KERNEL_ENV CUDA_VISIBLE_DEVICES="$GPU" GGML_TEST_NINTH=1 GGML_TEST_RAW_QUANT=1 \
    timeout 3600 "$BIN/test-backend-ops" perf -b CUDA0 -o MUL_MAT,MUL_MAT_ID -p '^ninth=' --output sql \
    > "$OUT/perf.sql" 2> "$OUT/perf.err"
echo "$? $(date -Is)" > "$OUT/perf.exit"
