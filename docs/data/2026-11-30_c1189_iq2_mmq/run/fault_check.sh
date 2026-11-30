#!/usr/bin/env bash
# C1189: a test fault in build B. The PRMT decode's reorder selector 0x3120 is changed to 0x3210 (weights 2, 3 and 4, 5
# swapped) in the source, build B is rebuilt (only the GGML_CUDA_MMQ_IQ2_PRMT units include that header), and the six
# 512-token expert products of the three IQ2 types run with the switch unset (upstream's kernels: must pass) and on (the
# PRMT kernels: must fail). Then the source is restored, build B rebuilt, and test-backend-ops' md5 compared with the
# one before the fault.
#
#   WORK=<folder> CUDA=/usr/local/cuda bash fault_check.sh
set -uo pipefail
: "${WORK:?}"
CUDA=${CUDA:-/usr/local/cuda}
export PATH="$CUDA/bin:$PATH" CCACHE_DIR=${CCACHE_DIR:-$WORK/ccache} CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-$WORK/nvcache} TMPDIR=${TMPDIR:-$WORK/tmp}
h=$WORK/src/ggml/src/ggml-cuda/mmq-iq2-prmt.cuh
out=${OUT:-$WORK/logs/fault}
mkdir -p "$out"
case='type_a=iq2_(xxs|xs|s),type_b=f32,n_mats=32,n_used=10,b=0,m=640,n=(9|64|512),k=2560,'
md5_before=$(md5sum < "$WORK/build-b/bin/test-backend-ops")
sed -i 's/GGML_CUDA_IQ2_PRMT_ORDER = 0x3120u;/GGML_CUDA_IQ2_PRMT_ORDER = 0x3210u;/' "$h"
grep -c '0x3210u;' "$h"
nice -n 19 cmake --build "$WORK/build-b" -j 8 --target test-backend-ops > "$out/build_fault.log" 2>&1; echo "fault build exit $?"
grep -c 'Building CUDA object' "$out/build_fault.log"
for s in unset on; do
    if [ $s = on ]; then e=(GGML_CUDA_MMQ_IQ2_PRMT=2); else e=(-u GGML_CUDA_MMQ_IQ2_PRMT); fi
    env -u GGML_CUDA_MMQ_J64_I64 "${e[@]}" "$WORK/build-b/bin/test-backend-ops" -b CUDA0 -o MUL_MAT_ID -p "$case" > "$out/fault_$s.log" 2>&1
    echo "fault $s exit $?: $(grep -E '^ *[0-9]+/[0-9]+ tests passed' "$out/fault_$s.log"), FAIL lines $(grep -c FAIL "$out/fault_$s.log")"
done
git -C "$WORK/src" checkout -- ggml/src/ggml-cuda/mmq-iq2-prmt.cuh
git -C "$WORK/src" status --short | head -3
nice -n 19 cmake --build "$WORK/build-b" -j 8 --target test-backend-ops > "$out/build_restore.log" 2>&1; echo "restore build exit $?"
md5_after=$(md5sum < "$WORK/build-b/bin/test-backend-ops")
echo "test-backend-ops md5 before ${md5_before%% *} after ${md5_after%% *}"
