#!/usr/bin/env bash
# C1189 step 0, before the branch was pushed: the change applied to a copy of the base (WORK/src-try), its objects
# compiled alone with build B's options (compute-6.1 PTX, MMQ forced) and for sm_86 (the MMA tile layout of Turing and
# newer, compile only), then the decode check with a test fault: the reorder selector 0x3120 changed to 0x3210 must
# make iq2_prmt_check.cu report wrong weights.
#
#   WORK=<folder holding src-try/ and run/> CUDA=/usr/local/cuda bash step0.sh
set -uo pipefail
: "${WORK:?}"
CUDA=${CUDA:-/usr/local/cuda}
W=$WORK
export PATH="$CUDA/bin:$PATH" CCACHE_DIR=${CCACHE_DIR:-$W/ccache}
mkdir -p "$W/logs" "$W/scratch"
o=ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir
T="$o/template-instances/mmq-instance-iq2prmt-iq2_xxs.cu.o $o/template-instances/mmq-instance-iq2prmt-iq2_xs.cu.o $o/template-instances/mmq-instance-iq2prmt-iq2_s.cu.o $o/template-instances/mmq-instance-j64i64-iq2prmt-iq2_xxs.cu.o $o/template-instances/mmq-instance-iq2_xxs.cu.o $o/mmq.cu.o"
echo "$(date '+%F %T') B"
SRC=$W/src-try BUILD=$W/scratch/build-try-b ARCHS=61-virtual FORCE_MMQ=1 TARGETS="$T tests/CMakeFiles/test-backend-ops.dir/test-backend-ops.cpp.o" bash "$W/run/build.sh" > "$W/logs/step0_b.log" 2>&1; echo "B exit $?"
echo "$(date '+%F %T') 86"
SRC=$W/src-try BUILD=$W/scratch/build-try-86 ARCHS=86 TARGETS="$T" bash "$W/run/build.sh" > "$W/logs/step0_86.log" 2>&1; echo "86 exit $?"
echo "$(date '+%F %T') fault"
mkdir -p "$W/scratch/fault" && cp "$W"/src-try/ggml/src/ggml-cuda/mmq-iq2-prmt*.cuh "$W/scratch/fault/" &&
    sed -i 's/= 0x3120u;/= 0x3210u;/' "$W/scratch/fault/mmq-iq2-prmt.cuh" && grep -c 0x3210u "$W/scratch/fault/mmq-iq2-prmt.cuh"
nvcc -O3 -std=c++17 -arch=sm_70 -Wno-deprecated-gpu-targets -I"$W/scratch/fault" -I"$W/src-try/ggml/include" -I"$W/src-try/ggml/src" \
    "$W/run/iq2_prmt_check.cu" -o "$W/scratch/check_fault" && "$W/scratch/check_fault"; echo "fault check exit $?"
grep -ci "warning" "$W/logs/step0_b.log" "$W/logs/step0_86.log"
echo "$(date '+%F %T') done"
