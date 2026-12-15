#!/bin/bash
# Build Strata's main engine (target `strata`) for Pascal sm_61 with CUDA 12.9, the SSE4.2 CPU floor (the rig's Celeron
# has no AVX), and compute_61 PTX beside the sm_61 SASS so the same binary runs on a newer card through the JIT with
# STRATA_EMULATE_CC=61 (Strata's own test switch: the host then picks the Pascal paths the device code was built for).
# Usage: SRC=<strata tree> B=<build dir> [ARCHS="61-real;61-virtual"] [TARGET=strata] [EXTRA="-D..."] [JOBS=8] build_strata_sm61.sh
# Runs inside nvidia/cuda:12.9.2-devel-ubuntu24.04 (docker), low CPU share. Writes $B.log and $B.done (exit code).
set -u
SRC=${SRC:?} B=${B:?} ARCHS=${ARCHS:-61-real;61-virtual} TARGET=${TARGET:-strata} EXTRA=${EXTRA:-} JOBS=${JOBS:-8}
NAME=strata-p106-build-$(basename "$B")
rm -f "$B.done"
docker run --rm --name "$NAME" --label pascal-quants=1 --cpu-shares=256 \
  -v "$WORK:$WORK" -w "$SRC" \
  -e SRC="$SRC" -e B="$B" -e ARCHS="$ARCHS" -e TARGET="$TARGET" -e EXTRA="$EXTRA" -e JOBS="$JOBS" \
  nvidia/cuda:12.9.2-devel-ubuntu24.04 bash -c '
    set -e
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq >/dev/null && apt-get install -y -qq cmake ninja-build python3 git >/dev/null
    gcc --version | head -n 1; cmake --version | head -n 1; nvcc --version | tail -n 1
    t0=$(date +%s)
    cmake -S engine -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_ISA_FLOOR=none -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" $EXTRA
    cmake --build "$B" --target $TARGET -j "$JOBS"
    echo "BUILD_SECONDS $(( $(date +%s) - t0 ))"
    ls -la "$B"/$TARGET 2>/dev/null || find "$B" -maxdepth 3 -name "$TARGET*" -type f -executable | head
  ' > "$B.log" 2>&1
echo $? > "$B.done"
