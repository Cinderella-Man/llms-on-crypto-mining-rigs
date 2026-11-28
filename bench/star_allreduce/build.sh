#!/usr/bin/env bash
# Builds star_allreduce in the CUDA 12.9 devel image (Ubuntu 24.04, the rigs' glibc) for compute 6.1 (the P106) and
# 8.6 (an RTX 3090, for checks on a build machine), the CUDA runtime linked statically, into OUT (default ./out), with
# an MD5SUMS file. No GPU is needed to build. Env: IMAGE (default nvidia/cuda:12.9.2-devel-ubuntu24.04), DOCKER_ARGS.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$here/out}
IMAGE=${IMAGE:-nvidia/cuda:12.9.2-devel-ubuntu24.04}
mkdir -p "$OUT"
docker run --rm ${DOCKER_ARGS:-} -v "$here:/src:ro" -v "$OUT:/out" "$IMAGE" bash -c '
  set -e
  cd /src
  nvcc -O2 -std=c++17 -gencode=arch=compute_61,code=sm_61 -gencode=arch=compute_86,code=sm_86 -cudart static \
    star_allreduce.cu -o /out/star_allreduce
  cd /out && md5sum star_allreduce > MD5SUMS && cat MD5SUMS
  objdump -T star_allreduce | grep -o "GLIBC_[0-9.]*" | sort -uV | tail -1'
