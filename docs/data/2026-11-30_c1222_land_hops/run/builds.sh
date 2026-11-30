#!/usr/bin/env bash
# C1222: the base (pascal-p106-v5 at 2d839da1d) and the candidate (pascal-p106-v5-land-hops: the base with
# pascal-p106-v5-hop-paths and pascal-p106-v5-tp-drmshare merged) built one after the other the same way, natively,
# with scripts/build_llamacpp_docker.sh (NATIVE=1 TESTS=1, every check tool: test-llama-archs among them), CUDA
# architecture 61 (the script's: sm_61 code plus its compute-6.1 PTX) and no NCCL. Same options, same compiler and the
# same compiler cache, so the two builds' tests and warnings compare one to one. The base first: it fills the cache,
# and the candidate then recompiles only the files the merges change.
# Each build: log $OUT/<tag>.log (the script's output with the compilers' warnings), done marker $OUT/<tag>.exit
# ("<exit code> <seconds>"), the tarball's md5 and size in $OUT/<tag>.md5. All done: $OUT/builds.done.
#
#   SCRIPT=<build_llamacpp_docker.sh> WORK=<folder holding src/ and ccache/> OUT=<log folder> HF_UI_VERSION=b<N> \
#       [BASE_REF=2d839da1d...] [CAND_REF=fork/pascal-p106-v5-land-hops] [CUDA_HOME=<CUDA 12.x>] [JOBS=8] bash builds.sh
set -uo pipefail
: "${SCRIPT:?}" "${WORK:?}" "${OUT:?}" "${HF_UI_VERSION:?}"
BASE_REF=${BASE_REF:-2d839da1d8b7ae1dc0098acb8d4e0897d06757e7}
CAND_REF=${CAND_REF:-fork/pascal-p106-v5-land-hops}
mkdir -p "$OUT"
rm -f "$OUT/builds.done"
build() {
    local tag=$1 ref=$2 start rc name
    rm -f "$OUT/$tag.exit" "$OUT/$tag.md5"
    start=$(date +%s)
    NATIVE=1 TESTS=1 JOBS=${JOBS:-8} WORK=$WORK HF_UI_VERSION=$HF_UI_VERSION nice -n 19 bash "$SCRIPT" "$ref" \
        > "$OUT/$tag.log" 2>&1
    rc=$?
    if [ "$rc" = 0 ]; then
        name=$(sed -n 's/^name: //p' "$OUT/$tag.log" | tail -n 1)
        (cd "$WORK" && md5sum "$name.tar.gz" && stat -c '%s %n' "$name.tar.gz") > "$OUT/$tag.md5"
    fi
    echo "$rc $(( $(date +%s) - start ))" > "$OUT/$tag.exit"
}
build base "$BASE_REF"
build cand "$CAND_REF"
date -Is > "$OUT/builds.done"
