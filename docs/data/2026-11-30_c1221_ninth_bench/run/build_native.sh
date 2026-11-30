#!/usr/bin/env bash
# C1221: the bench's build, natively (scripts/build_llamacpp_docker.sh with NATIVE=1 and TESTS=1, the fork's other
# check tools left out with CHECK_TOOLS=0) at the lowest CPU priority, safe to run detached: the log goes to
# $OUT/$TAG.log, then "<exit code> <seconds>" to $OUT/$TAG.exit (the done marker) and the tarball's md5 and size to
# $OUT/$TAG.md5. CUDA architecture 61 (the script's), as in the rigs' tarballs: sm_61 code for the P106 plus its
# compute-6.1 PTX, which the driver compiles for a newer card in the eval check (run/eval_check.sh).
#
#   SCRIPT=<build_llamacpp_docker.sh> WORK=<folder> OUT=<log folder> TAG=<name> HF_UI_VERSION=b<N> \
#       [CUDA_HOME=<CUDA 12.x>] [JOBS=8] bash build_native.sh fork/pascal-p106-v5-ninth-bench
set -uo pipefail
: "${SCRIPT:?}" "${WORK:?}" "${OUT:?}" "${TAG:?}" "${HF_UI_VERSION:?}"
ref=${1:?git-ref}
mkdir -p "$OUT"
rm -f "$OUT/$TAG.exit" "$OUT/$TAG.md5"
start=$(date +%s)
NATIVE=1 TESTS=1 CHECK_TOOLS=0 JOBS=${JOBS:-8} WORK=$WORK HF_UI_VERSION=$HF_UI_VERSION nice -n 19 bash "$SCRIPT" "$ref" \
    > "$OUT/$TAG.log" 2>&1
rc=$?
if [ "$rc" = 0 ]; then
    name=$(sed -n 's/^name: //p' "$OUT/$TAG.log" | tail -n 1)
    (cd "$WORK" && md5sum "$name.tar.gz" && stat -c '%s %n' "$name.tar.gz") > "$OUT/$TAG.md5"
fi
echo "$rc $(( $(date +%s) - start ))" > "$OUT/$TAG.exit"
