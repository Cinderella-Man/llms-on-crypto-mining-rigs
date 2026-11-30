#!/usr/bin/env bash
# C1189's whole sequence on one box with a CUDA GPU, natively (no Docker). WORK/src is a clone of the fork holding the
# branch and its base commit; the script makes WORK/build-a, WORK/build-b and WORK/logs. With RIG_SCRIPT set it also
# builds the rig tarball of the branch with scripts/build_llamacpp_docker.sh (NATIVE=1 TESTS=1) in WORK/rig, a clone of
# its own.
#
#   WORK=<folder> CUDA=/usr/local/cuda BASE=<base commit> BRANCH=<branch commit> \
#       [RIG_SCRIPT=<build_llamacpp_docker.sh> RIG_REF=fork/<branch> HF_UI_VERSION=b<N>] bash all.sh
#
# 1. build A (sm_70 + compute-6.1 PTX) of the base commit, and the digest of every ggml-cuda object's code;
# 2. the branch built into the same folder (only what the change touches is rebuilt), and its digest;
# 3. build B (compute-6.1 PTX only, MMQ forced) of the branch, while build A's checks run on the GPU;
# 4. build B's checks, while the rig tarball builds;
# 5. the card code of base and branch compared function by function (code_check.sh).
set -euo pipefail
: "${WORK:?}" "${BASE:?}" "${BRANCH:?}"
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
export CUDA=${CUDA:-/usr/local/cuda}
export CCACHE_DIR=${CCACHE_DIR:-$WORK/ccache}
export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-$WORK/nvcache}
export CUDA_CACHE_MAXSIZE=${CUDA_CACHE_MAXSIZE:-4294967296}
export TMPDIR=${TMPDIR:-$WORK/tmp}
export NSYS=${NSYS:-nsys}
src=$WORK/src
logs=$WORK/logs
mkdir -p "$logs" "$CCACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
step() { echo "$(date '+%F %T') $*" | tee -a "$logs/steps.log"; }
timed() { local t0=$SECONDS; "$@"; local rc=$?; step "  exit $rc, $((SECONDS - t0)) s"; return $rc; }

step "1 build A of the base commit"
git -C "$src" checkout -q "$BASE"
timed env SRC="$src" BUILD="$WORK/build-a" ARCHS="61-virtual;70" bash "$here/build.sh" > "$logs/build1.log" 2>&1
BUILD=$WORK/build-a bash "$here/code_digest.sh" > "$logs/digest_base.tsv"

step "2 build A of the branch (incremental)"
git -C "$src" checkout -q "$BRANCH"
timed env SRC="$src" BUILD="$WORK/build-a" ARCHS="61-virtual;70" bash "$here/build.sh" > "$logs/build2.log" 2>&1
BUILD=$WORK/build-a bash "$here/code_digest.sh" > "$logs/digest_branch.tsv"
{
    echo "# objects whose machine code or PTX differ (object, base sass, base ptx, branch sass, branch ptx)"
    join -t $'\t' "$logs/digest_base.tsv" "$logs/digest_branch.tsv" | awk -F'\t' '$2 != $4 || $3 != $5'
    echo "# objects only in the base build"
    join -t $'\t' -v 1 "$logs/digest_base.tsv" "$logs/digest_branch.tsv"
    echo "# objects only in the branch build"
    join -t $'\t' -v 2 "$logs/digest_base.tsv" "$logs/digest_branch.tsv"
} > "$logs/digest_diff.tsv"

step "3 build B of the branch, build A's checks meanwhile"
(timed env SRC="$src" BUILD="$WORK/build-b" ARCHS=61-virtual FORCE_MMQ=1 bash "$here/build.sh" > "$logs/build3.log" 2>&1) &
build_b=$!
BIN_A=$WORK/build-a/bin BIN_B=$WORK/build-b/bin OUT=$logs/checks STEPS="a_mm a_off a_on" bash "$here/checks.sh"
wait "$build_b"

step "4 build B's checks, the rig tarball meanwhile"
rig=
if [ -n "${RIG_SCRIPT:-}" ]; then
    (
        set +e
        mkdir -p "$WORK/rig"
        [ -d "$WORK/rig/src" ] || git clone -q https://github.com/Cinderella-Man/miner-llama "$WORK/rig/src"
        git -C "$WORK/rig/src" remote get-url fork > /dev/null 2>&1 ||
            git -C "$WORK/rig/src" remote add fork https://github.com/Cinderella-Man/miner-llama
        git -C "$WORK/rig/src" fetch -q fork
        t0=$(date +%s)
        NATIVE=1 TESTS=1 JOBS=8 WORK=$WORK/rig CUDA_HOME=$CUDA HF_UI_VERSION=${HF_UI_VERSION:?} \
            nice -n 19 bash "$RIG_SCRIPT" "${RIG_REF:?}" > "$logs/rig.log" 2>&1
        rc=$?
        echo "$rc $(( $(date +%s) - t0 ))" > "$logs/rig.exit"
    ) &
    rig=$!
fi
BIN_A=$WORK/build-a/bin BIN_B=$WORK/build-b/bin OUT=$logs/checks STEPS="b_mm b_off b_on b_j64 trace" bash "$here/checks.sh"
[ -z "$rig" ] || wait "$rig" || true

step "5 the card code, base against branch"
timed env WORK="$WORK" CUDA="$CUDA" BASE="$BASE" BRANCH="$BRANCH" bash "$here/code_check.sh" > "$logs/code_check.log" 2>&1 || true
step "done"
