#!/usr/bin/env bash
# C1211 (Q1953): a looped model's cache slots on the devices of the layers they run. Inkling 2 Mini (inkling2_loop) has
# 24 layers of weights; layers 6 to 17 run three times, so the engine keeps 48 cache slots and the slots of the second
# and third passes run the weights of layers 6 to 17. Fork branch pascal-p106-v5-loop-slots: TEST_SHA adds
# test-llama-archs --loop-slots on pascal-p106-v5 (BASE_SHA), HEAD_SHA places each slot on its weights' device
# (LLAMA_LOOP_SLOTS, 0 = by index as upstream). Built and checked on a build machine with three RTX 3090 cards (compute
# 8.6), which run the rig build's compute 6.1 PTX through the driver's JIT. Correctness and graph structure only:
# nothing here is timed.
# CPU steps (STEPS, in this order):
#   src       a local clone of SEED (a llama.cpp clone that holds the base), the fork as remote "fork", the branch
#             fetched and checked against HEAD_SHA (TEST_SHA its parent, BASE_SHA the test's parent); the compiler cache
#             hard-linked from RIG_CCACHE
#   rig       the branch's rig tarball: scripts/build_llamacpp_docker.sh REF with TESTS=1 (test-backend-ops and every
#             check tool, test-llama-archs among them), the web page pinned (HF_UI_VERSION), under LOCK
#   testonly  the test without the fix: TEST_SHA built the same way with CHECK_TOOLS=0 and EXTRA_TARGETS=
#             test-llama-archs; only that binary is kept ($W/testonly/bin)
# GPU steps (GPU_STEPS, on the cards GPUS, three of them):
#   loop      test-llama-archs --loop-slots (seed SEED_ARCHS) on all cards, built from TEST_SHA (the base's placement,
#             whatever LLAMA_LOOP_SLOTS says) and from HEAD_SHA, with the fixtures shaped like Inkling 2 Mini
#             (LLAMA_TEST_ARCHS_LOOP=24,6,18,3,6) and as they are (unset: 3 layers, the middle one run twice)
#   archs     test-llama-archs over every model (seed SEED_ARCHS), each model in its own process, on the first card
#             alone (the base's binary, BASE) and the second card alone (the branch's), side by side, then on all cards
#             with the base's, the branch's, and the branch's with LLAMA_LOOP_SLOTS=0
#   tables    run/tables.py over the outputs, into $W/tables
# Usage: W=<work dir> SEED=<llama.cpp clone with the base> BASE=<the base's rig build folder> REPO=<a copy of this
#   repository> [RIG_CCACHE=<dir>] [LOCK=<flock file>] [PREFLIGHT=<cuda check, run as "$PREFLIGHT -g <ids>">]
#   (STEPS= or GPU_STEPS= empty: none of those steps) [JIT_SEED=<a PTX JIT cache of the base's kernels to copy into W/jitcache>] [MOUNTS='<folders the containers mount
#   read-only>'] [STEPS=...] [GPU_STEPS=...] [GPUS=0,1,2] [JOBS=8] [SEED_ARCHS=42] [NAME=c1211] [ROW=c1211] bash run.sh
# Every container: labels pascal-quants=1 and $ROW=1, --cpu-shares=256; the named ones start with $NAME-, and at the
# end this invocation stops only those. Done when $W/DONE exists (it holds the exit code).
set -uo pipefail
W=${W:?W=<work dir>}
SEED=${SEED:?SEED=<llama.cpp clone with the base>}
BASE=${BASE:?BASE=<the base rig build folder>}
REPO=${REPO:?REPO=<a copy of this repository>}
REF=${REF:-fork/pascal-p106-v5-loop-slots}
HEAD_SHA=${HEAD_SHA:-4e7fed6db4c5bed404e6aa09a23982080c16fe5e}
TEST_SHA=${TEST_SHA:-817337f9c3151324ca018348f0b2b3af24b4fe6f}
BASE_SHA=${BASE_SHA:-2d839da1d8b7ae1dc0098acb8d4e0897d06757e7}
FORK_URL=${FORK_URL:-https://github.com/Cinderella-Man/miner-llama}
HF_UI_VERSION=${HF_UI_VERSION:-b12674}
STEPS=${STEPS-src rig testonly}
GPU_STEPS=${GPU_STEPS-loop archs tables}
GPUS=${GPUS:-0,1,2}
JOBS=${JOBS:-8}
SEED_ARCHS=${SEED_ARCHS:-42}
SHAPE=${SHAPE:-24,6,18,3,6}
IMAGE=${IMAGE:-nvidia/cuda:12.9.2-devel-ubuntu24.04}
PREFLIGHT=${PREFLIGHT:-}
NAME=${NAME:-c1211}
ROW=${ROW:-c1211}
D=$REPO/docs/data/2026-11-28_c1211_loop_slots/run
TOOLS=$REPO/scripts
LBL="--label pascal-quants=1 --label $ROW=1"
MEM="--memory=16g --memory-swap=16g"
IFS=, read -ra G <<< "$GPUS"
VOL=(-v "$W:$W" -v "$BASE:$BASE:ro")
for m in ${MOUNTS:-}; do VOL+=(-v "$m:$m:ro"); done
mkdir -p "$W/rig" "$W/logs" "$W/tables" "$W/jitcache"
rm -f "$W/DONE"
step()   { [[ " $STEPS " == *" $1 "* ]]; }
gstep()  { [[ " $GPU_STEPS " == *" $1 "* ]]; }
say()    { echo "$(date +%H:%M:%S) $*"; }
locked() { if [ -n "${LOCK:-}" ]; then flock -w 21600 "$LOCK" "$@"; else "$@"; fi; }
finish() { docker ps -q --filter "label=$ROW=1" --filter "name=^$NAME-" | xargs -r docker stop > /dev/null; echo "=== end $(date -Is) rc=$1"; echo "$1" > "$W/DONE"; exit "$1"; }
export LC_ALL=C
build_dir() { ls -d "$1"/llama.cpp-*-"${2:0:9}"* 2>/dev/null | grep -v '\.tar\.gz$' | head -n 1; }
# a clone of SEED at $1 with upstream as origin and the fork as "fork" (build_llamacpp_docker.sh fetches both)
clone_seed() {
    local S=$1
    if [ ! -d "$S/.git" ]; then
        git clone -q --no-checkout "$SEED" "$S" || return 1
        git -C "$S" fetch -q "$SEED" 'refs/remotes/*:refs/remotes/*'
        git -C "$S" fetch -q "$SEED" 'refs/tags/*:refs/tags/*'
        git -C "$S" remote set-url origin https://github.com/ggml-org/llama.cpp
    fi
    git -C "$S" remote get-url fork > /dev/null 2>&1 || git -C "$S" remote add fork "$FORK_URL"
    git -C "$S" remote set-url fork "$FORK_URL"
}
echo "=== start $(date -Is): $REF ($HEAD_SHA, test $TEST_SHA) on $BASE_SHA; steps: $STEPS; GPU steps: $GPU_STEPS"

if step src; then
    S=$W/rig/src # where build_llamacpp_docker.sh (WORK=$W/rig) looks for its clone
    clone_seed "$S" || finish 1
    git -C "$S" fetch -q fork "${REF#fork/}:refs/remotes/$REF" || finish 1
    got=$(git -C "$S" rev-parse "refs/remotes/$REF")
    echo "$REF = $got; parent $(git -C "$S" rev-parse "$got^"); grandparent $(git -C "$S" rev-parse "$got^^")"
    [ "$got" = "$HEAD_SHA" ] || { echo "$REF moved: stop"; finish 1; }
    [ "$(git -C "$S" rev-parse "$got^")" = "$TEST_SHA" ] || { echo "the test commit is not the branch's parent: stop"; finish 1; }
    [ "$(git -C "$S" rev-parse "$got^^")" = "$BASE_SHA" ] || { echo "the base is not the test's parent: stop"; finish 1; }
    { git -C "$S" log --oneline "$BASE_SHA..$HEAD_SHA"; git -C "$S" diff --stat "$BASE_SHA" "$HEAD_SHA"; } > "$W/commits.txt"
    cat "$W/commits.txt"
    if [ ! -d "$W/rig/ccache" ] && [ -n "${RIG_CCACHE:-}" ]; then
        cp -al "$RIG_CCACHE" "$W/rig/ccache" 2> /dev/null || { rm -rf "$W/rig/ccache"; cp -a "$RIG_CCACHE" "$W/rig/ccache"; }
    fi
    echo "=== sources ready $(date -Is)"
fi

if step rig; then
    rm -f "$W/rig/RC"
    locked env WORK="$W/rig" TESTS=1 JOBS="$JOBS" \
        DOCKER_ARGS="$LBL --cpu-shares=256 $MEM -e HF_UI_VERSION=$HF_UI_VERSION" \
        bash "$TOOLS/build_llamacpp_docker.sh" "$REF" > "$W/logs/rig.log" 2>&1
    echo "rc=$?" | tee "$W/rig/RC"
    T=$(build_dir "$W/rig" "$HEAD_SHA")
    [ -n "$T" ] && [ -f "$T.tar.gz" ] || { echo "no rig tarball"; grep -a -B2 -A8 -m5 'error' "$W/logs/rig.log" | tail -n 60; finish 1; }
    (cd "$(dirname "$T")" && md5sum "$(basename "$T").tar.gz" && stat -c '%s bytes' "$(basename "$T").tar.gz") | tee "$W/rig/md5.txt"
    (cd "$T/bin" && md5sum *) > "$W/rig/bin-md5-head.txt"
    grep -aE '^(name|commit|web page|avx|highest glibc|check tools):' "$T/BUILDINFO.txt"
    echo "=== rig done $(date -Is)"
fi

if step testonly; then
    # the same clone, the test commit alone; build_llamacpp_docker.sh cleans the tree (git clean -fdx) first
    locked env WORK="$W/rig" TESTS=1 CHECK_TOOLS=0 EXTRA_TARGETS=test-llama-archs JOBS="$JOBS" \
        DOCKER_ARGS="$LBL --cpu-shares=256 $MEM -e HF_UI_VERSION=$HF_UI_VERSION" \
        bash "$TOOLS/build_llamacpp_docker.sh" "$TEST_SHA" > "$W/logs/testonly.log" 2>&1
    echo "testonly rc=$?"
    X=$(build_dir "$W/rig" "$TEST_SHA")
    [ -n "$X" ] && [ -x "$X/bin/test-llama-archs" ] || { echo "no test-only build"; grep -a -B2 -A8 -m5 'error' "$W/logs/testonly.log" | tail -n 60; finish 1; }
    mkdir -p "$W/testonly/bin"
    cp "$X/bin/test-llama-archs" "$X/BUILDINFO.txt" "$W/testonly/bin/"
    (cd "$W/testonly/bin" && md5sum test-llama-archs) | tee "$W/testonly/md5.txt"
    grep -aE '^(name|commit)' "$X/BUILDINFO.txt"
    rm -rf "$X" "$X.tar.gz" "$W/rig/src/build"
    echo "=== testonly done $(date -Is)"
fi

T=$(build_dir "$W/rig" "$HEAD_SHA")
if [ -n "$GPU_STEPS" ]; then
    [ -n "$T" ] && [ -x "$T/bin/test-llama-archs" ] || { echo "no branch build"; finish 1; }
    [ -x "$W/testonly/bin/test-llama-archs" ] || { echo "no test-only build"; finish 1; }
    if [ -n "${JIT_SEED:-}" ] && [ -d "$JIT_SEED" ] && [ -z "$(ls -A "$W/jitcache")" ]; then
        cp -a "$JIT_SEED/." "$W/jitcache/"
    fi
    if [ -n "$PREFLIGHT" ]; then
        "$PREFLIGHT" -g "$GPUS" || { echo "CUDA preflight failed on $GPUS"; finish 1; }
    fi
fi
DR=(docker run --rm $LBL --cpu-shares=256 $MEM "${VOL[@]}" -e "CUDA_CACHE_PATH=$W/jitcache" -e CUDA_CACHE_MAXSIZE=4294967296)
# test-llama-archs in a container on the cards $1 (comma-separated), its output to $2; $3... are env settings, then
# -- and the test's arguments
archs() {
    local cards=$1 out=$2 env=() args=()
    shift 2
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do env+=("$1"); shift; done
    shift
    args=("$@")
    "${DR[@]}" --name "$NAME-archs" --gpus "\"device=$cards\"" "$IMAGE" \
        bash -c "env ${env[*]} timeout 5400 ${args[*]} > $out 2>&1; echo rc=\$? >> $out" > /dev/null 2>&1
    say "$(basename "$out"): $(grep -a -o 'rc=[0-9-]*' "$out" | tail -n 1), $(grep -a 'Summary' "$out" | tail -n 1)"
}

if gstep loop; then
    o=$W/loop
    mkdir -p "$o"
    for b in testonly branch; do
        bin=$W/testonly/bin; [ "$b" = branch ] && bin=$T/bin
        archs "$GPUS" "$o/$b-inkling.log" LLAMA_TEST_ARCHS_LOOP="$SHAPE" -- "$bin/test-llama-archs" --loop-slots -s "$SEED_ARCHS"
        archs "$GPUS" "$o/$b-fixture.log" -- "$bin/test-llama-archs" --loop-slots -s "$SEED_ARCHS"
    done
    echo "=== loop done $(date -Is)"
fi

# test-llama-archs once per model, each in its own process (a model whose tensor-split configuration aborts, as
# qwen4exp's does in the base, then stops only its own run), in one container on the cards $1; output to $2, a line
# "arch <name> rc=<code>" after each model; $3... are env settings, then -- and the binary
archs_each() {
    local cards=$1 out=$2 env=() bin
    shift 2
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do env+=("$1"); shift; done
    shift
    bin=$1
    : > "$out"
    "${DR[@]}" --name "$NAME-archs-$(basename "$out" .log)" --gpus "\"device=$cards\"" "$IMAGE" \
        bash -c "for a in $ARCHS; do env ${env[*]} timeout 900 $bin -a \"^\$a\\\$\" -s $SEED_ARCHS >> $out 2>&1; echo \"arch \$a rc=\$?\" >> $out; done" > "$out.docker" 2>&1
    say "$(basename "$out"): $(grep -c '^arch .* rc=0$' "$out") of $(grep -c '^arch ' "$out") models exit 0;"\
        "not 0: $(grep '^arch ' "$out" | grep -v ' rc=0$' | sed 's/^arch //' | tr '\n' ' ')"
}

if gstep archs; then
    o=$W/archs
    mkdir -p "$o"
    # every architecture name the tree knows (llama-arch.cpp's name table), the same in the base and the branch
    ARCHS=$(git -C "$W/rig/src" show "$BASE_SHA:src/llama-arch.cpp" | grep -oE '\{ *LLM_ARCH_[A-Z0-9_]+, *"[^"]+" *\}' \
        | sed -E 's/.*"([^"]+)".*/\1/' | grep -E '^[A-Za-z0-9_.-]+$' | tr '\n' ' ')
    [ "$(git -C "$W/rig/src" show "$HEAD_SHA:src/llama-arch.cpp" | md5sum)" = "$(git -C "$W/rig/src" show "$BASE_SHA:src/llama-arch.cpp" | md5sum)" ] \
        || echo "llama-arch.cpp differs between the base and the branch"
    echo "$(wc -w <<< "$ARCHS") architectures"
    archs_each "${G[0]}" "$o/base-1.log"   -- "$BASE/bin/test-llama-archs" &
    archs_each "${G[1]}" "$o/branch-1.log" -- "$T/bin/test-llama-archs" &
    wait
    archs_each "$GPUS"   "$o/base-3.log"    -- "$BASE/bin/test-llama-archs"
    archs_each "$GPUS"   "$o/branch-3.log"  -- "$T/bin/test-llama-archs"
    archs_each "$GPUS"   "$o/branch0-3.log" LLAMA_LOOP_SLOTS=0 -- "$T/bin/test-llama-archs"
    echo "=== archs done $(date -Is)"
fi

if gstep tables; then
    python3 -I "$D/tables.py" "$W" "$W/tables" && ls -l "$W/tables"
fi
finish 0
