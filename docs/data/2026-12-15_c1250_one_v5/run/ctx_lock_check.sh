#!/usr/bin/env bash
# C1250: ctest's two runs of test-llama-context (plain, and test-llama-context-rs-replay with LLAMA_RS_REPLAY=1, which
# the rs-replay branch added) share their working folder and name each model's state file and captured log after the
# model alone, so with ctest -j they can read each other's files. This builds the two tests' programs on the processor
# (test-llama-archs writes the random models, test-llama-context runs the cases) from HEAD_SHA, runs ctest on the three
# tests (the models' fixture and the two runs) one at a time and two at a time, then applies PATCH (the fix: a
# RESOURCE_LOCK shared by both runs), configures again and runs them two at a time REPEAT times.
# Env: W (work folder), SRC (a llama.cpp clone holding HEAD_SHA), HEAD_SHA, PATCH, [CCACHE_SEED=<ccache folder>]
# [IMAGE=pq-c565-cpu:24.04] [JOBS=8] [REPEAT=3] [LBL=docker labels]. Writes $W/<arm>.log and $W/summary.txt.
set -uo pipefail
: "${W:?}" "${SRC:?}" "${HEAD_SHA:?}" "${PATCH:?}"
IMAGE=${IMAGE:-pq-c565-cpu:24.04}
JOBS=${JOBS:-8}
REPEAT=${REPEAT:-3}
LBL=${LBL:---label pascal-quants=1 --label c1250=1}
T=$W/tree
B=$T/build
mkdir -p "$T"
[ -d "$W/ccache" ] || { [ -n "${CCACHE_SEED:-}" ] && cp -al "$CCACHE_SEED" "$W/ccache"; }
rm -rf "$T/src" && mkdir -p "$T/src"
git -C "$SRC" archive "$HEAD_SHA" | tar -x -C "$T/src" || exit 1
box() { docker run --rm $LBL --cpu-shares=256 --memory=16g --memory-swap=16g --network none -v "$W:$W" \
    -e CCACHE_DIR="$W/ccache" -e CCACHE_BASEDIR="$T" "$IMAGE" bash -c "$1"; }
configure() {
    box "cmake -S $T/src -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON \
        -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DGGML_RPC=ON > $W/cmake-$1.log 2>&1"
}
ctest_arm() {  # <name> <jobs>
    box "cd $B && nice -n 19 ctest -j $2 --timeout 1800 --output-on-failure \
        -R '^(test-generate-models|test-llama-context|test-llama-context-rs-replay)\$'" > "$W/$1.log" 2>&1
    echo "$1 (ctest -j $2) rc=$?: $(grep -a 'tests passed, ' "$W/$1.log" | tail -n 1);" \
        "failed: $(sed -n '/The following tests FAILED:/,$p' "$W/$1.log" | grep -aE '^\s+[0-9]+ - ' | sed -E 's/^\s+[0-9]+ - //; s/ \(.*//' | tr '\n' ' ')" \
        | tee -a "$W/summary.txt"
}
: > "$W/summary.txt"
configure head && box "nice -n 19 cmake --build $B -j $JOBS --target test-llama-archs test-llama-context > $W/build.log 2>&1" \
    || { echo "build failed" | tee -a "$W/summary.txt"; exit 1; }
ctest_arm head-j1 1
ctest_arm head-j2 2
(cd "$T/src" && patch -p1 < "$PATCH") > "$W/patch.log" 2>&1 || { echo "patch failed" | tee -a "$W/summary.txt"; exit 1; }
configure fix
for i in $(seq 1 "$REPEAT"); do ctest_arm "fix-j2-$i" 2; done
echo "done $(date -Is)" >> "$W/summary.txt"
