#!/usr/bin/env bash
# C1251: the CPU logits of three builds on the same random models. Upstream b13338's generic weight-scale loader (#28898)
# no longer asks for optional .scale tensors, so the random models of a b12723-based build (357ead6d8) carry tensors a
# b13338-based one does not, and test-llama-archs' generated models cannot be compared across the merge. Here each build
# scores the model files the candidate's generator writes (test-llama-archs -o, LLAMA_ARCHS_MODEL_DIR):
#   base  357ead6d8 with the LLAMA_ARCHS_MODEL_DIR commit (a check build only)
#   up    upstream b13338 with the same commit (a check build only)
#   head  the candidate, which carries that commit
# and writes or compares each architecture's logits (LLAMA_ARCHS_LOGITS: one batch, then steps of 1-8 tokens).
#   head-vs-base  what the merge changed on the fork (upstream's 615 commits and the merge itself)
#   head-vs-up    what the fork changes on upstream b13338 with every switch unset
#   up-vs-base    upstream's own change, for reference
# Usage: W=<work dir> SRC=<clone holding the three refs> REFS="base=<ref> up=<ref> head=<ref>" [LOCK=<flock file>]
#   [IMAGE=<image with cmake, gcc, ccache>] [CCACHE=<dir>] [JOBS=8] bash archs_files.sh
# Every container: labels pascal-quants=1 and c1251=1, --cpu-shares=256, no network; CPU only.
set -uo pipefail
W=${W:?W=<work dir>}
SRC=${SRC:?SRC=<clone>}
REFS=${REFS:?REFS=\"base=<ref> up=<ref> head=<ref>\"}
IMAGE=${IMAGE:-pq-replay-build:24.04}
CCACHE=${CCACHE:-$W/ccache}
JOBS=${JOBS:-8}
LBL="--label pascal-quants=1 --label c1251=1"
mkdir -p "$W/logs" "$W/k" "$CCACHE"
rm -f "$W/DONE"
say() { echo "$(date +%H:%M:%S) $*"; }
locked() { if [ -n "${LOCK:-}" ]; then flock -w 21600 "$LOCK" "$@"; else "$@"; fi; }

for pair in $REFS; do
    name=${pair%%=*}; ref=${pair#*=}
    t=$W/t-$name
    [ -e "$t/.git" ] || git -C "$SRC" worktree add -q --detach "$t" "$ref"
    git -C "$t" checkout -q --force --detach "$ref"
    say "build $name ($ref = $(git -C "$t" rev-parse --short "$ref"))"
    locked docker run --rm $LBL --cpu-shares=256 --memory=16g --network none --user "$(id -u):$(id -g)" \
        -v "$W:$W" -v "$SRC:$SRC:ro" -w "$t" -e CCACHE_DIR="$CCACHE" -e HOME=/tmp --entrypoint bash "$IMAGE" -c "
        cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF \
            -DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF \
            -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_AVX_VNNI=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON \
            -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache > /dev/null &&
        cmake --build build -j $JOBS --target test-llama-archs" > "$W/logs/build-$name.log" 2>&1
    say "build $name rc=$?"
done

run() { # name build ro|rw env...: one process per architecture, so a crash ends only its own architecture
    local name=$1 b=$2 mode=$3; shift 3
    local ro=""; [ "$mode" = ro ] && ro="-v $W/k:$W/k:ro" # the comparisons only read: no file is written for a gap
    : > "$W/logs/$name.log"
    for a in $(ls "$W/models" | sed -E 's/-(dense|moe)\.gguf$//' | sort -u); do
        docker run --rm $LBL --cpu-shares=256 --memory=16g --network none --user "$(id -u):$(id -g)" -v "$W:$W" $ro -e HOME=/tmp \
            --entrypoint bash "$IMAGE" -c "env $* nice -n 19 timeout 1800 $W/t-$b/build/bin/test-llama-archs -b CPU -s 1 -a '^$a\$' 2>&1 |
                sed 's/\x1b\[[0-9;]*m//g' >> $W/logs/$name.log; echo \"$name $a rc=\${PIPESTATUS[0]}\" >> $W/rc.txt"
    done
}

rm -rf "$W/models" && mkdir -p "$W/models"
docker run --rm $LBL --cpu-shares=256 --memory=16g --network none --user "$(id -u):$(id -g)" -v "$W:$W" -e HOME=/tmp \
    --entrypoint bash "$IMAGE" -c "$W/t-head/build/bin/test-llama-archs -s 1 -o $W/models > $W/logs/models.log 2>&1"
say "models written: $(ls "$W/models" | wc -l)"

rm -f "$W/rc.txt" "$W"/k/*.f32
run base-write base rw LLAMA_ARCHS_MODEL_DIR="$W/models" LLAMA_ARCHS_LOGITS="$W/k/base-"
run up-write   up   rw LLAMA_ARCHS_MODEL_DIR="$W/models" LLAMA_ARCHS_LOGITS="$W/k/up-"
run head-vs-base head ro LLAMA_ARCHS_MODEL_DIR="$W/models" LLAMA_ARCHS_LOGITS="$W/k/base-"
run head-vs-up   head ro LLAMA_ARCHS_MODEL_DIR="$W/models" LLAMA_ARCHS_LOGITS="$W/k/up-"
run up-vs-base   up   ro LLAMA_ARCHS_MODEL_DIR="$W/models" LLAMA_ARCHS_LOGITS="$W/k/base-"
for f in head-vs-base head-vs-up up-vs-base; do
    say "$f: compared $(grep -ac 'logits against' "$W/logs/$f.log"), differ $(grep -a 'logits against' "$W/logs/$f.log" | grep -vc ', 0 of ')"
done
for f in base-write up-write; do say "$f: files $(ls "$W"/k/"${f%-write}"-*.f32 2>/dev/null | wc -l)"; done
echo 0 > "$W/DONE"
