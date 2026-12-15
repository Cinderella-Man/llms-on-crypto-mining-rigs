#!/usr/bin/env bash
# C624 (Q1109, 2026-12-15): window lookahead for Flash-Next's MTP draft (LLAMA_SPEC_LOOKAHEAD, off by default) on the
# branch pascal-p106-v5-lookahead (two commits on pascal-p106-v5-rs-replay 5a1238905: the state flag
# LLAMA_STATE_SEQ_FLAGS_ROLLBACK with its test, then the server's switch), on a build machine with three RTX 3090 cards.
# Correctness and counts only: nothing is timed.
# CPU steps (STEPS, in this order):
#   src   a local clone of CLONE (a llama.cpp clone holding the base commit), the fork as remote "fork", the branch
#         fetched and checked against HEAD_SHA; compiler caches hard-linked from RIG_CCACHE and CPU_CCACHE
#   rig   the head's rig tarball: scripts/build_llamacpp_docker.sh REF with TESTS=1 and EXTRA_TARGETS (default
#         test-llama-context, so the cards can run it), the web page pinned (HF_UI_VERSION), under LOCK; md5s
#   cpu   a CPU build (GGML_CUDA=OFF) of the head's test-llama-archs and test-llama-context, then ctest's
#         test-generate-models, test-llama-context (LLAMA_RS_REPLAY unset) and test-llama-context-rs-replay
#         (LLAMA_RS_REPLAY=1), verbose, so the logs hold every model's row of cases (the new ones: lookahead,
#         lookahead_p)
# GPU steps (GPU_STEPS, in this order, after the CPU steps; BASE = the parent branch's rig tarball, unpacked):
#   ctx   test-llama-context --models on the random models of the cpu step's ctest (test-llama-archs -s 1, in
#         $W/cpu/build/tests/test-models), on the first card, LLAMA_RS_REPLAY unset and set: the recurrent-state cases
#         (CTX_TEST, a --test pattern), GGML_SCHED_DEBUG_REALLOC=CTX_REALLOC (default 0: with 1 the cards abort at an
#         attention-only model, C1238)
#   load  Swift Qwen3.8-Flash-Next with its MTP draft and its v5 preset (release/flash-next-v5/settings.env), every
#         switch the preset does not set at its default, the layer split changed to the cards (-ts 1,1,1), the fork's
#         compute-6.1-only paths forced as on a P106 (scripts/pascal_forced.sh): one llama-server per arm (ARMS: label
#         and environment; the base arm runs BASE's binaries), three requests (/completion, 256 tokens, no prompt
#         cache, the tokens returned): C947's coding request and C912's prose one greedy (temperature 0, top-k 1), the
#         coding one again with the preset's sampling (seed 1, the end of turn ignored: raw, without the chat template,
#         its first draw is the end of turn); memory per card after the load and after the requests,
#         /metrics, the server's lookahead and store lines; token lists, drafted and accepted counts compared
# Usage: W=<work dir> CLONE=<clone> REPO=<folder with build_llamacpp_docker.sh pascal_forced.sh and
#   release/flash-next-v5/settings.env> HEAD_SHA=<branch commit> BASE_DIR=<the parent's unpacked tarball>
#   FN=<Flash-Next's first shard> DRAFT=<its MTP draft> [RIG_CCACHE=<dir>] [CPU_CCACHE=<dir>] [JIT_SEED=<PTX JIT cache>]
#   [LOCK=<flock file>] [MOUNTS='<folders the containers mount at the same paths, read only>'] [GPUS=0,1,2] [STEPS=...]
#   [GPU_STEPS=...] [JOBS=8] [GPU_LOCK_DIR=<a folder the machine's GPU users take with mkdir>] [ARMS=...] [LOAD_OUT=load]
#   bash run.sh
# Each GPU step takes GPU_LOCK_DIR (mkdir, waiting up to 4 h) and gives it back (rmdir) when it ends, so that other
# users of the cards get them between steps.
# Every container: labels pascal-quants=1 and TAG=1 (default c624), --cpu-shares=256; the CPU ones --memory=16g and no network.
# Done when $W/DONE.$TAG exists (it holds the exit code).
set -uo pipefail
W=${W:?W=<work dir>}
REPO=${REPO:?REPO=<folder with the scripts>}
REF=${REF:-fork/pascal-p106-v5-lookahead}
HEAD_SHA=${HEAD_SHA:?HEAD_SHA=<the branch commit>}
FORK_URL=${FORK_URL:-https://github.com/Cinderella-Man/miner-llama}
HF_UI_VERSION=${HF_UI_VERSION:-b12722}
EXTRA_TARGETS=${EXTRA_TARGETS:-test-llama-context}
STEPS=${STEPS:-src rig cpu}
GPU_STEPS=${GPU_STEPS:-}
GPUS=${GPUS:-0,1,2}
JOBS=${JOBS:-8}
PORT=${PORT:-18947}
LOAD_TIMEOUT=${LOAD_TIMEOUT:-1800}
IMAGE=${IMAGE:-nvidia/cuda:12.9.2-devel-ubuntu24.04}
CPU_IMAGE=${CPU_IMAGE:-pq-c565-cpu:24.04}
# shellcheck disable=SC1091
. "$REPO/pascal_forced.sh" || { echo "no $REPO/pascal_forced.sh"; exit 1; }
TAG=${TAG:-c624}  # the containers' label: two parts of the run started apart stop only their own
LBL="--label pascal-quants=1 --label $TAG=1"
OWN="--filter label=$TAG=1"
MEM="--memory=16g --memory-swap=16g"
IFS=, read -ra GA <<< "$GPUS"
TS=${TS:-$(printf '1,%.0s' "${GA[@]}")}; TS=${TS%,}
G0=${GA[0]}
CTX_TESTS='^(test-generate-models|test-llama-context|test-llama-context-rs-replay)$'
mkdir -p "$W/cpu" "$W/rig" "$W/logs" "$W/checks"
rm -f "$W/DONE.$TAG"
step()  { [[ " $STEPS " == *" $1 "* ]]; }
gstep() { [[ " $GPU_STEPS " == *" $1 "* ]]; }
locked() { if [ -n "${LOCK:-}" ]; then flock -w 21600 "$LOCK" "$@"; else "$@"; fi; }
say() { echo "$(date +%H:%M:%S) $*"; }
HELD=0
gpu_take() {  # <step>
    [ -n "${GPU_LOCK_DIR:-}" ] || return 0
    local t0; t0=$(date +%s)
    until mkdir "$GPU_LOCK_DIR" 2> /dev/null; do
        [ $(( $(date +%s) - t0 )) -lt 14400 ] || { say "gpu lock: not free after 4 h, $1 skipped"; return 1; }
        sleep 20
    done
    HELD=1; say "gpu lock taken for $1 (waited $(( $(date +%s) - t0 )) s)"
}
gpu_give() {
    [ "$HELD" = 1 ] || return 0
    rmdir "$GPU_LOCK_DIR" && HELD=0; say "gpu lock released"
}
finish() {
    wait
    gpu_give
    # shellcheck disable=SC2086
    docker ps -q $OWN | xargs -r docker stop > /dev/null
    echo "=== end $(date -Is) rc=$1"; echo "$1" > "$W/DONE.$TAG"; exit "$1"
}
head_rig() { ls -d "$W"/rig/llama.cpp-*-"${HEAD_SHA:0:9}"-* 2>/dev/null | grep -v '\.tar\.gz$' | head -n 1; }
export LC_ALL=C
echo "=== start $(date -Is): $REF ($HEAD_SHA); steps: $STEPS; GPU steps: $GPU_STEPS"

S=$W/rig/src # where build_llamacpp_docker.sh (WORK=$W/rig) looks for its clone
if step src; then
    : "${CLONE:?CLONE=<llama.cpp clone>}"
    if [ ! -d "$S/.git" ]; then
        git clone -q --no-checkout "$CLONE" "$S" || finish 1
        git -C "$S" fetch -q "$CLONE" 'refs/remotes/*:refs/remotes/*'
        git -C "$S" remote set-url origin https://github.com/ggml-org/llama.cpp
    fi
    git -C "$S" remote get-url fork > /dev/null 2>&1 || git -C "$S" remote add fork "$FORK_URL"
    git -C "$S" remote set-url fork "$FORK_URL"
    git -C "$S" fetch -q fork "${REF#fork/}:refs/remotes/$REF" || finish 1
    got=$(git -C "$S" rev-parse "refs/remotes/$REF")
    echo "$REF = $got"
    [ "$got" = "$HEAD_SHA" ] || { echo "$REF moved: stop"; finish 1; }
    git -C "$S" log --oneline --first-parent -3 "$HEAD_SHA" > "$W/commits.txt"; cat "$W/commits.txt"
    [ -d "$W/rig/ccache" ] || { [ -n "${RIG_CCACHE:-}" ] && cp -al "$RIG_CCACHE" "$W/rig/ccache"; }
    [ -d "$W/cpu/ccache" ] || { [ -n "${CPU_CCACHE:-}" ] && cp -al "$CPU_CCACHE" "$W/cpu/ccache"; }
    echo "=== sources ready $(date -Is)"
fi

if step rig; then
    rm -f "$W/rig/RC"
    locked env WORK="$W/rig" TESTS=1 JOBS="$JOBS" EXTRA_TARGETS="$EXTRA_TARGETS" \
        DOCKER_ARGS="$LBL --cpu-shares=256 $MEM -e HF_UI_VERSION=$HF_UI_VERSION" \
        bash "$REPO/build_llamacpp_docker.sh" "$REF" > "$W/logs/rig.log" 2>&1
    echo "rc=$?" | tee "$W/rig/RC"
    T=$(head_rig)
    [ -n "$T" ] && [ -f "$T.tar.gz" ] || { echo "no rig tarball"; finish 1; }
    (cd "$(dirname "$T")" && md5sum "$(basename "$T").tar.gz" && stat -c '%s bytes' "$(basename "$T").tar.gz") | tee "$W/rig/md5.txt"
    grep -a -E '^(name|commit|check tools)' "$T/BUILDINFO.txt"
    (cd "$T/bin" && md5sum *) > "$W/rig/bin-md5.txt"
    echo "warnings: $(grep -acE 'warning:|warning #[0-9]' "$W/logs/rig.log")"
    echo "=== rig done $(date -Is)"
fi

# ---------------------------------------------------------------------------------------------------- CPU tests
C=$W/cpu
CB=$C/build
cpu_box() { docker run --rm $LBL --cpu-shares=256 $MEM --network none -v "$W:$W" -e CCACHE_DIR="$C/ccache" -e CCACHE_BASEDIR="$C" "$CPU_IMAGE" "$@"; }
cpu_build() {  # <log>
    locked docker run --rm $LBL --cpu-shares=256 $MEM --network none -v "$W:$W" -e CCACHE_DIR="$C/ccache" -e CCACHE_BASEDIR="$C" \
        "$CPU_IMAGE" bash -c "cmake -S $C/src -B $CB -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON \
            -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
            > $1.cmake 2>&1 && nice -n 19 cmake --build $CB -j $JOBS --target test-llama-archs test-llama-context > $1 2>&1"
}
cpu_ctest() {  # <log>
    cpu_box bash -c "cd $CB && nice -n 19 ctest -V --timeout 3600 -R '$CTX_TESTS'" > "$1" 2>&1
    local rc=$?
    echo "$(basename "$1"): rc=$rc; $(grep -a 'tests passed, ' "$1" | tail -n 1)"
    sed -n '/The following tests FAILED:/,$p' "$1" | grep -aE '^\s+[0-9]+ - '
}
if step cpu; then
    rm -rf "$C/src" && mkdir -p "$C/src"
    git -C "$S" archive "$HEAD_SHA" | tar x -C "$C/src" || finish 1
    cpu_build "$C/build.log"; echo "cpu build rc=$?"
    cpu_ctest "$C/ctest.log"
    echo "=== cpu done $(date -Is)"
fi

# ---------------------------------------------------------------------------------------------------- GPU steps
if [ -n "$GPU_STEPS" ]; then
    T=$(head_rig); B0=${BASE_DIR:-}
    [ -n "$T" ] && [ -d "$B0/bin" ] || { echo "gpu: no head or base build"; finish 1; }
    mkdir -p "$W/jitcache"
    if [ -n "${JIT_SEED:-}" ] && [ -d "$JIT_SEED" ] && [ -z "$(ls -A "$W/jitcache")" ]; then cp -a "$JIT_SEED/." "$W/jitcache/"; fi
    VOL=()
    for m in ${MOUNTS:-}; do VOL+=(-v "$m:$m:ro"); done
    VOL+=(-v "$W:$W")
    DR=(docker run --rm $LBL --cpu-shares=256 "${VOL[@]}" -e "CUDA_CACHE_PATH=$W/jitcache" -e CUDA_CACHE_MAXSIZE=4294967296)
fi
preflight() {  # <cards> <tag>
    [ -n "${PREFLIGHT:-}" ] || return 0
    $PREFLIGHT -g "$1" > "$W/checks/preflight-$2.txt" 2>&1; local rc=$?; say "preflight $2 rc=$rc"; return $rc
}

CTX_MODELS=${CTX_MODELS:-$W/cpu/build/tests/test-models}
CTX_TEST=${CTX_TEST:-^(rollback|rollback_bound|store_at|store_at_p|store_pend|store_pend_p|lookahead|lookahead_p)$}
CTX_REALLOC=${CTX_REALLOC:-0}
if gstep ctx; then
    o=$W/ctx; mkdir -p "$o"
    echo "ctx models: $(ls "$CTX_MODELS"/*.gguf 2>/dev/null | wc -l) in $CTX_MODELS"
    (cd "$CTX_MODELS" && md5sum ./*.gguf) > "$o/models.md5" 2> /dev/null
fi
if gstep ctx && gpu_take ctx; then
    preflight "$G0" ctx
    for arm in off on; do
        env_arm="GGML_SCHED_DEBUG_REALLOC=$CTX_REALLOC"; [ $arm = on ] && env_arm="$env_arm LLAMA_RS_REPLAY=1"
        say "ctx $arm"
        "${DR[@]}" --gpus "\"device=$G0\"" "$IMAGE" bash -c "env $env_arm $T/bin/test-llama-context --models $CTX_MODELS --test '$CTX_TEST'" \
            2>&1 | sed 's/\x1b\[[0-9;]*m//g' > "$o/$arm-realloc$CTX_REALLOC.log"
        echo "ctx $arm (GGML_SCHED_DEBUG_REALLOC=$CTX_REALLOC) rc=${PIPESTATUS[0]}" | tee -a "$o/rc.txt"
    done
    gpu_give
fi

if gstep load && [ -n "${FN_WAIT:-}" ]; then
    t0=$(date +%s)
    while [ ! -e "$FN_WAIT" ] && [ $(( $(date +%s) - t0 )) -lt 7200 ]; do sleep 30; done
    say "model files: $([ -e "$FN_WAIT" ] && echo ready || echo 'not ready after 2 h')"
fi
if gstep load && { [ -z "${FN_WAIT:-}" ] || [ -e "$FN_WAIT" ]; } && gpu_take load; then
    : "${FN:?}" "${DRAFT:?}"
    ARMS=${ARMS:-"head: head-la:LLAMA_SPEC_LOOKAHEAD=1 head-la0:LLAMA_SPEC_LOOKAHEAD=1,LLAMA_SPEC_LOOKAHEAD_FLOOR=0 head-lanever:LLAMA_SPEC_LOOKAHEAD=1,LLAMA_SPEC_LOOKAHEAD_FLOOR=2 head-replay:LLAMA_RS_REPLAY=1 head-la-replay:LLAMA_SPEC_LOOKAHEAD=1,LLAMA_RS_REPLAY=1 head-la0-replay:LLAMA_SPEC_LOOKAHEAD=1,LLAMA_SPEC_LOOKAHEAD_FLOOR=0,LLAMA_RS_REPLAY=1 base:"}
    preflight "$GPUS" load
    o=$W/${LOAD_OUT:-load}; mkdir -p "$o"  # LOAD_OUT: another folder for a second pass
    P_CODE='Write a Python function that parses an ISO 8601 date string into a datetime object, then three pytest tests for it.'
    P_PROSE='Explain in one paragraph how a hash map handles collisions, then give one example in Python.'
    unset PRESET_MODEL PRESET_DRAFT PRESET_ENV PRESET_ARGS
    # shellcheck disable=SC1091
    . "$REPO/release/flash-next-v5/settings.env"
    M_ENV="$PRESET_ENV $(pascal_force_preset "$PRESET_ENV")"
    M_ARGS=$(sed -E "s/-ts [0-9,]+/-ts $TS/" <<< "$PRESET_ARGS")
    [[ "$M_ARGS" == *"-ts $TS"* ]] || { say "no -ts in the preset to change"; finish 1; }
    load() {  # <label> <bin folder> [<extra environment>]
        local d=$o/$1 c=$TAG-$1 up=0 t0 p body env_all="$M_ENV ${3:-}"
        mkdir -p "$d"
        docker rm -f "$c" > /dev/null 2>&1
        printf 'env: %s\nargs: -m %s -md %s %s\nbin: %s\n' "$env_all" "$FN" "$DRAFT" "$M_ARGS" "$2" > "$d/command.txt"
        md5sum "$2/llama-server" >> "$d/command.txt"
        say "load $1: $2"
        # shellcheck disable=SC2086
        "${DR[@]}" -d --name "$c" --gpus "\"device=$GPUS\"" -p "127.0.0.1:$PORT:$PORT" "$IMAGE" \
            bash -c "env $env_all $2/llama-server -m $FN -md $DRAFT $M_ARGS --host 0.0.0.0 --port $PORT --metrics --no-webui \
                > $d/server.log 2>&1; echo rc=\$? > $d/server.rc" > /dev/null
        t0=$(date +%s)
        while [ $(( $(date +%s) - t0 )) -lt "$LOAD_TIMEOUT" ]; do
            if curl -sf -m 5 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then up=1; break; fi
            docker ps -q --filter "name=^$c\$" | grep -q . || break
            sleep 5
        done
        echo "up=$up after $(( $(date +%s) - t0 )) s" > "$d/load.txt"
        if [ $up = 1 ]; then
            sleep 20
            nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -i "$GPUS" > "$d/mem.csv"
            for p in code prose sampled; do
                if [ $p = prose ]; then body=$P_PROSE; else body=$P_CODE; fi
                if [ $p = sampled ]; then smp='"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0, "ignore_eos": true'; else smp='"temperature": 0, "top_k": 1'; fi
                printf '{"prompt": "%s", "n_predict": 256, %s, "seed": 1, "cache_prompt": false, "return_tokens": true}' "$body" "$smp" |
                    curl -s -m 900 -H 'Content-Type: application/json' -d @- "http://127.0.0.1:$PORT/completion" \
                    > "$d/reply-$p.json" 2> "$d/reply-$p.err"
                say "  $1 $p: $(wc -c < "$d/reply-$p.json") B of JSON"
            done
            curl -s -m 30 "http://127.0.0.1:$PORT/metrics" > "$d/metrics.txt" 2> /dev/null
            nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -i "$GPUS" > "$d/mem-after.csv"
        fi
        docker stop -t 60 "$c" > /dev/null 2>&1
        docker rm -f "$c" > /dev/null 2>&1
        grep -a -E 'llama_memory_recurrent|recurrent.*MiB|memory_size|RS buffer|R \(|replay|state store|LOOKAHEAD|lookahead|C624' "$d/server.log" > "$d/memory-lines.txt"
        say "load $1: $(cat "$d/load.txt")"
    }
    compare() {  # <label a> <label b>
        local p
        for p in code prose sampled; do
            python3 -I - "$o/$1/reply-$p.json" "$o/$2/reply-$p.json" <<'EOF' | sed "s/^/$p $1-$2: /" | tee -a "$o/compare.txt"
import json, sys
def reply(p):
    try:
        d = json.load(open(p))
    except Exception:
        return None
    t = d.get("timings", {})
    return (d.get("tokens"), d.get("content", ""), (t.get("draft_n"), t.get("draft_n_accepted")),
            (t.get("draft_steps"), t.get("lookahead_n"), t.get("lookahead_held"), t.get("lookahead_dropped")))
a, b = reply(sys.argv[1]), reply(sys.argv[2])
if a is None or b is None or a[0] is None or b[0] is None:
    print("a reply is missing or not JSON")
    sys.exit(0)
same = a[0] == b[0]
n = next((i for i, (x, y) in enumerate(zip(a[0], b[0])) if x != y), min(len(a[0]), len(b[0])))
print(f"tokens {len(a[0])} and {len(b[0])}; {'the same token ids' if same else f'first difference at token {n}'}; "
      f"text {'the same' if a[1] == b[1] else 'other'} ({len(a[1])} and {len(b[1])} chars); drafted, accepted {a[2]} and {b[2]}; "
      f"steps, lookahead windows, held, dropped {a[3]} and {b[3]}")
EOF
        done
    }
    : > "$o/compare.txt"
    for a in $ARMS; do
        lbl=${a%%:*}; e=${a#*:}; e=${e//,/ }
        if [ "$lbl" = base ]; then load "$lbl" "$B0/bin" "$e"; else load "$lbl" "$T/bin" "$e"; fi
    done
    for a in $ARMS; do
        lbl=${a%%:*}
        [ "$lbl" = head ] || compare head "$lbl"
    done
    gpu_give
fi

finish 0
