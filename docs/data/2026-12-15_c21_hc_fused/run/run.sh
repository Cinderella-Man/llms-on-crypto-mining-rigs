#!/usr/bin/env bash
# C21 (Q439): builds the fork branch with GGML_CUDA_HC_FUSED (the hyper-connection read in two kernels) and checks it.
# Runs on the build machine, from a folder holding this script and scripts/build_llamacpp_docker.sh:
#   W=<work folder> REPO=<folder with run.sh and build_llamacpp_docker.sh> CLONE=<a llama.cpp clone with the fork's
#   history> HEAD_SHA=<the branch's commit> BASE=<the base build's unpacked rig folder> [CCACHE_SEED=<a ccache folder>]
#   [LOCK=<flock file shared by builds>] [GPU_LOCK=<flock file for the cards>] [GPU=<card index>] [JOBS=8]
#   [HF_UI_VERSION=b<N>] [STEPS="src rig res archs"] bash run.sh
#   GPU steps also: GPUS=<cards, e.g. 0,1> TS=<their split, e.g. 1,1> MODEL=<Flash-Next's first shard> DRAFT=<its MTP
#   draft> PRESET=<release/flash-next-v5/settings.env> MOUNTS="<folders the model, draft and base build are in>"
#   [NSYS=<nsys path, the same inside the container>] [JIT_SEED=<a PTX JIT cache to start from>]; pascal_forced.sh in
#   REPO. GPU_LOCK is a directory that each GPU step makes (mkdir) and removes, waiting while it exists
# Steps:
#   src    the clone in $W/rig/src, the branch fetched from the fork, the compiler cache seeded
#   rig    scripts/build_llamacpp_docker.sh with TESTS=1 (the rig tarball: compute 6.1 code and PTX, no AVX)
#   res    registers, spills and shared memory of the new kernels (cuobjdump on test-backend-ops)
#   archs  test-llama-archs on the CPU: the base writes every architecture's logits, then the branch compares with
#          GGML_CUDA_HC_FUSED unset and set (qwen4exp's node order changes with it; the values must not)
#   tbo    test-backend-ops on one card (GPU): HC_READ and HC_WRITE with the switch at 2, unset, and with the fault
#   greedy Flash-Next's greedy replies (the v5 preset with the P106's paths forced, its MTP draft, so verify passes of
#          up to 4 tokens): the base build, the branch unset, the branch at 2 with kernel 1 at a P106's 4 rows a warp
#   compare the greedy step's replies compared again (no card)
#   probs  the unset and on arms again with each token's top-5 probabilities: the two arms' at the first difference
#   kld    KLD on TEXT against the unfused nodes at 4-token micro-batches: the fused read at 4, the unfused at 2 (GPU)
#   count  kernels per decoded token (llama-bench tg 16 less tg 8) and per 4-token pass (pp4 four times less twice), by
#          kernel name, under nsys with each CUDA graph's nodes traced, unset and at 2
set -uo pipefail
: "${W:?}" "${REPO:?}" "${HEAD_SHA:?}"
JOBS=${JOBS:-8}
STEPS=${STEPS:-src rig res archs}
FORK_URL=${FORK_URL:-https://github.com/Cinderella-Man/miner-llama}
REF=${REF:-fork/pascal-p106-v5-hc-fused}
IMAGE=${IMAGE:-nvidia/cuda:12.9.2-devel-ubuntu24.04}
LBL=${LBL:---label pascal-quants=1 --label c21=1}
GPU=${GPU:-0}
mkdir -p "$W/logs" "$W/checks"
step() { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }
locked() { if [ -n "${LOCK:-}" ]; then flock -w 21600 "$LOCK" "$@"; else "$@"; fi; }
head_rig() { ls -d "$W"/rig/llama.cpp-*-"${HEAD_SHA:0:9}"-* 2>/dev/null | grep -v '\.tar\.gz$' | head -n 1; }
finish() { date -Is > "$W/DONE.${STEPS// /-}"; exit "$1"; }
# the cards' lock is a directory (mkdir is atomic): taken for each GPU step, waited for while another job holds it,
# released at the step's end and on any exit
GL_HELD=0
glock() {
    [ -n "${GPU_LOCK:-}" ] || return 0
    local t0
    t0=$(date +%s)
    until mkdir "$GPU_LOCK" 2> /dev/null; do
        [ $(( $(date +%s) - t0 )) -gt 21600 ] && { echo "gpu lock not free after 6 h: stop"; finish 1; }
        sleep 30
    done
    GL_HELD=1
    echo "gpu lock taken $(date -Is) (waited $(( $(date +%s) - t0 )) s)"
}
gunlock() {
    [ "$GL_HELD" = 1 ] || return 0
    rmdir "$GPU_LOCK" && GL_HELD=0
    echo "gpu lock released $(date -Is)"
}
trap 'gunlock' EXIT
gpu_docker() {
    VOL=(-v "$W:$W")
    for m in ${MOUNTS:-}; do VOL+=(-v "$m:$m:ro"); done
    mkdir -p "$W/jitcache"
    if [ -n "${JIT_SEED:-}" ] && [ -d "$JIT_SEED" ] && [ -z "$(ls -A "$W/jitcache")" ]; then cp -a "$JIT_SEED/." "$W/jitcache/"; fi
    DR=(docker run --rm $LBL --cpu-shares=256 "${VOL[@]}" -e "CUDA_CACHE_PATH=$W/jitcache" -e CUDA_CACHE_MAXSIZE=4294967296)
}
echo "=== start $(date -Is): $REF ($HEAD_SHA); steps: $STEPS"

if step src; then
    S=$W/rig/src
    mkdir -p "$W/rig"
    if [ ! -d "$S/.git" ]; then
        git clone -q --no-checkout "${CLONE:?}" "$S" || finish 1
        git -C "$S" fetch -q "$CLONE" 'refs/remotes/*:refs/remotes/*'
        git -C "$S" remote set-url origin https://github.com/ggml-org/llama.cpp
    fi
    git -C "$S" remote get-url fork > /dev/null 2>&1 || git -C "$S" remote add fork "$FORK_URL"
    git -C "$S" fetch -q fork "${REF#fork/}:refs/remotes/$REF" || finish 1
    got=$(git -C "$S" rev-parse "refs/remotes/$REF")
    echo "$REF = $got"
    [ "$got" = "$HEAD_SHA" ] || { echo "$REF is not $HEAD_SHA: stop"; finish 1; }
    [ -d "$W/rig/ccache" ] || { [ -n "${CCACHE_SEED:-}" ] && cp -al "$CCACHE_SEED" "$W/rig/ccache"; }
    echo "=== sources ready $(date -Is)"
fi

if step rig; then
    locked env WORK="$W/rig" TESTS=1 JOBS="$JOBS" \
        DOCKER_ARGS="$LBL --cpu-shares=256 -e HF_UI_VERSION=${HF_UI_VERSION:-b12722}" \
        bash "$REPO/build_llamacpp_docker.sh" "$REF" > "$W/logs/rig.log" 2>&1
    echo "rig build rc=$?"
    T=$(head_rig)
    [ -n "$T" ] && [ -f "$T.tar.gz" ] || { echo "no rig tarball"; finish 1; }
    (cd "$(dirname "$T")" && md5sum "$(basename "$T").tar.gz" && stat -c '%s bytes' "$(basename "$T").tar.gz") | tee "$W/checks/md5.txt"
    (cd "$T/bin" && md5sum llama-server test-backend-ops test-llama-archs llama-cli 2>/dev/null) | tee -a "$W/checks/md5.txt"
    grep -a -n -i -E 'hc-fused|qwen4exp\.cpp|test-backend-ops\.cpp' "$W/logs/rig.log" | grep -a -i -E 'warning|error' > "$W/checks/warnings-new.txt"
    echo "warnings in the changed files: $(wc -l < "$W/checks/warnings-new.txt")"
    echo "=== rig done $(date -Is)"
fi

if step res; then
    T=$(head_rig)
    docker run --rm $LBL --cpu-shares=256 --network none -v "$T:/head:ro" "$IMAGE" bash -c \
        'cuobjdump --dump-resource-usage /head/bin/test-backend-ops 2>/dev/null | grep -A1 -E "Function .*hcf_" | \
         paste - - - 2>/dev/null | sed "s/[[:space:]]\+/ /g"' > "$W/checks/resources.txt"
    echo "kernels: $(grep -c hcf_ "$W/checks/resources.txt")"
    sed -n '1,40p' "$W/checks/resources.txt"
    echo "=== res done $(date -Is)"
fi

if step archs; then
    T=$(head_rig)
    K=$W/checks/archs
    rm -rf "$K" && mkdir -p "$K"
    docker run --rm $LBL --cpu-shares=256 --network none -v "${BASE:?}:/base:ro" -v "$T:/head:ro" -v "$K:/k" "$IMAGE" bash -c '
        mkdir -p /tmp/stub && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/stub/libcuda.so.1
        export LD_LIBRARY_PATH=/tmp/stub:${LD_LIBRARY_PATH:-}
        run() { env $3 nice -n 19 timeout 3600 $2/test-llama-archs -b CPU -s 1 2>&1 | sed "s/\x1b\[[0-9;]*m//g" > /k/$1.log; echo "$1 rc=${PIPESTATUS[0]}" >> /k/rc.txt; }
        run base-write /base/bin LLAMA_ARCHS_LOGITS=/k/logits-
        ls /k/logits-*.f32 | wc -l > /k/n_files.txt
        run head-unset /head/bin LLAMA_ARCHS_LOGITS=/k/logits-
        run head-hcfused /head/bin "LLAMA_ARCHS_LOGITS=/k/logits- GGML_CUDA_HC_FUSED=1"
        rm -f /k/logits-*.f32
        chown -R '"$(id -u):$(id -g)"' /k'
    cat "$K/rc.txt"
    for f in head-unset head-hcfused; do
        echo "$f: compared $(grep -ac 'logits against' "$K/$f.log"), differ $(grep -a 'logits against' "$K/$f.log" | grep -vc ', 0 of ');" \
             "qwen4exp: $(grep -a 'logits against' "$K/$f.log" | grep -a qwen4exp | head -n 3 | tr '\n' ' ')"
        grep -a 'logits against' "$K/$f.log" | grep -v ', 0 of ' | head -n 20
    done
    echo "files written by base: $(cat "$K/n_files.txt")"
    for f in base-write head-unset head-hcfused; do echo "$f: $(grep -a -m 1 '^Summary' "$K/$f.log")"; done
    echo "=== archs done $(date -Is)"
fi

if step tbo; then
    T=$(head_rig)
    K=$W/checks/tbo
    mkdir -p "$K"
    gpu_docker
    glock
    for arm in on rw4 rw2 unset fault; do
        case $arm in
            on)    E="GGML_CUDA_HC_FUSED=2" ;;
            rw4)   E="GGML_CUDA_HC_FUSED=2 GGML_CUDA_HC_FUSED_RW=4" ;;
            rw2)   E="GGML_CUDA_HC_FUSED=2 GGML_CUDA_HC_FUSED_RW=2" ;;
            unset) E="" ;;
            fault) E="GGML_CUDA_HC_FUSED=2 GGML_CUDA_HC_FUSED_FAULT=1" ;;
        esac
        "${DR[@]}" --network none --gpus "\"device=${GPUS%%,*}\"" "$IMAGE" \
            bash -c "env NVIDIA_TF32_OVERRIDE=0 GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 GGML_CUDA_MMVF_PASCAL=2 $E \
                     timeout 3600 $T/bin/test-backend-ops test -b CUDA0 -o HC_READ,HC_WRITE 2>&1" > "$K/$arm.log"
        echo "$arm: $(grep -a -c 'FAIL' "$K/$arm.log") lines with FAIL; $(grep -a -m 1 'tests passed' "$K/$arm.log")"
    done
    gunlock
    grep -a -h 'GGML_CUDA_HC_FUSED' "$K"/*.log | sort | uniq -c
    echo "=== tbo done $(date -Is)"
fi

if step greedy || step compare || step probs; then
    : "${MODEL:?}" "${DRAFT:?}" "${PRESET:?}" "${TS:?}" "${GPUS:?}"
    # shellcheck disable=SC1091
    . "$REPO/pascal_forced.sh"
    unset PRESET_ENV PRESET_ARGS
    # shellcheck disable=SC1090
    . "$PRESET"
    M_ENV="$PRESET_ENV $(pascal_force_preset "$PRESET_ENV")"
    M_ARGS=$(sed -E "s/-ts [0-9,]+/-ts $TS/" <<< "$PRESET_ARGS")
    PORT=${PORT:-18421}
    LOAD_TIMEOUT=${LOAD_TIMEOUT:-1800}
    T=$(head_rig)
    gpu_docker
    P_CODE='Write a Python function that parses an ISO 8601 date string into a datetime object, then three pytest tests for it.'
    P_PROSE='Explain in one paragraph how a hash map handles collisions, then give one example in Python.'
    load() {  # <label> <bin folder> [<extra environment>]
        local o=${GDIR:-$W/greedy}/$1 c=c21-$1 up=0 t0 p body env_all="$M_ENV ${3:-}"
        mkdir -p "$o"
        docker rm -f "$c" > /dev/null 2>&1
        printf 'env: %s\nargs: -m %s -md %s %s\nbin: %s\n' "$env_all" "$MODEL" "$DRAFT" "$M_ARGS" "$2" > "$o/command.txt"
        md5sum "$2/llama-server" >> "$o/command.txt"
        # shellcheck disable=SC2086
        "${DR[@]}" -d --name "$c" --gpus "\"device=$GPUS\"" -p "127.0.0.1:$PORT:$PORT" "$IMAGE" \
            bash -c "env $env_all $2/llama-server -m $MODEL -md $DRAFT $M_ARGS --host 0.0.0.0 --port $PORT --metrics --no-webui \
                > $o/server.log 2>&1; echo rc=\$? > $o/server.rc" > /dev/null
        t0=$(date +%s)
        while [ $(( $(date +%s) - t0 )) -lt "$LOAD_TIMEOUT" ]; do
            if curl -sf -m 5 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then up=1; break; fi
            docker ps -q --filter "name=^$c\$" | grep -q . || break
            sleep 5
        done
        echo "up=$up after $(( $(date +%s) - t0 )) s" > "$o/load.txt"
        if [ $up = 1 ]; then
            nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -i "$GPUS" > "$o/mem.csv"
            for p in code prose; do
                if [ $p = code ]; then body=$P_CODE; else body=$P_PROSE; fi
                printf '{"prompt": "%s", "n_predict": 256, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": false, "return_tokens": true%s}' \
                    "$body" "${PROBS:+, \"n_probs\": $PROBS}" |
                    curl -s -m 900 -H 'Content-Type: application/json' -d @- "http://127.0.0.1:$PORT/completion" \
                    > "$o/reply-$p.json" 2> "$o/reply-$p.err"
            done
        fi
        docker stop -t 60 "$c" > /dev/null 2>&1
        docker rm -f "$c" > /dev/null 2>&1
        echo "load $1: $(cat "$o/load.txt")"
    }
    compare() {  # <label a> <label b>
        local p
        for p in code prose; do
            python3 -I -c '
import json, sys
def reply(p):
    try:
        d = json.load(open(p))
    except Exception:
        return None
    t = d.get("timings", {})
    return d.get("tokens"), d.get("content", ""), (t.get("draft_n"), t.get("draft_n_accepted"))
a, b = reply(sys.argv[1]), reply(sys.argv[2])
if a is None or b is None or a[0] is None or b[0] is None:
    print("a reply is missing or not JSON"); sys.exit(0)
same = a[0] == b[0]
n = next((i for i, (x, y) in enumerate(zip(a[0], b[0])) if x != y), min(len(a[0]), len(b[0])))
ids = "the same token ids" if same else f"first difference at token {n}"
txt = "the same" if a[1] == b[1] else "other"
print(f"tokens {len(a[0])} and {len(b[0])}; {ids}; text {txt}; drafted, accepted {a[2]} and {b[2]}")
' "$W/greedy/$1/reply-$p.json" "$W/greedy/$2/reply-$p.json" | sed "s/^/$p $1-$2: /" | tee -a "$W/greedy/compare.txt"
        done
    }
    mkdir -p "$W/greedy"
    if step greedy; then
        glock
        load unset "$T/bin"
        load on "$T/bin" "GGML_CUDA_HC_FUSED=2 GGML_CUDA_HC_FUSED_RW=4"
        load base "$BASE/bin"
        gunlock
    fi
    rm -f "$W/greedy/compare.txt"
    compare unset on
    compare base unset
    if step probs; then
        # the two arms again with the top-5 candidates' probabilities of every token, then at the first difference
        # the probabilities each arm gave the two tokens
        mkdir -p "$W/greedy/probs"
        glock
        GDIR=$W/greedy/probs PROBS=5 load unset "$T/bin"
        GDIR=$W/greedy/probs PROBS=5 load on "$T/bin" "GGML_CUDA_HC_FUSED=2 GGML_CUDA_HC_FUSED_RW=4"
        gunlock
        for p in code prose; do
            python3 -I -c '
import json, sys
def load(p):
    d = json.load(open(p))
    return d.get("tokens"), d.get("completion_probabilities", [])
ta, pa = load(sys.argv[1]); tb, pb = load(sys.argv[2])
n = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), None)
if n is None:
    print("the same token ids"); sys.exit(0)
def top(ps, i):
    e = ps[i] if i < len(ps) else {}
    c = e.get("top_logprobs") or e.get("top_probs") or e.get("probs") or []
    out = []
    for x in c[:5]:
        tok = x.get("id", x.get("token"))
        pr = x.get("prob")
        if pr is None and "logprob" in x:
            import math; pr = math.exp(x["logprob"])
        out.append((tok, pr))
    return out
print(f"first difference at token {n}: unset chose {ta[n]}, on chose {tb[n]}")
for name, ps in (("unset", pa), ("on", pb)):
    print(f"  {name} top-5 at {n}: " + ", ".join(f"{t}: {pr:.4f}" for t, pr in top(ps, n) if pr is not None))
' "$W/greedy/probs/unset/reply-$p.json" "$W/greedy/probs/on/reply-$p.json" | sed "s/^/$p: /" | tee -a "$W/greedy/probs/near_tie.txt"
        done
    fi
    echo "=== greedy done $(date -Is)"
fi

if step kld; then
    # KLD on TEXT (four chunks of 512 tokens, each scored on its second half): the unfused nodes at 4-token
    # micro-batches write the reference; the fused read at 4 tokens is scored against it, and so are the unfused nodes
    # at 2-token micro-batches, a change of the summation order only
    : "${MODEL:?}" "${PRESET:?}" "${TS:?}" "${GPUS:?}" "${TEXT:?}"
    # shellcheck disable=SC1091
    . "$REPO/pascal_forced.sh"
    unset PRESET_ENV PRESET_ARGS
    # shellcheck disable=SC1090
    . "$PRESET"
    M_ENV="$PRESET_ENV $(pascal_force_preset "$PRESET_ENV")"
    T=$(head_rig)
    gpu_docker
    K=$W/kld
    rm -rf "$K" && mkdir -p "$K"
    glock
    for arm in unset-ub4 on-ub4 unset-ub2; do
        case $arm in
            unset-ub4) E=""; UB=4; KA="--kl-divergence-base $K/base.kld" ;;
            on-ub4)    E="GGML_CUDA_HC_FUSED=2 GGML_CUDA_HC_FUSED_RW=4"; UB=4; KA="--kl-divergence-base $K/base.kld --kl-divergence" ;;
            unset-ub2) E=""; UB=2; KA="--kl-divergence-base $K/base.kld --kl-divergence" ;;
        esac
        # shellcheck disable=SC2086
        "${DR[@]}" --gpus "\"device=$GPUS\"" "$IMAGE" bash -c "env $M_ENV $E timeout 3600 $T/bin/llama-perplexity -m $MODEL \
            -f $TEXT -c 512 --chunks 4 -b 512 -ub $UB -ngl 99 -ts $TS -fa on $KA > $K/$arm.log 2>&1; echo rc=\$? >> $K/$arm.log"
        echo "$arm: $(tail -n 1 "$K/$arm.log")"
        grep -a -E '^(Mean +KLD|Maximum KLD|99\.9% +KLD|Median +KLD|RMS Δp|Same top p|Mean +PPL|Final estimate)' "$K/$arm.log" | sed "s/^/  /"
    done
    gunlock
    rm -f "$K/base.kld"
    echo "=== kld done $(date -Is)"
fi

if step count; then
    : "${MODEL:?}" "${PRESET:?}" "${TS:?}" "${GPUS:?}" "${NSYS:?}"
    # shellcheck disable=SC1091
    . "$REPO/pascal_forced.sh"
    unset PRESET_ENV PRESET_ARGS
    # shellcheck disable=SC1090
    . "$PRESET"
    M_ENV="$PRESET_ENV $(pascal_force_preset "$PRESET_ENV")"
    T=$(head_rig)
    gpu_docker
    K=$W/count
    rm -rf "$K" && mkdir -p "$K"
    glock
    for arm in unset on; do
        E=""
        [ $arm = on ] && E="GGML_CUDA_HC_FUSED=2 GGML_CUDA_HC_FUSED_RW=4"
        for cfg in "tg8:-p 0 -n 8 -r 1" "tg16:-p 0 -n 16 -r 1" "pp4x2:-p 4 -n 0 -r 2" "pp4x4:-p 4 -n 0 -r 4"; do
            name=${cfg%%:*}
            # shellcheck disable=SC2086
            "${DR[@]}" -v "$(dirname "$(dirname "$(dirname "$NSYS")")"):$(dirname "$(dirname "$(dirname "$NSYS")")"):ro" \
                --gpus "\"device=$GPUS\"" "$IMAGE" bash -c "env $M_ENV $E $NSYS profile -t cuda --cuda-graph-trace=node \
                    -o $K/$arm-$name -f true $T/bin/llama-bench -m $MODEL -ngl 99 -ts ${TS//,//} -fa 1 ${cfg#*:} --no-warmup \
                    > $K/$arm-$name.log 2>&1; $NSYS stats -r cuda_gpu_kern_sum -f tsv -o $K/$arm-$name $K/$arm-$name.nsys-rep \
                    >> $K/$arm-$name.log 2>&1; rm -f $K/$arm-$name.sqlite"
            echo "$arm $name: $(awk -F'\t' 'NR>1 {n+=$3} END {print n+0}' "$K/$arm-${name}_cuda_gpu_kern_sum.tsv" 2>/dev/null) kernels"
        done
    done
    gunlock
    # per token and per pass, total and by kernel name
    for arm in unset on; do
        for pair in "token:tg16:tg8:8" "4-token pass:pp4x4:pp4x2:2"; do
            IFS=: read -r what hi lo div <<< "$pair"
            awk -F'\t' -v div="$div" -v arm="$arm" -v what="$what" '
                FNR == 1 { f++; next }
                { n[$NF] += (f == 1 ? $3 : -$3); t += (f == 1 ? $3 : -$3) }
                END { printf "%s, per %s: %.1f kernels\n", arm, what, t / div
                      for (k in n) if (n[k] != 0) printf "%s\t%s\t%.2f\t%s\n", arm, what, n[k] / div, k > "/dev/stderr" }' \
                "$K/$arm-${hi}_cuda_gpu_kern_sum.tsv" "$K/$arm-${lo}_cuda_gpu_kern_sum.tsv" 2>> "$K/by_kernel.tsv"
        done
    done | tee "$K/summary.txt"
    echo "=== count done $(date -Is)"
fi

finish 0
