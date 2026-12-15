#!/usr/bin/env bash
# C308 (Q868): builds the fork branch with GGML_CUDA_GDN_FLOOR (the Gated DeltaNet update toward its state floor) and
# GGML_CUDA_GDN_AB (a recurrent layer's beta and alpha products with their gates in one launch) and checks both.
# Runs on the build machine, from a folder holding this script, scripts/build_llamacpp_docker.sh and
# scripts/pascal_forced.sh:
#   W=<work folder> REPO=<folder with those scripts> CLONE=<a llama.cpp clone with the fork's history>
#   HEAD_SHA=<the branch's commit> BASE=<the base build's unpacked rig folder> [CCACHE_SEED=<a ccache folder>]
#   [LOCK=<flock file shared by builds>] [GPU_LOCK=<a directory each GPU step makes (mkdir) and removes, waiting while it
#   exists>] [JOBS=8] [HF_UI_VERSION=b<N>] [STEPS="src rig res archs"] bash run.sh
#   GPU steps also: GPUS=<cards, e.g. 0,1,2> TS=<their split, e.g. 1,1,1> MODEL=<Flash-Next's first shard> DRAFT=<its MTP
#   draft> PRESET=<release/flash-next-v5/settings.env> MOUNTS="<folders the model, draft, text and base build are in>"
#   TEXT=<a text for the KLD step> [NSYS=<nsys path, the same inside the container>] [JIT_SEED=<a PTX JIT cache>]
# Every GPU step runs the rig build (compute 6.1 code and PTX) with the fork's compute-6.1 paths forced
# (pascal_forced.sh), so a newer card computes with a P106's kernels.
# Steps:
#   src    the clone in $W/rig/src, the branch fetched from the fork, the compiler cache seeded
#   rig    scripts/build_llamacpp_docker.sh with TESTS=1 (the rig tarball: compute 6.1 code and PTX, no AVX)
#   res    registers, spills and shared memory of the new kernels (cuobjdump on test-backend-ops)
#   archs  test-llama-archs on the CPU: the base writes every architecture's logits, then the branch compares with
#          the switches unset and set (GGML_CUDA_GDN_AB changes qwen4exp's node order; the values must not change)
#   tbo    test-backend-ops on one card: the Gated DeltaNet ops and GDN_AB unset, with each switch (the floor kernel at
#          1, 2 and 4 column groups a warp), with both, and with each switch's deliberate fault ([OPS=<op list>]
#          [TBO_ARMS=<arms>]: GATED_DELTA_NET_SNAP, added in the branch's third commit, ran as its own build's step)
#   greedy Flash-Next's greedy replies (the v5 preset, its MTP draft, so verify passes of up to 4 tokens): the branch
#          unset, with each switch, with both, each with LLAMA_RS_REPLAY unset and at 1; the base build unset
#   compare the greedy step's replies compared again (no card)
#   probs  the unset and both arms again (LLAMA_RS_REPLAY unset) with every token's top-5 probabilities, compared
#          value for value as the server writes them (its JSON keeps each float's shortest exact form)
#   logits llama-perplexity's logits on TEXT (four chunks of 512) at 1- and 4-token micro-batches: unset and with both
#          switches, each written to a file and compared byte for byte, then the KLD of both against unset
#   count  kernels per decoded token (llama-bench tg 16 less tg 8) and per 4-token pass (pp4 four times less twice), by
#          kernel name, under nsys with each CUDA graph's nodes traced, unset and with both switches
set -uo pipefail
: "${W:?}" "${REPO:?}" "${HEAD_SHA:?}"
JOBS=${JOBS:-8}
STEPS=${STEPS:-src rig res archs}
FORK_URL=${FORK_URL:-https://github.com/Cinderella-Man/miner-llama}
REF=${REF:-fork/pascal-p106-v5-gdn-floor}
IMAGE=${IMAGE:-nvidia/cuda:12.9.2-devel-ubuntu24.04}
LBL=${LBL:---label pascal-quants=1 --label c308=1}
# the arms' switches
E_FLOOR="GGML_CUDA_GDN_FLOOR=2"
E_AB="GGML_CUDA_GDN_AB=2"
E_BOTH="$E_FLOOR $E_AB"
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
# the preset's environment and arguments with a P106's paths forced, on the cards in GPUS
preset_env() {
    : "${PRESET:?}" "${TS:?}" "${GPUS:?}"
    # shellcheck disable=SC1091
    . "$REPO/pascal_forced.sh"
    unset PRESET_ENV PRESET_ARGS
    # shellcheck disable=SC1090
    . "$PRESET"
    M_ENV="$PRESET_ENV $(pascal_force_preset "$PRESET_ENV")"
    M_ARGS=$(sed -E "s/-ts [0-9,]+/-ts $TS/" <<< "$PRESET_ARGS")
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
    (cd "$T/bin" && md5sum llama-server test-backend-ops test-llama-archs llama-cli llama-perplexity llama-bench 2>/dev/null) | tee -a "$W/checks/md5.txt"
    grep -a -n -i -E 'gated_delta_net\.cu|mmvf-pascal\.cu|ggml-cuda\.cu|qwen4exp\.cpp|test-backend-ops\.cpp' "$W/logs/rig.log" |
        grep -a -i -E 'warning|error' > "$W/checks/warnings-new.txt"
    echo "warnings in the changed files: $(wc -l < "$W/checks/warnings-new.txt")"
    echo "=== rig done $(date -Is)"
fi

if step res; then
    T=$(head_rig)
    docker run --rm $LBL --cpu-shares=256 --network none -v "$T:/head:ro" "$IMAGE" bash -c \
        'cuobjdump --dump-resource-usage /head/bin/test-backend-ops 2>/dev/null |
         grep -A1 -E "Function .*(gated_delta_net_floor_cuda|gated_delta_net_cuda|mul_mat_vec_bf16_pascal_ab)" | \
         paste - - - 2>/dev/null | sed "s/[[:space:]]\+/ /g"' > "$W/checks/resources.txt"
    echo "floor kernels: $(grep -c gated_delta_net_floor_cuda "$W/checks/resources.txt"), ab kernels: $(grep -c mul_mat_vec_bf16_pascal_ab "$W/checks/resources.txt")"
    grep -E 'floor|_ab' "$W/checks/resources.txt" | grep -o -E 'REG:[0-9]+ STACK:[0-9]+ SHARED:[0-9]+ LOCAL:[0-9]+' | sort | uniq -c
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
        run head-both /head/bin "LLAMA_ARCHS_LOGITS=/k/logits- GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_AB=1"
        rm -f /k/logits-*.f32
        chown -R '"$(id -u):$(id -g)"' /k'
    cat "$K/rc.txt"
    for f in head-unset head-both; do
        echo "$f: compared $(grep -ac 'logits against' "$K/$f.log"), differ $(grep -a 'logits against' "$K/$f.log" | grep -vc ', 0 of ');" \
             "qwen4exp: $(grep -a 'logits against' "$K/$f.log" | grep -a qwen4exp | head -n 3 | tr '\n' ' ')"
        grep -a 'logits against' "$K/$f.log" | grep -v ', 0 of ' | head -n 20
    done
    echo "files written by base: $(cat "$K/n_files.txt")"
    for f in base-write head-unset head-both; do echo "$f: $(grep -a -m 1 '^Summary' "$K/$f.log")"; done
    echo "=== archs done $(date -Is)"
fi

if step tbo; then
    T=$(head_rig)
    K=$W/checks/tbo
    mkdir -p "$K"
    gpu_docker
    # shellcheck disable=SC1091
    . "$REPO/pascal_forced.sh"
    glock
    for arm in ${TBO_ARMS:-unset floor floor-cg1 floor-cg4 ab both floor-fault ab-fault}; do
        case $arm in
            unset)       E="" ;;
            floor)       E="$E_FLOOR" ;;
            floor-cg1)   E="$E_FLOOR GGML_CUDA_GDN_FLOOR_CG=1" ;;
            floor-cg4)   E="$E_FLOOR GGML_CUDA_GDN_FLOOR_CG=4" ;;
            ab)          E="$E_AB" ;;
            both)        E="$E_BOTH" ;;
            floor-fault) E="$E_FLOOR GGML_CUDA_GDN_FLOOR_FAULT=1" ;;
            ab-fault)    E="$E_AB GGML_CUDA_GDN_AB_FAULT=1" ;;
        esac
        "${DR[@]}" --network none --gpus "\"device=${GPUS%%,*}\"" "$IMAGE" \
            bash -c "env $PASCAL_FORCED_MMV $E timeout 5400 $T/bin/test-backend-ops test -b CUDA0 \
                     -o ${OPS:-GATED_DELTA_NET,GATED_DELTA_NET_STATE_ROWS,GATED_DELTA_NET_CACHE_FUSION,GDN_AB} 2>&1" > "$K/$arm.log"
        echo "$arm: $(grep -a -c 'FAIL' "$K/$arm.log") lines with FAIL; $(grep -a -m 1 'tests passed' "$K/$arm.log")"
    done
    gunlock
    echo "=== tbo done $(date -Is)"
fi

if step greedy || step compare || step probs; then
    : "${MODEL:?}" "${DRAFT:?}"
    preset_env
    PORT=${PORT:-18431}
    LOAD_TIMEOUT=${LOAD_TIMEOUT:-1800}
    T=$(head_rig)
    gpu_docker
    P_CODE='Write a Python function that parses an ISO 8601 date string into a datetime object, then three pytest tests for it.'
    P_PROSE='Explain in one paragraph how a hash map handles collisions, then give one example in Python.'
    load() {  # <label> <bin folder> [<extra environment>]
        local o=${GDIR:-$W/greedy}/$1 c=c308-$1 up=0 t0 p body env_all="$M_ENV ${3:-}"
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
        for rs in 0 1; do
            R=""
            [ $rs = 1 ] && R="LLAMA_RS_REPLAY=1"
            load "unset-rs$rs" "$T/bin" "$R"
            load "floor-rs$rs" "$T/bin" "$R $E_FLOOR"
            load "ab-rs$rs"    "$T/bin" "$R $E_AB"
            load "both-rs$rs"  "$T/bin" "$R $E_BOTH"
        done
        load base-rs0 "$BASE/bin"
        gunlock
    fi
    if step probs; then
        mkdir -p "$W/greedy/probs"
        glock
        GDIR=$W/greedy/probs PROBS=5 load unset-rs0 "$T/bin"
        GDIR=$W/greedy/probs PROBS=5 load both-rs0 "$T/bin" "$E_BOTH"
        gunlock
        for p in code prose; do
            python3 -I -c '
import json, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
pa, pb = a.get("completion_probabilities", []), b.get("completion_probabilities", [])
n = sum(1 for x, y in zip(pa, pb) if x == y)
first = next((i for i, (x, y) in enumerate(zip(pa, pb)) if x != y), None)
vals = sum(len(x.get("top_probs", x.get("top_logprobs", []))) for x in pa)
print(f"{len(pa)} and {len(pb)} positions, {n} the same in every value ({vals} candidates with their probabilities); first difference: {first}")
' "$W/greedy/probs/unset-rs0/reply-$p.json" "$W/greedy/probs/both-rs0/reply-$p.json" | sed "s/^/$p: /" | tee -a "$W/greedy/probs/compare.txt"
        done
        finish 0
    fi
    rm -f "$W/greedy/compare.txt"
    for rs in 0 1; do
        compare "unset-rs$rs" "floor-rs$rs"
        compare "unset-rs$rs" "ab-rs$rs"
        compare "unset-rs$rs" "both-rs$rs"
    done
    compare unset-rs0 unset-rs1
    compare base-rs0 unset-rs0
    echo "=== greedy done $(date -Is)"
fi

if step logits; then
    # llama-perplexity's logits on TEXT (four chunks of 512 tokens, each scored on its second half) at micro-batches of 1
    # and 4 tokens: unset and with both switches, each written to its own file and compared byte for byte; then the
    # KLD of both against unset
    : "${MODEL:?}" "${TEXT:?}"
    preset_env
    T=$(head_rig)
    gpu_docker
    K=$W/logits
    rm -rf "$K" && mkdir -p "$K"
    ppl() {  # <name> <ubatch> <extra environment> <kld arguments>
        # shellcheck disable=SC2086
        "${DR[@]}" --gpus "\"device=$GPUS\"" "$IMAGE" bash -c "env $M_ENV $3 timeout 3600 $T/bin/llama-perplexity -m $MODEL \
            -f $TEXT -c 512 --chunks 4 -b 512 -ub $2 -ngl 99 -ts $TS -fa on $4 > $K/$1.log 2>&1; echo rc=\$? >> $K/$1.log"
        echo "$1: $(tail -n 1 "$K/$1.log")"
        grep -a -E '^(Mean +KLD|Maximum KLD|99\.9% +KLD|Median +KLD|RMS Δp|Same top p|Mean +PPL|Final estimate)' "$K/$1.log" | sed "s/^/  /"
    }
    glock
    for ub in 1 4; do
        ppl "unset-ub$ub" "$ub" "" "--kl-divergence-base $K/unset-ub$ub.kld"
        ppl "both-ub$ub"  "$ub" "$E_BOTH" "--kl-divergence-base $K/both-ub$ub.kld"
        if cmp -s "$K/unset-ub$ub.kld" "$K/both-ub$ub.kld"; then
            echo "ub $ub: the logits files are the same byte for byte ($(stat -c %s "$K/unset-ub$ub.kld") bytes)" | tee -a "$K/cmp.txt"
        else
            echo "ub $ub: the logits files differ: $(cmp "$K/unset-ub$ub.kld" "$K/both-ub$ub.kld" | head -n 1)" | tee -a "$K/cmp.txt"
        fi
        ppl "both-vs-unset-ub$ub" "$ub" "$E_BOTH" "--kl-divergence-base $K/unset-ub$ub.kld --kl-divergence"
    done
    gunlock
    md5sum "$K"/*.kld > "$K/md5.txt"
    rm -f "$K"/*.kld
    echo "=== logits done $(date -Is)"
fi

if step count; then
    : "${MODEL:?}" "${NSYS:?}"
    preset_env
    T=$(head_rig)
    gpu_docker
    K=$W/count
    rm -rf "$K" && mkdir -p "$K"
    NSYS_ROOT=$(dirname "$(dirname "$(dirname "$NSYS")")")
    glock
    for arm in unset both; do
        E=""
        [ $arm = both ] && E="$E_BOTH"
        for cfg in "tg8:-p 0 -n 8 -r 1" "tg16:-p 0 -n 16 -r 1" "pp4x2:-p 4 -n 0 -r 2" "pp4x4:-p 4 -n 0 -r 4"; do
            name=${cfg%%:*}
            # shellcheck disable=SC2086
            "${DR[@]}" -v "$NSYS_ROOT:$NSYS_ROOT:ro" --gpus "\"device=$GPUS\"" "$IMAGE" bash -c "env $M_ENV $E $NSYS profile -t cuda \
                --cuda-graph-trace=node -o $K/$arm-$name -f true $T/bin/llama-bench -m $MODEL -ngl 99 -ts ${TS//,//} -fa 1 \
                ${cfg#*:} --no-warmup > $K/$arm-$name.log 2>&1; $NSYS stats -r cuda_gpu_kern_sum -f tsv -o $K/$arm-$name \
                $K/$arm-$name.nsys-rep >> $K/$arm-$name.log 2>&1; rm -f $K/$arm-$name.sqlite"
            echo "$arm $name: $(awk -F'\t' 'NR>1 {n+=$3} END {print n+0}' "$K/$arm-${name}_cuda_gpu_kern_sum.tsv" 2>/dev/null) kernels"
        done
    done
    gunlock
    # per token and per pass, total and by kernel name
    rm -f "$K/by_kernel.tsv"
    for arm in unset both; do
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
    rm -f "$K"/*.nsys-rep
    echo "=== count done $(date -Is)"
fi

finish 0
