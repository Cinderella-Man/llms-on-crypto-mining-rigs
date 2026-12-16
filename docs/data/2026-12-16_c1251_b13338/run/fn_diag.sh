#!/usr/bin/env bash
# C1251: which upstream change moves a release file's greedy replies or memory. Loads MODEL (flashnext: Swift
# Qwen3.8-Flash-Next Pascal Q2 GGUF with its MTP draft; ornith: Ornith-1.5-122B Pascal N2P GGUF; flintq8: Flint Pascal Q8
# GGUF) exactly as run.sh's load step does (its v5 preset, the layer split changed to the cards, the fork's compute-6.1
# paths forced), once per variant, with EXTRA_ARGS added (e.g. -lv 4 for the buffer sizes), and compares each variant's two
# greedy replies (the coding and the prose request, 256 tokens) with a reference load's (REF: a folder holding
# reply-code.json and reply-prose.json, e.g. run.sh's load/flashnext-base); memory per card after the load and after the
# requests in mem.csv and mem-after.csv.
# Usage: W=<work dir> REPO=<run.sh's repo folder> [MODEL=flashnext] FN=<model file> [DRAFT=<MTP draft>] REF=<reference load folder>
#   [EXTRA_ARGS=...]
#   VARIANTS="<label>=<bin folder>[:<extra environment, comma-separated>] ..." [GPUS=0,1,2] [GPU_LOCK_DIR=<dir>]
#   [MOUNTS='<folders>'] [IMAGE=...] [PORT=18961] bash fn_diag.sh
# Every container: labels pascal-quants=1 and c1251=1, --cpu-shares=256.
set -uo pipefail
W=${W:?}; REPO=${REPO:?}; FN=${FN:?}; DRAFT=${DRAFT:-}; REF=${REF:?}; VARIANTS=${VARIANTS:?}
MODEL=${MODEL:-flashnext}; EXTRA_ARGS=${EXTRA_ARGS:-}
GPUS=${GPUS:-0,1,2}; PORT=${PORT:-18961}; LOAD_TIMEOUT=${LOAD_TIMEOUT:-1800}
IMAGE=${IMAGE:-nvidia/cuda:12.9.2-devel-ubuntu24.04}
LBL="--label pascal-quants=1 --label c1251=1"
IFS=, read -ra GA <<< "$GPUS"
TS=${TS:-$(printf '1,%.0s' "${GA[@]}")}; TS=${TS%,}
VOL=(); for d in ${MOUNTS:-}; do VOL+=(-v "$d:$d"); done; VOL+=(-v "$W:$W")
mkdir -p "$W" "$W/jitcache"
say() { echo "$(date +%H:%M:%S) $*"; }
# shellcheck disable=SC1091
. "$REPO/pascal_forced.sh"
case $MODEL in
    # shellcheck disable=SC1091
    flashnext) . "$REPO/release/flash-next-v5/settings.env"; M_EXTRA="-md $DRAFT" ;;
    # shellcheck disable=SC1091
    ornith) . "$REPO/release/ornith-v5/settings.env"; M_EXTRA="" ;;
    # shellcheck disable=SC1091
    flintq8) . "$REPO/release/flint-v5/settings.env"; M_EXTRA="" ;;
    *) echo "unknown model $MODEL"; exit 1 ;;
esac
M_ENV="$PRESET_ENV $(pascal_force_preset "$PRESET_ENV")"
M_ARGS=$(sed -E "s/-ts [0-9,]+/-ts $TS/" <<< "$PRESET_ARGS")
P_CODE='Write a Python function that parses an ISO 8601 date string into a datetime object, then three pytest tests for it.'
P_PROSE='Explain in one paragraph how a hash map handles collisions, then give one example in Python.'
if [ -n "${GPU_LOCK_DIR:-}" ]; then
    t0=$(date +%s)
    until mkdir "$GPU_LOCK_DIR" 2> /dev/null; do
        [ $(( $(date +%s) - t0 )) -gt 21600 ] && { say "gpu lock not free after 6 h"; exit 1; }
        sleep 20
    done
    echo "$$ c1251 fn_diag $(date -Is)" > "$GPU_LOCK_DIR/holder"
    trap 'rm -rf "$GPU_LOCK_DIR"' EXIT
    say "gpu lock taken (waited $(( $(date +%s) - t0 )) s)"
fi
for v in $VARIANTS; do
    label=${v%%=*}; rest=${v#*=}; bin=${rest%%:*}; extra=""
    [[ "$rest" == *:* ]] && extra=$(tr ',' ' ' <<< "${rest#*:}")
    o=$W/$label c=c1251-diag-$label up=0
    say "$label: $bin $extra"
    mkdir -p "$o"
    printf 'env: %s %s\nargs: -m %s %s %s %s\nbin: %s\n' "$M_ENV" "$extra" "$FN" "$M_EXTRA" "$M_ARGS" "$EXTRA_ARGS" "$bin" > "$o/command.txt"
    docker rm -f "$c" > /dev/null 2>&1
    # shellcheck disable=SC2086
    docker run --rm $LBL --cpu-shares=256 "${VOL[@]}" -e "CUDA_CACHE_PATH=$W/jitcache" -e CUDA_CACHE_MAXSIZE=4294967296 \
        -d --name "$c" --gpus "\"device=$GPUS\"" -p "127.0.0.1:$PORT:$PORT" "$IMAGE" \
        bash -c "env $M_ENV $extra $bin/llama-server -m $FN $M_EXTRA $M_ARGS $EXTRA_ARGS --host 0.0.0.0 --port $PORT --no-webui > $o/server.log 2>&1" > /dev/null
    t0=$(date +%s)
    while [ $(( $(date +%s) - t0 )) -lt "$LOAD_TIMEOUT" ]; do
        if curl -sf -m 5 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then up=1; break; fi
        docker ps -q --filter "name=^$c\$" | grep -q . || break
        sleep 5
    done
    if [ $up = 1 ]; then
        sleep 20
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$GPUS" > "$o/mem.csv"
        for p in code prose; do
            if [ $p = code ]; then body=$P_CODE; else body=$P_PROSE; fi
            printf '{"prompt": "%s", "n_predict": 256, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": false, "return_tokens": true}' "$body" |
                curl -s -m 900 -H 'Content-Type: application/json' -d @- "http://127.0.0.1:$PORT/completion" > "$o/reply-$p.json"
        done
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$GPUS" > "$o/mem-after.csv"
    fi
    docker stop -t 60 "$c" > /dev/null 2>&1; docker rm -f "$c" > /dev/null 2>&1
    for p in code prose; do
        python3 -I - "$o/reply-$p.json" "$REF/reply-$p.json" <<'EOF' | sed "s/^/$label $p against the reference: /" | tee -a "$W/compare.txt"
import json, sys
def toks(p):
    try:
        return json.load(open(p)).get("tokens")
    except Exception:
        return None
a, b = toks(sys.argv[1]), toks(sys.argv[2])
if a is None or b is None:
    print("a reply is missing")
else:
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    print("the same token ids" if a == b else f"first difference at token {n if n is not None else min(len(a), len(b))}")
EOF
    done
done
