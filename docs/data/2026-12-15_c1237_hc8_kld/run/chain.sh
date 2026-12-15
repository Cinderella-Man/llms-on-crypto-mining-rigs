#!/usr/bin/env bash
# chain.sh: C1237 (Q1986) from start to end, detached, on the build machine:
#   1. the Q8_0 reference copied to a fast disk (REF_SRC -> Q8_BASE, rate-limited; skipped when REF_SRC is empty or
#      Q8_BASE already has REF_SRC's size): a reference or a model on a hard disk keeps the cards idle (C1180);
#   2. the retype (retype.sh: hyper-connections BF16 -> Q8_0, router F32 -> F16, the table shard linked), its verify,
#      md5 and the comparison with llama.cpp's quantizer;
#   3. the gate: the new shards' md5s against EXPECT_MD5 (FN17's checksums of the same retype). A difference stops the
#      chain (WORK/FAILED, "md5 differs"): its cause is found before any score is read;
#   4. the scores (run.sh, passes PASSES), the cards taken through LOCK (a folder made with mkdir, the owner written in
#      it, removed at the end) when LOCK is set.
# Env: as run.sh (WORK, BIN, TEXT, GPUS, MOUNTS, DOCKER_ARGS, CNAME, PRESET_FILE, Q8_BASE, PREFLIGHT, PASSES ...) plus
#      MODEL_U (shard 1 of the unmodified file), OUTDIR (the retyped shards' folder), PREFIX (their name), SCRIPTS
#      (this repository's scripts/), QUANTIZE, GGML (FN17's build.sh), TEST (a scratch folder), JOBS (8), REF_SRC,
#      EXPECT_MD5, LOCK, WRAP (a command the copy and the retype run under, e.g. a memory-limited scope; optional),
#      BWLIMIT (200m: rsync's --bwlimit for the copy), STEPS (default "copy retype gate scores").
# Markers in WORK: copy.done, retype.done, gate.done, then run.sh's DONE; FAILED on any failure.
set -uo pipefail
: "${WORK:?}" "${MODEL_U:?}" "${OUTDIR:?}" "${PREFIX:?}" "${SCRIPTS:?}" "${Q8_BASE:?}" "${EXPECT_MD5:?}"
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK"
rm -f "$WORK/FAILED"
stamp() { echo "== $(date -Is) $*"; }
fail() { stamp "FAILED: $*"; echo "$*" > "$WORK/FAILED"; exit 1; }
STEPS=${STEPS:-copy retype gate scores}
# shellcheck disable=SC2086
for s in $STEPS; do
    case $s in
    copy)
        if [ -n "${REF_SRC:-}" ]; then
            want=$(stat -Lc %s "$REF_SRC")
            if [ "$(stat -Lc %s "$Q8_BASE" 2> /dev/null)" != "$want" ]; then
                stamp "copy $REF_SRC -> $Q8_BASE"
                mkdir -p "$(dirname "$Q8_BASE")"
                ${WRAP:-} rsync -a --bwlimit="${BWLIMIT:-200m}" "$REF_SRC" "$Q8_BASE" || fail "copy"
            fi
            [ "$(stat -Lc %s "$Q8_BASE")" = "$want" ] || fail "copy: size"
            stamp "reference $(stat -Lc %s "$Q8_BASE") bytes"
        fi
        touch "$WORK/copy.done" ;;
    retype)
        stamp "retype"
        mkdir -p "$OUTDIR"
        ${WRAP:-} env SCRIPTS="$SCRIPTS" MODEL="$MODEL_U" OUT="$OUTDIR" PREFIX="$PREFIX" QUANTIZE="${QUANTIZE:?}" \
            GGML="${GGML:?}" TEST="${TEST:?}" JOBS="${JOBS:-8}" LINK=1 bash "$HERE/retype.sh" || fail "retype"
        touch "$WORK/retype.done" ;;
    gate)
        stamp "gate: md5 against $EXPECT_MD5"
        if diff <(sort -k2 "$EXPECT_MD5") <(sort -k2 "$OUTDIR/$PREFIX.md5"); then
            stamp "md5 the same as the expected"
        else
            fail "md5 differs"
        fi
        touch "$WORK/gate.done" ;;
    scores)
        if [ -n "${LOCK:-}" ]; then
            stamp "waiting for $LOCK"
            until mkdir "$LOCK" 2> /dev/null; do sleep 15; done
            trap 'rm -rf "$LOCK"' EXIT
            trap 'exit 1' TERM INT HUP
            echo "C1237 KLD (8-bit hyper-connections), from $(date -Is), driver pid $$" > "$LOCK/owner"
            stamp "took $LOCK"
        fi
        MODEL_H="$OUTDIR/$PREFIX-00001-of-00003.gguf" bash "$HERE/run.sh"
        [ -f "$WORK/FAILED" ] && fail "scores"
        if [ -n "${LOCK:-}" ]; then rm -rf "$LOCK"; trap - EXIT; stamp "gave back $LOCK"; fi ;;
    *) fail "unknown step $s" ;;
    esac
done
stamp "chain end"
