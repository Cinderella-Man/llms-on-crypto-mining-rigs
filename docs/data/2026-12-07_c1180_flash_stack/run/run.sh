#!/usr/bin/env bash
# run.sh: C1180 (Q1916), the Flash-Next half. Do the lines of Flash-Next's v5 preset that change the numbers (the
# [lossy] and [order] lines of release/flash-next-v5/settings.env, docs/reply_effects.md) add up? Swift GSQ-RCO Q2_0
# with the full preset (arm a) and with every [lossy] and [order] line set back to the plain engine's choice (arm b),
# each loaded twice (a2, b2: the repeats), scored against Swift-1.5's Q8_0 reference logits on agent text with C976's
# and C1103's driver (kld_depth.sh, beside this script, unchanged).
#
# llama-perplexity reaches a preset line only where its calls look like the server's calls that line acts on, so the
# text is read three ways (the call size is the workload's, the same in both arms; the micro-batches are each arm's):
#   L  long calls: a prompt longer than the taper's limit. a: -b 4096 -ub 256 (the preset); b: -b 2048 -ub 512
#      (llama.cpp's defaults). Reaches the 8-bit hops and the micro-batch size.
#   S  short calls of S_CALL tokens (1,024): an agent turn's new text under the taper's 1,400. a: the taper reads each
#      call in micro-batches of 64, so the sparse prompt attention (up to 128 tokens) takes them too; b: -ub 512.
#      Reaches the hops, the taper and the sparse prompt kernel.
#   V  four-token calls, as a verify pass (-b 4 -ub 4 in both arms; run after the default passes): the k-column
#      kernels and the sparse decode kernel's ratio and split count. Reaches the hops and those five lines.
# Passes (each its own folder under WORK):
#   L, S   12 stretches of 8,192 tokens (-c 8192, each scored on positions 4,096-8,191) against the Q8_0 reference
#          (Q8_BASE: its logits on the same 12 stretches, written by the quality chain FN1b), arms b a b2 a2
#   W      one window of 65,536 tokens (scored on positions 32,768-65,535), long calls as L. No Q8_0 reference exists
#          at this length (the Q8_0 needs 188 GB), so b writes the reference and a, b2, a2 are scored against it: the
#          stack's own movement at depth and the floor
#   Ld, Sd, Vd the 12 stretches with b writing the reference and a scored against it: the stack's own movement, the
#          size to set beside each line's own check (Vd after V)
#   V      as L against the Q8_0 reference, -b 4 -ub 4 in both arms (24,576 calls a load); run with PASSES="V Vd"
#          after the default passes
# The arms, from PRESET_FILE:
#   a  PRESET_ENV whole, LLAMA_HOP_CAST_AT=HOP_AT (the rig's eight card boundaries at -ts 6,6,6,6,5,6,5,6,3: layers
#      6,12,18,24,29,35,40,46, as the rig logs them; on three cards the cast is put there instead of at their two
#      boundaries) and LLAMA_UBATCH_TAPER from PRESET_ARGS' --ubatch-taper (it changes only calls under its limit);
#      -fa on, the preset's -b and -ub
#   b  PRESET_ENV without every name whose line is tagged [lossy] or [order] (read from the tags); -fa auto, -b 2048
#      -ub 512 (llama.cpp's defaults), no taper
#   Both run as a P106 runs them: `<list> $(pascal_force_preset "<list>")` from scripts/pascal_forced.sh, each arm's
#   forced set from its own list. Not reached by llama-perplexity, in both arms alike: -bs (sampling on the cards),
#   --ctx-checkpoints-incall and the taper's cuts=1 (server calls cut at checkpoints), and text reuse ([input], the
#   server's multi-turn use).
#
# The rule (fixed before the run, 2026-12-07; V, added after the default passes, is read by the same rule): in L and
# S, per stretch i, D_i = KLD(a)_i - KLD(b)_i against the Q8_0
# reference; mean D over the 12 stretches, SE = sd/sqrt(12), t = mean/SE; the repeats' spread s = the larger of
# |mean KLD(a2) - mean KLD(a)| and |mean KLD(b2) - mean KLD(b)|. The stack costs quality in that reading when mean D > s
# and t >= 3 (beyond the repeats' spread and three standard errors across stretches); otherwise the lines add up as
# their single checks said (no measurable cost). The repeats alone cannot be the yardstick for a difference between
# two settings: a repeat of one setting can be the same bits while any change of order moves every stretch by
# rounding, which has no direction, so the stretches' own error is the second condition. Top-token disagreement and
# the ln PPL ratio are reported by the same form and do not decide. Ld, Sd and W are sizes, reported without a rule.
# Validity: every arm of a pass reads the same reference perplexity; a's logs name the cast before the eight layers,
# b's no cast; a's S logs name the taper's plan; the repeats' own spread; the self-written references read the same
# tokens as the Q8_0 reference (tokens_check.py).
#
# WORK/DONE at the end; WORK/FAILED if a pass failed. Correctness only: no time is read.
# Env: WORK, BIN (the build's bin), MODEL (shard 1 of 3), TEXT, GPUS, MOUNTS, DOCKER_ARGS, CNAME, PRESET_FILE,
#      Q8_BASE, JIT (WORK/jit), HOP_AT, S_CALL (1024), PREFLIGHT (a CUDA check of the cards, run before each pass;
#      optional), IMAGE, PASSES (default "L S W Ld Sd"; set and empty: print each arm's settings only).
set -uo pipefail
: "${WORK:?}" "${BIN:?}" "${MODEL:?}" "${TEXT:?}" "${GPUS:?}" "${PRESET_FILE:?}" "${Q8_BASE:?}"
HERE=$(cd "$(dirname "$0")" && pwd)
PF=$HERE/pascal_forced.sh
[ -f "$PF" ] || PF=$HERE/../../../../scripts/pascal_forced.sh
# shellcheck source=/dev/null
. "$PF"
PENV=$(set +u; . "$PRESET_FILE" > /dev/null; echo "$PRESET_ENV")
PARGS=$(set +u; . "$PRESET_FILE" > /dev/null; echo "$PRESET_ARGS")
[ -n "$PENV" ] && [ -n "$PARGS" ] || { echo "no PRESET_ENV or PRESET_ARGS in $PRESET_FILE"; exit 1; }
# the names of PRESET_ENV's lines tagged [lossy] or [order]
CHANGED=$(sed -nE 's/^PRESET_ENV="\$PRESET_ENV ([A-Za-z0-9_]+)=[^"]*" *# \[(lossy|order)\].*/\1/p' "$PRESET_FILE")
TAPER=$(grep -oE -- '--ubatch-taper [^ ]+' <<< "$PARGS" | cut -d' ' -f2)
UB_A=$(grep -oE -- '(^| )-ub [0-9]+' <<< "$PARGS" | awk '{print $2}')
B_A=$(grep -oE -- '(^| )-b [0-9]+' <<< "$PARGS" | awk '{print $2}')
[ -n "$CHANGED" ] && [ -n "$TAPER" ] && [ -n "$UB_A" ] && [ -n "$B_A" ] || { echo "cannot read the preset's lines"; exit 1; }
HOP_AT=${HOP_AT:-6,12,18,24,29,35,40,46}
S_CALL=${S_CALL:-1024}
# drop "<NAME=value ...>" NAME...: the list without those names
drop() {
    local kv n out="" keep
    for kv in $1; do
        keep=1
        for n in "${@:2}"; do [ "${kv%%=*}" = "$n" ] && keep=0; done
        [ $keep = 1 ] && out+="$kv "
    done
    echo "${out% }"
}
# shellcheck disable=SC2086
ENV_A="$PENV LLAMA_HOP_CAST_AT=$HOP_AT LLAMA_UBATCH_TAPER=$TAPER"
# shellcheck disable=SC2086
ENV_B="$(drop "$PENV" $CHANGED)"
FULL_A="$ENV_A $(pascal_force_preset "$ENV_A")"
FULL_B="$ENV_B $(pascal_force_preset "$ENV_B")"
export BIN MODEL TEXT GPUS MOUNTS DOCKER_ARGS
export CNAME=${CNAME:-c1180}
export JIT=${JIT:-$WORK/jit}
export ARGS="-ngl 99 -fit off --no-host -ts 1,1,1"
export PRESET_ENV=""
echo "lines set back in b ([lossy], [order]): $(echo $CHANGED)"
echo "taper: $TAPER; a: -b $B_A -ub $UB_A; b: -b 2048 -ub 512; short calls: $S_CALL; hops cast before: $HOP_AT"
echo "arm a: $FULL_A"
echo "arm b: $FULL_B"
# set_arms MODE: the four arms' variables for that reading (a2 and b2 are a and b again)
set_arms() {
    local ba bb ua ub
    case $1 in
        L|W) ba=$B_A bb=2048 ua=$UB_A ub=512 ;;
        S)   ba=$S_CALL bb=$S_CALL ua=$UB_A ub=512 ;;
        V)   ba=4 bb=4 ua=4 ub=4 ;;
    esac
    # V: the sparse kernel at the preset's own 1, not pascal_force_preset's 2. The rig build has no Turing code, so 1
    # already runs it on a newer card, and only 1 applies _MIN_RATIO (2 takes every call at any cache size), the line
    # a four-token verify pass is there to reach. L, S and W ran with the 2.
    local ea=$FULL_A
    [ "$1" = V ] && ea="$FULL_A GGML_CUDA_FATTN_SPARSE_PASCAL=1"
    for x in a a2; do
        export "ARM_ENV_$x=$ea" "ARM_UB_$x=$ua" "ARM_ARGS_$x=-fa on -b $ba -lv 4"
    done
    for x in b b2; do
        export "ARM_ENV_$x=$FULL_B" "ARM_UB_$x=$ub" "ARM_ARGS_$x=-fa auto -b $bb -lv 4"
    done
}
PASSES=${PASSES-L S W Ld Sd}   # set and empty: no pass (prints each arm's settings only)
rm -f "$WORK/DONE" "$WORK/FAILED"
for p in $PASSES; do
    unset BASE_FILE
    case $p in
        L|S|V) set_arms "$p"; depth=8192;  chunks=12; arms="b a b2 a2"; export BASE_FILE=$Q8_BASE ;;
        W)     set_arms W;    depth=65536; chunks=1;  arms="b a b2 a2" ;;
        Ld)    set_arms L;    depth=8192;  chunks=12; arms="b a" ;;
        Sd)    set_arms S;    depth=8192;  chunks=12; arms="b a" ;;
        Vd)    set_arms V;    depth=8192;  chunks=12; arms="b a" ;;
        *)     echo "unknown pass $p"; touch "$WORK/FAILED"; continue ;;
    esac
    for x in a b; do v=ARM_ARGS_$x; u=ARM_UB_$x; echo "pass $p arm $x: -ub ${!u} ${!v}"; done
    echo "==== pass $p $(date -Is)"
    if [ -n "${PREFLIGHT:-}" ] && ! "$PREFLIGHT" -q -g "$GPUS"; then
        echo "preflight failed before pass $p"; touch "$WORK/FAILED"; break
    fi
    OUT=$WORK/$p CHUNKS=$chunks DEPTHS=$depth ARMS="$arms" bash "$HERE/kld_depth.sh"
    [ -f "$WORK/$p/failed" ] && touch "$WORK/FAILED"
done
echo "==== end $(date -Is)"
touch "$WORK/DONE"
