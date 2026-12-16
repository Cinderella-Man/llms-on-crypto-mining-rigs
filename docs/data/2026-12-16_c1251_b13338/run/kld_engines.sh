#!/usr/bin/env bash
# kld_engines.sh: C1251 (Q2003). Does upstream b13338's merge move Swift Qwen3.8-Flash-Next Pascal Q2 GGUF's quality?
# Its greedy replies on the merge part from the base's (357ead6d8) at token 124 (code) and 56 (prose). One file (MODEL,
# UkisAI's Swift-1.5 GSQ-RCO Q2_0 as the v5 preset serves it), two engines: arm u the base's rig build (BIN_U), arm h
# the merge's (BIN_H), both under the whole v5 preset as a P106 runs it, each loaded twice (u2, h2: the repeats),
# scored against Swift-1.5's Q8_0 reference logits on agent text with C976's and C1103's driver (kld_depth.sh, beside
# this script, unchanged from C1180 and C1237; its ARM_BIN_<arm> gives each arm its engine).
# This is C1237's run.sh (docs/data/2026-12-15_c1237_hc8_kld/run/run.sh) with the engine as the only difference
# between the arms instead of the file.
#
# The text is read three ways, as in C1180 (the preset's micro-batches; the call size is the workload's):
#   L  long calls: -b 4096 -ub 256 (the preset): a prompt longer than the taper's limit.
#   S  short calls of S_CALL tokens (1,024): an agent turn's new text; the taper reads each call in micro-batches of 64.
#   V  four-token calls, as a verify pass (-b 4 -ub 4): the products of 2 to 8 tokens and the sparse decode kernel.
# Passes (each its own folder under WORK):
#   L, S, V    12 stretches of 8,192 tokens (-c 8192, each scored on positions 4,096-8,191) against the Q8_0 reference
#              (Q8_BASE: its logits on the same 12 stretches, written by the quality chain FN1b), arms u h u2 h2
#   Ld, Sd, Vd the 12 stretches with u writing the reference and h scored against it: the merge's own movement. After
#              each, the self-written reference is checked against the Q8_0 reference's tokens (tokens_check.py, to
#              WORK/tokens_check.txt) and removed unless KEEP_REFS=1 (24 GB each)
# Both arms (C1180's arm a): PRESET_ENV whole, LLAMA_HOP_CAST_AT=HOP_AT (the rig's eight card boundaries at
#   -ts 6,6,6,6,5,6,5,6,3: layers 6,12,18,24,29,35,40,46; on three cards the cast is put there instead of at their two
#   boundaries) and LLAMA_UBATCH_TAPER from PRESET_ARGS' --ubatch-taper; -fa on, the preset's -b and -ub; then
#   `<list> $(pascal_force_preset "<list>")` from scripts/pascal_forced.sh; in V the sparse kernel at the preset's own
#   1. Not reached by llama-perplexity, in both arms alike: -bs, --ctx-checkpoints-incall, the taper's cuts=1 and text
#   reuse.
#
# The rule (fixed before the run, 2026-12-16 ~04:35; C1180's and C1237's): in L, S and V, per stretch i,
# D_i = KLD(h)_i - KLD(u)_i against the Q8_0 reference; mean D over the 12 stretches, SE = sd/sqrt(12), t = mean/SE;
# the repeats' spread s = the larger of |mean KLD(h2) - mean KLD(h)| and |mean KLD(u2) - mean KLD(u)|. The merge costs
# quality in that reading when mean D > s and t >= 3; it gains when mean D < -s and t <= -3; otherwise no measurable
# change. The change is also given as a share of u's own distance (mean D / mean KLD(u)). Top-token agreement and the
# ln PPL ratio are reported by the same form and do not decide. Ld, Sd and Vd are sizes, reported without a rule.
# Validity: every arm of a pass reads the same reference perplexity; every arm's log names the cast before the eight
# layers (and in S the taper's plan); the self-written references read the Q8_0 reference's tokens.
#
# WORK/DONE at the end; WORK/FAILED if a pass failed. Correctness only: no time is read.
# Env: WORK, BIN_U and BIN_H (the two builds' bin), MODEL (shard 1 of 3), TEXT, GPUS, MOUNTS, DOCKER_ARGS, CNAME,
#      PRESET_FILE, Q8_BASE, JIT (WORK/jit), HOP_AT, S_CALL (1024), PREFLIGHT (a CUDA check of the cards, run before
#      each pass; optional), IMAGE, KEEP_REFS (0), PYTHON (python3), LOCK (a folder made with mkdir while the cards are
#      held; optional), PASSES (default "L S V Ld Sd Vd"; set and empty: print the arms' settings only).
set -uo pipefail
: "${WORK:?}" "${BIN_U:?}" "${BIN_H:?}" "${MODEL:?}" "${TEXT:?}" "${GPUS:?}" "${PRESET_FILE:?}" "${Q8_BASE:?}"
HERE=$(cd "$(dirname "$0")" && pwd)
PF=$HERE/pascal_forced.sh
[ -f "$PF" ] || PF=$HERE/../../../../scripts/pascal_forced.sh
# shellcheck source=/dev/null
. "$PF"
PENV=$(set +u; . "$PRESET_FILE" > /dev/null; echo "$PRESET_ENV")
PARGS=$(set +u; . "$PRESET_FILE" > /dev/null; echo "$PRESET_ARGS")
[ -n "$PENV" ] && [ -n "$PARGS" ] || { echo "no PRESET_ENV or PRESET_ARGS in $PRESET_FILE"; exit 1; }
TAPER=$(grep -oE -- '--ubatch-taper [^ ]+' <<< "$PARGS" | cut -d' ' -f2)
UB_A=$(grep -oE -- '(^| )-ub [0-9]+' <<< "$PARGS" | awk '{print $2}')
B_A=$(grep -oE -- '(^| )-b [0-9]+' <<< "$PARGS" | awk '{print $2}')
[ -n "$TAPER" ] && [ -n "$UB_A" ] && [ -n "$B_A" ] || { echo "cannot read the preset's lines"; exit 1; }
HOP_AT=${HOP_AT:-6,12,18,24,29,35,40,46}
S_CALL=${S_CALL:-1024}
ENV_A="$PENV LLAMA_HOP_CAST_AT=$HOP_AT LLAMA_UBATCH_TAPER=$TAPER"
FULL_A="$ENV_A $(pascal_force_preset "$ENV_A")"
export BIN=$BIN_U TEXT GPUS MOUNTS DOCKER_ARGS
export CNAME=${CNAME:-c1251-kld}
export JIT=${JIT:-$WORK/jit}
export ARGS="-ngl 99 -fit off --no-host -ts 1,1,1"
export PRESET_ENV=""
echo "taper: $TAPER; -b $B_A -ub $UB_A; short calls: $S_CALL; hops cast before: $HOP_AT"
echo "both arms: $FULL_A"
echo "model: $MODEL"
echo "u: $BIN_U"
echo "h: $BIN_H"
bin_of() { case $1 in u|u2) echo "$BIN_U" ;; h|h2) echo "$BIN_H" ;; esac; }
# set_arms MODE: the four arms' variables for that reading (u2 and h2 are u and h again)
set_arms() {
    local b ub e=$FULL_A
    case $1 in
        L) b=$B_A ub=$UB_A ;;
        S) b=$S_CALL ub=$UB_A ;;
        V) b=4 ub=4; e="$FULL_A GGML_CUDA_FATTN_SPARSE_PASCAL=1" ;;
    esac
    for x in u h u2 h2; do
        export "ARM_ENV_$x=$e" "ARM_UB_$x=$ub" "ARM_ARGS_$x=-fa on -b $b -lv 4" "ARM_BIN_$x=$(bin_of $x)"
    done
}

PASSES=${PASSES-L S V Ld Sd Vd}   # set and empty: no pass (prints the arms' settings only)
rm -f "$WORK/DONE" "$WORK/FAILED"
mkdir -p "$WORK"
if [ -n "$PASSES" ] && [ -n "${LOCK:-}" ]; then
    echo "waiting for $LOCK $(date -Is)"
    until mkdir "$LOCK" 2> /dev/null; do sleep 30; done
    trap 'rm -rf "$LOCK"' EXIT
    echo "$$ C1251 KLD (base against merge engines), from $(date -Is)" > "$LOCK/holder"
    echo "lock taken $(date -Is)"
fi
for p in $PASSES; do
    case $p in
        L|S|V)    set_arms "$p"; arms="u h u2 h2" ;;
        Ld|Sd|Vd) set_arms "${p%d}"; arms="u h" ;;
        *)        echo "unknown pass $p"; touch "$WORK/FAILED"; continue ;;
    esac
    v=ARM_ARGS_u; w=ARM_UB_u; echo "pass $p: -ub ${!w} ${!v}"
    echo "==== pass $p $(date -Is)"
    if [ -n "${PREFLIGHT:-}" ] && ! "$PREFLIGHT" -q -g "$GPUS"; then
        echo "preflight failed before pass $p"; touch "$WORK/FAILED"; break
    fi
    bad=0
    for arm in $arms; do
        case $p in
            L|S|V) base=$Q8_BASE ;;
            *)     base=$WORK/$p/base.8192.kld; [ "$arm" = u ] && base= ;;   # u writes the pass's own reference
        esac
        if [ -n "$base" ]; then
            BASE_FILE=$base OUT=$WORK/$p CHUNKS=12 DEPTHS=8192 ARMS=$arm MODEL=$MODEL bash "$HERE/kld_depth.sh"
        else
            env -u BASE_FILE OUT=$WORK/$p CHUNKS=12 DEPTHS=8192 ARMS=$arm MODEL=$MODEL bash "$HERE/kld_depth.sh"
        fi
        [ -f "$WORK/$p/failed" ] && bad=1
    done
    if [ $bad = 1 ]; then touch "$WORK/$p/failed" "$WORK/FAILED"; fi
    case $p in
        Ld|Sd|Vd)
            r=$WORK/$p/base.8192.kld
            if [ -f "$r" ]; then
                "${PYTHON:-python3}" -I "$HERE/tokens_check.py" "$Q8_BASE" "$r" | tail -n 1 >> "$WORK/tokens_check.txt" \
                    || touch "$WORK/FAILED"
                [ "${KEEP_REFS:-0}" = 1 ] || rm -f "$r"
            fi ;;
    esac
done
echo "==== end $(date -Is)"
touch "$WORK/DONE"
