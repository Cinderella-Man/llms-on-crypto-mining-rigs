#!/usr/bin/env bash
# C1250: the own step's IQ product arms spread over the cards. In run.sh they run one after another on the second card,
# about 14 minutes each; here each card takes a list of arms (PLAN), so the five arms after "unset" finish in about two
# arms' time. The same commands as run.sh's own_ninth_iq: test-backend-ops -o MUL_MAT,MUL_MAT_ID -p IQ_RE with the
# P106's matrix-vector kernels forced (pascal_forced.sh's PASCAL_FORCED_MMV) and the arm's switches; logs into $W/own
# and a line "<arm> rc=<code>" in $W/own/rc.txt, as run.sh writes them.
# Env: W (run.sh's work folder), T (the head's unpacked rig folder), REPO (pascal_forced.sh), MOUNTS,
# PLAN ("<card>:<arm>,<arm> ..."; an arm "wait=<arm>" first waits for that arm's line in rc.txt), [IQ_RE], [IMAGE],
# [LBL], [OPS] (default MUL_MAT,MUL_MAT_ID), [TAG] (inserted into the log names: iq<TAG>-<arm>).
# The multi-token kernels (GGML_CUDA_MTOK_IQ_FAST) take only fused gate/up products, which the plain MUL_MAT_ID cases
# do not build; their own check (C1138) is OPS='MUL_MAT_VEC_FUSION|MUL_MAT_ID_FUSION|MUL_MAT_ID_SHARED' with
# IQ_RE='type=(iq2_xxs|iq2_xs|iq2_s|iq1_m),', where the fault fails the routed + shared cases of 2-8 tokens.
set -uo pipefail
: "${W:?}" "${T:?}" "${REPO:?}" "${PLAN:?}"
IQ_RE=${IQ_RE:-type_a=(iq2_xxs|iq2_xs|iq2_s|iq1_m),}
OPS=${OPS:-MUL_MAT,MUL_MAT_ID}
TAG=${TAG:-}
IMAGE=${IMAGE:-nvidia/cuda:12.9.2-devel-ubuntu24.04}
LBL=${LBL:---label pascal-quants=1 --label c1251=1 --label c1251run=iq}
# shellcheck disable=SC1091
. "$REPO/pascal_forced.sh"
o=$W/own
VOL=(-v "$W:$W")
for m in ${MOUNTS:-}; do VOL+=(-v "$m:$m:ro"); done
arm_env() {
    case $1 in
        unset) echo "" ;;
        prmt)  echo "GGML_CUDA_MMQ_IQ2_PRMT=2" ;;
        iq1m)  echo "GGML_CUDA_MMQ_IQ1_M=2" ;;
        mtok1) echo "GGML_CUDA_MTOK_IQ_FAST=1" ;;
        mtok2) echo "GGML_CUDA_MTOK_IQ_FAST=2" ;;
        all)   echo "GGML_CUDA_MMQ_IQ2_PRMT=2 GGML_CUDA_MMQ_IQ1_M=2 GGML_CUDA_MTOK_IQ_FAST=2" ;;
        # the multi-token kernels' test fault (gate and up matrices swapped in the fast kernels): the fused gate/up
        # cases those kernels take must fail, which shows the arms above reach them (the switch logs nothing)
        mtok1-fault) echo "GGML_CUDA_MTOK_IQ_FAST=1 GGML_CUDA_MTOK_IQ_FAST_FAULT=1" ;;
        mtok2-fault) echo "GGML_CUDA_MTOK_IQ_FAST=2 GGML_CUDA_MTOK_IQ_FAST_FAULT=1" ;;
    esac
}
lane() {  # <card> <arms, comma-separated>
    local c=$1 a e
    for a in ${2//,/ }; do
        if [[ $a == wait=* ]]; then
            until grep -q "^iq${TAG}-${a#wait=} rc=" "$o/rc.txt" 2> /dev/null; do sleep 20; done
            continue
        fi
        e=$(arm_env "$a")
        docker run --rm $LBL --cpu-shares=256 --network none "${VOL[@]}" -e "CUDA_CACHE_PATH=$W/jitcache" \
            -e CUDA_CACHE_MAXSIZE=4294967296 --gpus "\"device=$c\"" "$IMAGE" \
            bash -c "env C1251_ARM=iq$TAG-$a $PASCAL_FORCED_MMV $e nice -n 19 timeout 7200 $T/bin/test-backend-ops test -b CUDA0 \
                -o '$OPS' -p '$IQ_RE' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > $o/iq$TAG-$a.log; echo iq$TAG-$a rc=\${PIPESTATUS[0]} >> $o/rc.txt" \
            > /dev/null 2>&1
        echo "$(date +%H:%M:%S) card $c iq$TAG-$a: $(grep "^iq$TAG-$a " "$o/rc.txt" | sed 's/.* //'), $(grep -aoE '[0-9]+/[0-9]+ tests passed' "$o/iq$TAG-$a.log" | tail -n 1)"
    done
}
for p in $PLAN; do
    lane "${p%%:*}" "${p#*:}" &
done
wait
echo "$(date +%H:%M:%S) own_iq done"
