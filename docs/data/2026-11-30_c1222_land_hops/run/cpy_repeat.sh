#!/usr/bin/env bash
# C1222: the large F32 -> Q4_0/Q4_1/Q5_0/Q5_1 copies (ne_src=[2560,4,512,1]) whose error sits at their threshold,
# N times per build: test-backend-ops draws new random inputs every run, so a case at the edge passes or fails by chance.
# Output: $OUT/cpy/<build>-<n>.sql (SQL output) and one line per run with the failed cases.
#   BASE=<unpacked base build> CAND=<unpacked candidate build> OUT=<folder> [N=5] [GPU=0] bash cpy_repeat.sh
set -uo pipefail
: "${BASE:?}" "${CAND:?}" "${OUT:?}"
N=${N:-5}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-$OUT/jitcache} CUDA_CACHE_MAXSIZE=4294967296
mkdir -p "$OUT/cpy"
for i in $(seq 1 "$N"); do
    for b in base cand; do
        dir=$BASE; [ "$b" = cand ] && dir=$CAND
        nice -n 19 "$dir/bin/test-backend-ops" test -b CUDA0 -o CPY -p 'type_dst=q[45]_[01],ne_src=\[2560,4,512,1\]' \
            --output sql > "$OUT/cpy/$b-$i.sql" 2> /dev/null
        echo "$b run $i: exit $?, $(grep -c "'test', '1', '1'" "$OUT/cpy/$b-$i.sql") passed, failed:" \
            "$(grep -o "ERR = [0-9.]* > [0-9.]*.*type_dst=q[0-9]_[0-9]" "$OUT/cpy/$b-$i.sql" | sed -E 's/ INSERT.*type_dst=/ /' | tr '\n' ';')"
    done
done
