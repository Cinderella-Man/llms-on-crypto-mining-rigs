#!/usr/bin/env bash
# C1250: the kernels sass_compare.sh found differing between two builds, looked at again (after run.sh's sass step).
# cuobjdump -sass of PROG in both builds (a CUDA container without a card), then:
#   sass_norm.py      each differing kernel without addresses, encodings and label numbers, and without global
#                     constant addresses ($W/norm.tsv)
#   sass_multiset.py  the kernels whose copies a new translation unit renumbers (MULTI, name patterns), compared as
#                     sets of listings, with a diff of the first copy where a base listing is missing ($W/multiset.txt)
# Env: W (outputs; holds $W/../sass-$PROG/sass_compare_differing.tsv from run.sh's sass step unless DIFFERING is set),
# BASE and HEAD (bin folders), PROG (test-backend-ops), MULTI (patterns), MOUNTS, DOCKER_ARGS, IMG. W is set last.
set -uo pipefail
: "${W:?}" "${BASE:?}" "${HEAD:?}"
PROG=${PROG:-test-backend-ops}
IMG=${IMG:-nvidia/cuda:12.9.2-devel-ubuntu24.04}
DIFFERING=${DIFFERING:-$(dirname "$W")/sass-$PROG/sass_compare_differing.tsv}
MULTI=${MULTI:-mul_mat_q.*ggml_type16ELi64E mul_mat_q_stream_k_fixupIL9ggml_type16E ^_Z13k_hop_mb_send kcol16quantize_records ^_Z20gated_delta_net_cudaILi16ELb0ELb0ELb1E}
HERE=$(cd "$(dirname "$0")" && pwd)
VOL=()
for m in ${MOUNTS:-}; do VOL+=(-v "$m:$m:ro"); done
mkdir -p "$W"
VOL+=(-v "$W:$W")
for t in base head; do
    b=$BASE; [ $t = head ] && b=$HEAD
    # shellcheck disable=SC2086
    docker run --rm ${DOCKER_ARGS:-} --network none -e NVIDIA_VISIBLE_DEVICES=void "${VOL[@]}" "$IMG" \
        bash -c "nice -n 19 cuobjdump -sass $b/$PROG > $W/$t.sass 2> $W/$t.err; echo rc=\$? > $W/$t.rc" &
done
wait
cat "$W/base.rc" "$W/head.rc"
nice -n 19 python3 -I "$HERE/sass_norm.py" "$W/base.sass" "$W/head.sass" "$DIFFERING" "$W/norm.tsv" > "$W/norm.txt"
head -n 1 "$W/norm.txt"
# shellcheck disable=SC2086
nice -n 19 python3 -I "$HERE/sass_multiset.py" "$W/base.sass" "$W/head.sass" $MULTI --diff > "$W/multiset.txt"
python3 -I - "$W/multiset.txt" <<'EOF'
import re, sys
miss = 0; names = 0
for l in open(sys.argv[1]):
    m = re.search(r"base copies (\d+), head copies (\d+), base copies found in the head (\d+)", l)
    if m:
        names += 1
        miss += int(m.group(1)) - int(m.group(3))
print(f"{names} names: base copies missing from the head without label numbers: {miss}")
EOF
rm -f "$W/base.sass" "$W/head.sass"
