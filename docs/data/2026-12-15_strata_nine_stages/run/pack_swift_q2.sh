#!/bin/bash
# Make Strata's native pack (index, float tensors, tokenizer; experts stay in the GGUF) of a Flash-Next GGUF with
# Strata's own terminal/tools/iq_pack.py, and an MTP pack of the Gyro repo's MTP draft with mtp_pack.py when MTP= is set.
# Usage: SRC=<strata tree> GGUF=<shard 1> OUT=<pack dir> [MTP=<mtp gguf> MTP_OUT=<dir>] pack_swift_q2.sh
# Runs in nvidia/cuda:12.9.2-devel-ubuntu24.04 (python3, numpy, regex from Ubuntu), low CPU share. Writes $OUT.log, $OUT.done.
set -u
SRC=${SRC:?} GGUF=${GGUF:?} OUT=${OUT:?} MTP=${MTP:-} MTP_OUT=${MTP_OUT:-}
rm -f "$OUT.done"
MOUNTS="-v "$WORK:$WORK""
docker run --rm --name strata-p106-pack-$(basename "$OUT") --label pascal-quants=1 --cpu-shares=256 $MOUNTS \
  -e SRC="$SRC" -e GGUF="$GGUF" -e OUT="$OUT" -e MTP="$MTP" -e MTP_OUT="$MTP_OUT" \
  nvidia/cuda:12.9.2-devel-ubuntu24.04 bash -c '
    set -e
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq >/dev/null && apt-get install -y -qq python3 python3-numpy python3-regex >/dev/null
    t0=$(date +%s)
    python3 -I "$SRC/terminal/tools/iq_pack.py" --gguf "$GGUF" --out "$OUT"
    echo "PACK_SECONDS $(( $(date +%s) - t0 ))"
    ls -la "$OUT"; du -sh "$OUT"
    if [ -n "$MTP" ]; then
      python3 -I "$SRC/terminal/tools/mtp_pack.py" --help | head -n 30
    fi
  ' > "$OUT.log" 2>&1
echo $? > "$OUT.done"
