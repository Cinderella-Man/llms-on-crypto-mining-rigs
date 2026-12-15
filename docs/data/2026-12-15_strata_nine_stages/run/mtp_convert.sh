#!/bin/bash
# Our Swift-1.5 MTP head (llama.cpp layout) as Strata MTP drafter folders, with run/mtp_swift_rt.py (Strata tool, changed).
set -u
B=${WORK:?WORK=<a work folder on a fast disk>}
IN=${MTP_GGUF:?MTP_GGUF=<the MTP head GGUF>}
docker run --rm --name strata-p106-mtp --label pascal-quants=1 --cpu-shares=256 -v "$WORK:$WORK" -v "$(dirname "$IN"):$(dirname "$IN")" \
  nvidia/cuda:12.9.2-devel-ubuntu24.04 bash -c "
    set -e; export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq >/dev/null && apt-get install -y -qq python3 python3-numpy >/dev/null
    cd $B/src-0231/terminal/tools
    python3 -I mtp_swift_rt.py --gguf $IN --out $B/mtp-swift-rt --block 48 --strip-unused-embd --draft-vocab-k 32768 --experts q8_0
    ls -la $B/mtp-swift-rt" > $B/mtp-swift-rt.log 2>&1
echo $? > $B/mtp-swift-rt.done
