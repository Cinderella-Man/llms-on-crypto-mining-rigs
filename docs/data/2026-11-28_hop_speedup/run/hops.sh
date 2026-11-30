#!/usr/bin/env bash
# Card-to-card hops on Qwen3.8-Flash-Next (2026-11-28): where a hop's time goes in the engine, and what the mailbox
# hop gives. The v5 preset (release/flash-next-v5/settings.env: UkisAI's Swift-1.5 GSQ-RCO Q2_0, its n-gram table in a
# third shard, and the MTP draft, on; 131,072 tokens, -ub 256) on nine P106-090 cards, one build (a pascal-p106-v5
# tree), on the deep lane. In a layer split one card works at a time and hands its residual (four streams of 2,560
# values a token) to the next card through host memory, eight hops a pass: the preset casts it to Q8_0 at each card
# boundary (LLAMA_HOP_CAST=q8_0, 10,880 B a token) and sends it through a pinned host ring (GGML_CUDA_HOP_STAGED=1).
# Lanes, each on one rig and boot, loads alternating, the second round in reverse order (Q1253); LANE=ring (the staged
# ring's chunk count and slot size), timing, wc, nccl, mbset (the mailbox's chunks and poll pause) and mbthr (its threads
# a kernel) are described at their arms below:
#   LANE=bytes   how a hop's cost scales with its bytes, which decides what a faster link (Gen2, Q994) can give:
#                q8   the preset (control): Q8_0 hops through the staged ring, 10,880 B a token
#                f16  F16 hops through the staged ring, 20,480 B a token (KLD passed, Q231)
#                f32  no cast: F32 hops through the staged ring, 40,960 B a token (exact)
#                drv  Q8_0 hops through the driver's own staged peer copy (GGML_CUDA_HOP_STAGED unset)
#   LANE=mailbox the mailbox hop (Q682, C143): a kernel on each card through a ring in mapped pinned host memory, the
#                residual streamed in chunks with a sequence flag each, so the second leg starts on the first chunk:
#                q8   the preset (control)
#                mbd  the mailbox for hops up to 64 KiB (decode and verify passes; prompt micro-batches stay on the
#                     staged ring): GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64
#                mba  the mailbox for every hop: GGML_CUDA_HOP_MAILBOX=1
#                mbg  the mailbox, hops above 64 KiB through its gate buffers ordered by events (C886, Q1606), 1 MiB
#                     each (4 MiB pinned a boundary instead of the default 16): GGML_CUDA_HOP_MAILBOX=1
#                     GGML_CUDA_HOP_MAILBOX_GATE_KB=64 GGML_CUDA_HOP_MAILBOX_GATE_BUF_KB=1024. A hop larger than a gate
#                     buffer leaves the mailbox for the staged ring, so the gate takes the hops of 64 KiB to 1 MiB (the
#                     taper's 64-token micro-batches, 696,320 B) and the 256-token micro-batches (2,785,280 B) stay on
#                     the preset's ring: at depths 8,192 and 32,768 this arm reads prompts as mbd does
# Depths 0, 8,192 and 32,768 (the prompt read at each depth is the prompt measure; 256 tokens at temperature 0 twice per
# depth, then once with the preset's sampler, every reply kept).
# Run from the repository's root on a machine that runs only ssh and tar; everything timed runs detached on the rig.
# Env: RIG (the rig's ssh alias), WORK (the run folder on the rig), BIN (the build's llama-server on the rig), MODEL
# (the model's first shard on the rig; the other shards beside it), MODEL_DRAFT (the MTP draft on the rig), TEXT_LOCAL
# (the recorded agent text here, as R245), PRESET (default release/flash-next-v5/settings.env), OUT (here, for collect),
# LANE (bytes, mailbox, ring, timing, wc, nccl, mbset or mbthr). STEP: dry, start, wait, status, collect, stop (as R245's run/r245.sh).
set -uo pipefail
: "${RIG:?RIG=<ssh alias of the rig>}"
: "${LANE:?LANE=bytes|mailbox|ring|timing|wc|nccl|mbset|mbthr}"
export RIG WORK=${WORK:-/tmp/hops-$LANE}
[ -n "${DRY:-}" ] && export DRY
L=bench/deep_lane/remote.sh
CAST=LLAMA_HOP_CAST
STAGED=GGML_CUDA_HOP_STAGED
MB=GGML_CUDA_HOP_MAILBOX
common() {
  export PRESET=${PRESET:-release/flash-next-v5/settings.env} BIN=${BIN:?} MODEL=${MODEL:?} \
    MODEL_DRAFT=${MODEL_DRAFT:?} DRAFT=on TEXT_LOCAL=${TEXT_LOCAL:?} \
    TAG='^t1swift/' SAMPLER_PASS=1 N_PREDICT=256 KEEP_REPLY=1 DEPTHS="0 8192 32768"
  case $LANE in
  bytes)
    export ENV_DROP="$CAST $STAGED" ARMS="q8 f16 f32 drv" \
      ARM_ENV_q8="$CAST=q8_0 $STAGED=1" ARM_ENV_f16="$CAST=f16 $STAGED=1" ARM_ENV_f32="$STAGED=1" \
      ARM_ENV_drv="$CAST=q8_0 $STAGED=0" \
      LOADS="warm:q8 q8a:q8 f16a:f16 f32a:f32 drva:drv drvb:drv f32b:f32 f16b:f16 q8b:q8" ;;
  mailbox)
    export ENV_DROP="" ARMS="q8 mbd mba mbg" \
      ARM_ENV_q8="$MB=0" ARM_ENV_mbd="$MB=1 ${MB}_MAX_KB=64" ARM_ENV_mba="$MB=1" \
      ARM_ENV_mbg="$MB=1 ${MB}_GATE_KB=64 ${MB}_GATE_BUF_KB=1024" \
      LOADS="warm:q8 q8a:q8 mbda:mbd mbaa:mba mbga:mbg mbgb:mbg mbab:mba mbdb:mbd q8b:q8" ;;
  ring)
    # the staged ring's own settings (Q751): chunks per hop (default 2) and slot size (default 256 KiB, 4 slots). In
    # C140's hop bench (docs/data/2026-11-04_megakernel_rig/) a four-token Q8_0 verify hop (43,520 B) took 377.7 us
    # in 2 chunks and 336.9 in 4, a one-token hop (10,880 B) 126.7 and 130.2; prompt micro-batches (2.79 MB a hop at
    # -ub 256) go through the ring in slot-sized chunks
    #            q8   the preset (control)
    #            c4   GGML_CUDA_HOP_CHUNKS=4
    #            c8   GGML_CUDA_HOP_CHUNKS=8
    #            s1m  GGML_CUDA_HOP_SLOT_KB=1024 (4 MiB pinned a boundary instead of 1)
    export ENV_DROP="" ARMS="q8 c4 c8 s1m" \
      ARM_ENV_q8="GGML_CUDA_HOP_CHUNKS=2" ARM_ENV_c4="GGML_CUDA_HOP_CHUNKS=4" ARM_ENV_c8="GGML_CUDA_HOP_CHUNKS=8" \
      ARM_ENV_s1m="GGML_CUDA_HOP_SLOT_KB=1024" \
      LOADS="warm:q8 q8a:q8 c4a:c4 c8a:c8 s1ma:s1m s1mb:s1m c8b:c8 c4b:c4 q8b:q8" ;;
  timing)
    # each hop's time in the engine (GGML_CUDA_HOP_TIMING, Q1944; fork pascal-p106-v5-hop-paths, so BIN must be that
    # build): a stamp kernel of %globaltimer on each side of every hop, each card's clock related to the host's; the
    # summary goes to the server's log when it stops, every hop to a CSV in the run's out folder
    #            q8    the preset, timing off (control: the stamps' own cost)
    #            q8t   the preset, timing on
    #            f32t  F32 hops (no cast) through the staged ring, timing on
    #            mbdt  the mailbox for hops up to 64 KiB, timing on
    T="GGML_CUDA_HOP_TIMING=1 GGML_CUDA_HOP_TIMING_FILE=$WORK/out/hoptiming"
    export ENV_DROP="$CAST $STAGED" ARMS="q8 q8t f32t mbdt" \
      ARM_ENV_q8="$CAST=q8_0 $STAGED=1" ARM_ENV_q8t="$CAST=q8_0 $STAGED=1 $T-q8t-%p.csv" \
      ARM_ENV_f32t="$STAGED=1 $T-f32t-%p.csv" ARM_ENV_mbdt="$CAST=q8_0 $STAGED=1 $MB=1 ${MB}_MAX_KB=64 $T-mbdt-%p.csv" \
      LOADS="warm:q8 q8a:q8 q8ta:q8t f32ta:f32t mbdta:mbdt mbdtb:mbdt f32tb:f32t q8tb:q8t q8b:q8" ;;
  wc)
    # write-combined hop buffers (GGML_CUDA_HOP_WC, Q1946; the same build as LANE=timing)
    #            q8    the preset (control)
    #            wcr   the staged ring's slots write-combined: GGML_CUDA_HOP_WC=1
    #            mbd   the mailbox for hops up to 64 KiB
    #            mbdw  the same with the mailbox's slots write-combined: GGML_CUDA_HOP_WC=2
    export ENV_DROP="" ARMS="q8 wcr mbd mbdw" \
      ARM_ENV_q8="GGML_CUDA_HOP_WC=0" ARM_ENV_wcr="GGML_CUDA_HOP_WC=1" ARM_ENV_mbd="$MB=1 ${MB}_MAX_KB=64" \
      ARM_ENV_mbdw="$MB=1 ${MB}_MAX_KB=64 GGML_CUDA_HOP_WC=2" \
      LOADS="warm:q8 q8a:q8 wcra:wcr mbda:mbd mbdwa:mbdw mbdwb:mbdw mbdb:mbd wcrb:wcr q8b:q8" ;;
  nccl)
    # the hops through NCCL's send and receive (GGML_CUDA_HOP_NCCL, Q1947; the hop-paths build linked with NCCL, so BIN
    # must be that build): on this board NCCL takes its shared host memory transport. Its buffers are kept small for the
    # 4 GB host (NCCL_BUFFSIZE 1 MiB instead of 4, at most 2 channels: est. ~20 MiB of pinned memory for the 8 boundaries)
    #            q8    the preset (control)
    #            ncd   NCCL for hops up to 64 KiB (decode, verify); prompt micro-batches on the staged ring
    #            nca   NCCL for every hop
    #            mbd   the mailbox for hops up to 64 KiB (the mailbox lane's best decode arm, for comparison)
    N="NCCL_BUFFSIZE=1048576 NCCL_MAX_NCHANNELS=2"
    export ENV_DROP="" ARMS="q8 ncd nca mbd" \
      ARM_ENV_q8="GGML_CUDA_HOP_NCCL=0" ARM_ENV_ncd="GGML_CUDA_HOP_NCCL=1 GGML_CUDA_HOP_NCCL_MAX_KB=64 $N" \
      ARM_ENV_nca="GGML_CUDA_HOP_NCCL=1 $N" ARM_ENV_mbd="$MB=1 ${MB}_MAX_KB=64" \
      LOADS="warm:q8 q8a:q8 ncda:ncd ncaa:nca mbda:mbd mbdb:mbd ncab:nca ncdb:ncd q8b:q8" ;;
  mbset)
    # the mailbox's own settings (Q1945, C1204), each on top of mbd, the mailbox for hops up to 64 KiB, which gained on
    # decode in three of the four 2026-11-28 lanes that ran it at its defaults: 8 chunks a hop, polls at most 4 us apart,
    # 256 threads a kernel (fork ggml/src/ggml-cuda/hop-mailbox.cu). A one-token Q8_0 hop (10,880 B) is 1,360 B a chunk
    # in 8 chunks, a four-token verify hop (43,520 B) 5,440 B; a chunk is at least 256 B and at most a slot (32 KiB). The
    # preset stays under every arm, so prompt micro-batches go through its staged ring in 4 chunks
    #            mbd   the mailbox for hops up to 64 KiB at its defaults (control)
    #            k4    4 chunks a hop: GGML_CUDA_HOP_MAILBOX_CHUNKS=4
    #            k16   16 chunks a hop: GGML_CUDA_HOP_MAILBOX_CHUNKS=16
    #            p1    polls at most 1 us apart: GGML_CUDA_HOP_MAILBOX_POLL_US=1
    #            p16   polls at most 16 us apart: GGML_CUDA_HOP_MAILBOX_POLL_US=16
    D="$MB=1 ${MB}_MAX_KB=64"
    export ENV_DROP="" ARMS="mbd k4 k16 p1 p16" \
      ARM_ENV_mbd="$D" ARM_ENV_k4="$D ${MB}_CHUNKS=4" ARM_ENV_k16="$D ${MB}_CHUNKS=16" \
      ARM_ENV_p1="$D ${MB}_POLL_US=1" ARM_ENV_p16="$D ${MB}_POLL_US=16" \
      LOADS="warm:mbd mbda:mbd k4a:k4 k16a:k16 p1a:p1 p16a:p16 p16b:p16 p1b:p1 k16b:k16 k4b:k4 mbdb:mbd" ;;
  mbthr)
    # the mailbox's threads a kernel (Q1945, C1204, after mbset kept its chunks and poll pause at their defaults): each
    # side of a hop is one block, the sending kernel copying a chunk into its ring slot 16 B a thread, the receiving one
    # copying every chunk already in the ring out of it. At 8 chunks a one-token Q8_0 hop (10,880 B) is 85 such copies a
    # chunk, one pass at 128 threads or more; a four-token verify hop (43,520 B) is 340 a chunk, three passes at 128
    # threads, two at 256 and one at 512. The preset stays under every arm (prompt micro-batches through its staged ring
    # in 4 chunks, GGML_CUDA_HOP_CHUNKS=4)
    #            mbd   the mailbox for hops up to 64 KiB at its defaults, 256 threads a kernel (control)
    #            t128  128 threads a kernel: GGML_CUDA_HOP_MAILBOX_THREADS=128
    #            t512  512 threads a kernel: GGML_CUDA_HOP_MAILBOX_THREADS=512
    D="$MB=1 ${MB}_MAX_KB=64"
    export ENV_DROP="" ARMS="mbd t128 t512" \
      ARM_ENV_mbd="$D" ARM_ENV_t128="$D ${MB}_THREADS=128" ARM_ENV_t512="$D ${MB}_THREADS=512" \
      LOADS="warm:mbd mbda:mbd t128a:t128 t512a:t512 t512b:t512 t128b:t128 mbdb:mbd" ;;
  *) echo "LANE=bytes|mailbox|ring|timing|wc|nccl|mbset|mbthr"; exit 1 ;;
  esac
}
case ${STEP:-start} in
dry) common; DRY=1 bash $L start ;;
start) common; bash $L start ;;
wait) bash $L wait ;;
status) bash $L status ;;
collect) OUT=${OUT:?} bash $L collect ;;
stop) bash $L stop ;;
*) echo "STEP=dry|start|wait|status|collect|stop"; exit 1 ;;
esac
