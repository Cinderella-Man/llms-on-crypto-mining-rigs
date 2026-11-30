# Card-to-card hops on a P106 mining rig: what they cost, and every software path tried (2026-11-28)

What this measures: how long Qwen3.8-Flash-Next's hand-offs between cards take on nine P106-090 cards, where that time
goes, and whether any software path moves them faster than the v5 preset does. Everything here runs at stock clocks
with the PCIe links as the board trains them (no overclocking, no link-speed change). Registry rows
[Q1942](../../../quants/experiments.md) (the bytes lane), [Q682](../../../quants/experiments.md) (the mailbox),
[Q1943](../../../quants/experiments.md) (the staged ring's settings), [Q1945](../../../quants/experiments.md) (the
mailbox's settings), [Q1941](../../../quants/experiments.md) (the host writing into a card's video memory) and
[Q752](../../../quants/experiments.md) (stream memory operations). Background:
[card hops](../../research/notes/card_hops_x1.md) and [the DIY interconnect note](../../research/notes/diy_card_interconnect.md).

## The problem, for a reader new to this rig

- **The board:** nine P106-090 cards (GP106, 6 GB, compute 6.1), each on a PCIe 1.0 x1 link. Cards 0–3 sit behind one
  ASMedia ASM1184e switch, cards 5–8 behind a second, card 4 alone on a chipset root port; the host is a two-core
  Celeron 3865U with 4 GB of RAM ([mining_rig.md](../../mining_rig.md)).
- **No card reaches another card's memory.** The switches pass a card-to-card write up to the chipset, which refuses it,
  and the chipset drops traffic between its own ports. CUDA peer-to-peer (also forced), a Vulkan dma-buf share
  ([DRMShare](https://github.com/Cinderella-Man/drmshare)) and NCCL's peer transports all fail here
  ([p2p and Gen2 trials](../../research/notes/p106_p2p_gen2_trials.md)).
- **So every hop goes card → host memory → card.** In a layer split one card works at a time; at its last layer it
  hands the residual (Flash-Next: four streams of 2,560 values a token) to the next card. A decode pass makes eight such
  hops, a four-token verify pass carries four tokens in each, and a prompt micro-batch of 256 tokens carries 256.
- **What the v5 preset does today:** it rounds the residual to Q8_0 at each card boundary (`LLAMA_HOP_CAST=q8_0`,
  10,880 B a token) and sends it through a ring of pinned host slots, in 2 chunks per hop
  (`GGML_CUDA_HOP_STAGED=1`): the sending card copies a chunk into a slot, the receiving card copies it out, ordered by
  events. Measured alone (C140): 126.7 µs for one token's hop, about 26 µs fixed plus 10 ns a byte (213 MB/s up, 189
  MB/s down, both near the PCIe 1.0 lane's packet limit).

## What runs (lanes on the deep lane, one rig and one boot each)

The [deep lane](../../../bench/deep_lane/README.md) loads `llama-server` on the preset's line, sends prompts of exactly
0, 8,192 and 32,768 tokens cut from recorded agent text and generates 256 tokens after each (twice at temperature 0,
once with the preset's sampler), for several settings whose loads alternate: a warm-up, then each setting twice, the
second round in reverse order. Per depth it reports each load's decode step (ms), verify pass and prompt reading speed,
and classes every setting against the control: gain, negligible or loss.

| Lane | Rig | Settings (the first is the control) | Question |
|---|---|---|---|
| `bytes` | 1 | `q8` the preset; `f16` F16 hops (20,480 B a token); `f32` no cast (40,960 B); `drv` Q8_0 through the driver's own staged copy | how a hop's cost grows with its bytes in the running engine: link-bound or not, so what a faster link could give |
| `mailbox` | 2 | `q8` the preset; `mbd` the mailbox for hops up to 64 KiB (decode, verify); `mba` the mailbox for every hop; `mbg` the mailbox with its gate (1 MiB buffers) for hops above 64 KiB: a hop larger than a buffer goes to the staged ring, so the gate takes the 64-token prompt micro-batches (696,320 B) and the 256-token ones (2,785,280 B) stay on the ring, as in `mbd` | whether a kernel-driven hop through mapped host memory, streamed in chunks with a flag each, beats the staged ring |
| `ring` | next free | `q8` the preset (2 chunks); `c4`, `c8` 4 and 8 chunks; `s1m` 1 MiB slots | the staged ring's own settings on the release line |
| `timing` | next free | on the hop-paths build: `q8` the preset, timing off; `q8t` the preset with `GGML_CUDA_HOP_TIMING=1`; `f32t` F32 hops with timing; `mbdt` the decode mailbox with timing | each hop's time in the engine per path and size class, and whether the host or the card waits (`q8` against `q8t` is the stamps' own cost) |
| `wc` | next free | on the hop-paths build: `q8` the preset; `wcr` the staged ring's slots write-combined (`GGML_CUDA_HOP_WC=1`); `mbd` the decode mailbox; `mbdw` the same with its slots write-combined (`GGML_CUDA_HOP_WC=2`) | whether write-combined host buffers move a hop faster |
| `nccl` | next free | on the hop-paths build linked with NCCL: `q8` the preset; `ncd` NCCL for hops up to 64 KiB (`GGML_CUDA_HOP_NCCL=1 GGML_CUDA_HOP_NCCL_MAX_KB=64`); `nca` NCCL for every hop; `mbd` the decode mailbox | whether NCCL's shared host memory transport moves a hop faster than the staged ring or the mailbox |
| `mbset` | 2 (2026-11-30) | `mbd` the decode mailbox at its defaults (8 chunks a hop, polls at most 4 µs apart); `k4`, `k16` 4 and 16 chunks a hop (`GGML_CUDA_HOP_MAILBOX_CHUNKS`); `p1`, `p16` polls at most 1 and 16 µs apart (`GGML_CUDA_HOP_MAILBOX_POLL_US`); every arm on the preset with its ring in 4 chunks | the mailbox's own settings on the release line |
| `mbthr` | 2 (2026-11-30) | `mbd` the decode mailbox at its defaults (256 threads a kernel); `t128`, `t512` 128 and 512 threads a kernel (`GGML_CUDA_HOP_MAILBOX_THREADS`); every arm on the preset with its ring in 4 chunks | the mailbox's threads a kernel on the release line |

The mailbox (`GGML_CUDA_HOP_MAILBOX`, Q682) puts one kernel on each card: the sender streams the bytes into a ring of
pinned host memory mapped into both cards and sets a sequence flag after each chunk; the receiver polls the flag and
reads each chunk as it lands, so the second leg starts after the first chunk instead of after the whole hop, and no host
thread or event sits between the cards. This is what NCCL's shared-memory transport does, minus its low-latency
protocol, which doubles the bytes on the wire.

## Standalone checks ([bench/hop_paths](../../../bench/hop_paths/README.md))

- `vram_write`: can the host write a hop's bytes into the receiving card's video memory (its BAR1 window) faster than
  the card reads them from pinned host memory? This is the one number behind sharing data through video memory by way of
  the host (the second leg as posted writes instead of the card's reads), against today's second leg.
- `memops_check`: do stream memory operations (`cuStreamWriteValue32` / `cuStreamWaitValue32` on a mapped host word)
  run on a P106 under driver 580, and how fast does their signal cross from one card's stream to another's against an
  event?

## The new switches (fork branch `pascal-p106-v5-hop-paths`)

- `GGML_CUDA_HOP_TIMING=1` times each hop between two cards inside the running engine: a one-thread kernel on the
  sending card stamps that card's `%globaltimer` just before the hop, another on the receiving card just after the hop is
  ordered there, and the host notes when it enqueued the hop; each card's clock is related to the host's by a short
  calibration on first use and every 5 seconds. The summary per boundary, size class and path is logged when the server
  stops; `GGML_CUDA_HOP_TIMING_FILE` writes every hop as CSV (`%p` in the name becomes the process id). It uses no CUDA
  timing events, which change the token on these cards.
- `GGML_CUDA_HOP_WC` allocates the hop buffers write-combined: bit 0 the staged ring's slots, bit 1 the mailbox's slots
  and gate buffers. The host never reads them.
- `GGML_CUDA_HOP_NCCL` (1: pairs without peer access, 2: every pair) hands each hop to NCCL as one group, an `ncclSend` on the sending card's stream and an `ncclRecv` on the receiving card's, so NCCL picks its transport (on this board its shared host memory transport); `GGML_CUDA_HOP_NCCL_MAX_KB` leaves larger hops to the other paths. It needs a build with NCCL: `scripts/build_llamacpp_docker.sh` takes `NCCL_ROOT`, and NCCL 2.32.6 built with `make -j8 src.build NVCC_GENCODE="-gencode=arch=compute_61,code=sm_61 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_61,code=compute_61"` links statically, so the rig needs no NCCL install (the RTX 30 code is for checks on a build machine: with only compute 6.1 code NCCL's setup fails on an RTX 3090, `cudaArch 860 dynamic smem 82240 exceeds device/fn maxSharedMem 53088`, and the hops fall back to the other paths). On a build machine's two RTX 3090s `test-hop-mailbox` passes with every hop through NCCL (160 hops, "via SHM/direct") and with `GGML_CUDA_HOP_NCCL_MAX_KB=64` (120 hops through NCCL, the prompt-sized ones on the other paths).
- **Tensor split with NCCL runs Flash-Next only with its fused GDN steps off.** On the build machine's three RTX 3090s `llama-bench -sm tensor` aborted with the defaults and ran with `LLAMA_GDN_FUSE=0 GGML_CUDA_GDN_FUSE=0` (registry Q877); `run/tensor_bench.sh` measures it on the rig.
- **The owner's tensor-parallel changes** ([llama.cpp-drmshare](https://github.com/Cinderella-Man/llama.cpp-drmshare): `GGML_CUDA_ALLREDUCE=split`, `GGML_CUDA_NCCL_BF16_MIN_NE`, `GGML_META_ASYNC_AR`, `qwen35`'s `LLAMA_TP_CHUNKS`) are ported to fork branch `pascal-p106-v5-tp-drmshare` (`41d48f303`, four clean cherry-picks; registry Q1948). On the build machine's three RTX 3090s (wikitext-2, 8 chunks of 512, Flash-Next Pascal Q2 GGUF (`pmix-q2-fast`), fused GDN steps off) perplexity is 2.4386 ± 0.11222 in layer split and 2.4466 ± 0.11244 in tensor split, the same 2.4466 with `GGML_CUDA_NCCL_BF16_MIN_NE=0`, `GGML_META_ASYNC_AR=1` and `GGML_CUDA_ALLREDUCE=split` (at 512-token batches the all-reduces are BF16 already, Flash-Next is not chunked, and with three cards `split` is NCCL alone).
- Both are off by default. The build (`926fea4d4`, `TESTS=1`) adds no compiler warning, and on a build machine's two
  cards the fork's `test-hop-mailbox` passes every ring setting plain, with `GGML_CUDA_HOP_WC=3` and with timing on (the
  cards' clocks related to the host's to within 2.3 and 3.0 µs, 160 hops timed, none without both stamps).

## Results

### The mailbox lane (rig 2, 13:55–15:08)

**For decoding the mailbox is a small gain; for prompts, moving the hops with GPU kernels through host memory is a
clear loss.** Every value is one load; build `eee615cdb`, the v5 preset, stock clocks.

- **Decode step on the repeated request (pass 2), ms:** the mailbox for hops up to 64 KiB (`mbd`) 98.24 and 98.32 at
  depth 0 against the preset's 98.53 and 98.62 (−0.30 ms, gain), 108.26 and 108.49 at 8,192 against 108.89 and 108.78
  (−0.45 ms, gain), 114.15 and 114.25 at 32,768 against 114.27 and 114.38 (−0.12 ms, gain). That is 0.1–0.4 % of a
  step: hops are a small part of a decode step.
- **Prompt reading, tok/s:** the mailbox for every hop (`mba`), which moves the 256-token micro-batches (2,785,280 B a
  hop) through the ring of mapped host memory, read 8,192 tokens at 184.9 and 185.5 against the preset's 218.4 and
  213.2 (−14.2 %, loss) and the 24,836 new tokens at depth 32,768 at 158.0 and 155.6 against 187.5 and 185.2 (−15.9 %,
  loss). `mbd` and `mbg`, whose large hops stay on the staged ring, were within the spread (−1.7 % and −1.9 % at 8,192,
  −0.9 % and −1.0 % at 32,768, negligible). For prompt-sized hops the staged ring, which moves them with the cards' copy
  engines, is the faster path.
- **Generation over all depths:** every arm within the spread (`mbd` +0.3 %, `mba` −0.4 %, `mbg` −0.3 %, negligible).
  `mbg` had one slow request at 8,192 (`mbgb`, 120.80 ms a step on pass 1 against 111.69), and `mba` one at 32,768
  (`mbaa`, 126.94 against 118.58).
- **Health:** nine loads, none stopped by the RAM watchdog; draft acceptance identical in every arm at every depth (the
  hops copy the same bytes).

### The mailbox's settings (rig 2, 2026-11-30, 13:57–15:26)

**The mailbox's defaults stay (8 chunks a hop, polls at most 4 µs apart): no setting tried was faster beyond the
spread at more than one depth, and 16 chunks a hop were slower.** Lane `mbset` (registry Q1945): every arm is the
mailbox for hops up to 64 KiB, the control (`mbd`) at its defaults and each other arm with one setting changed, on top
of the v5 preset with its staged ring in 4 chunks (`GGML_CUDA_HOP_CHUNKS=4`, at this repository's commit `848f43be`).
Every value is one load; build `eee615cdb`, stock clocks, eleven loads (a warm-up, then each arm twice, the second
round in reverse order).

- **Decode step on the repeated request (pass 2), ms:** 4 chunks a hop (`k4`, `GGML_CUDA_HOP_MAILBOX_CHUNKS=4`)
  98.33 and 98.38 at depth 0 against the defaults' 98.36 and 98.64 (−0.15, negligible), 108.46 and 108.39 at 8,192
  against 108.57 and 108.80 (−0.26, gain), 115.47 and 114.40 at 32,768 against 114.32 and 114.43 (+0.56, negligible:
  `k4a` was slow there). 16 chunks a hop (`k16`) 98.68 and 98.63 (+0.15, negligible), 108.87 and 108.96 (+0.23,
  loss), 114.74 and 114.65 (+0.32, loss). Polls at most 1 µs apart (`p1`, `GGML_CUDA_HOP_MAILBOX_POLL_US=1`) 98.42
  and 98.32 (−0.13, negligible), 108.81 and 108.61 (+0.02, negligible), 114.57 and 114.52 (+0.17, loss). At most
  16 µs apart (`p16`) 98.42 and 98.50 (−0.05), 108.71 and 108.78 (+0.06), 114.79 and 114.41 (+0.22), all negligible.
- **Decode step on the first request at each depth (pass 1), ms:** the defaults 103.09 and 103.13, 111.99 and 111.88,
  118.67 and 118.53. `k4` 103.17 and 102.95, 112.01 and 111.56, 118.71 and 122.93 (`k4b` slow), negligible at each
  depth; `k16` 103.54 and 103.42 (+0.37, loss), 111.85 and 111.91 (negligible), 118.69 and 118.86 (+0.18, loss);
  `p1` 103.37 and 103.07, 111.97 and 111.57, 118.17 and 118.60, negligible at each depth; `p16` 103.31 and 103.25
  (+0.17, loss), 111.42 and 111.70 (−0.37, gain), 118.52 and 118.40 (negligible).
- **Prompt reading, tok/s:** 8,192 tokens at 214.6 and 217.3 with the defaults; `k4` 215.0 and 216.0 (−0.2 %), `k16`
  212.7 and 214.1 (−1.2 %), `p1` 214.0 and 217.4 (−0.1 %), `p16` 216.7 and 214.6 (−0.1 %). The 24,836 new tokens at
  depth 32,768 at 187.0 and 184.2 with the defaults; `k4` 183.3 and 186.7 (−0.3 %), `k16` 187.2 and 183.8 (−0.1 %),
  `p1` 187.9 and 184.4 (+0.3 %), `p16` 184.4 and 187.4 (+0.2 %). All negligible: these hops (2,785,280 B in the
  256-token micro-batches) go through the staged ring in every arm. The 64-token prompt at depth 0, one micro-batch
  (696,320 B a hop, through the staged ring too), read at 51.4 and 52.2 with the defaults; `k4` 51.8 and 51.0 (−0.8 %,
  negligible), `k16` 50.3 and 51.1 (−2.1 %), `p1` 50.2 and 50.7 (−2.7 %), `p16` 50.3 and 50.7 (−2.5 %), losses by
  the spread rule on a read that takes 1.25 s at 51.4 tok/s.
- **Generation over all depths, tok/s:** the defaults 26.11 and 26.10; `k4` 26.07 and 25.97 (−0.3 %, negligible),
  `k16` 26.05 and 26.05 (−0.2 %, loss), `p1` 26.10 and 26.12 (+0.0 %, negligible), `p16` 26.10 and 26.11 (+0.0 %,
  negligible).
- **Slow requests, in every arm the control included:** the sampler request at 32,768 took 128.3 ms a step in
  `mbda`, 129.2 in `k4b`, 128.6 in `k16a` and 127.3 in `p1a`, against 118.4 in `mbdb`, 118.9 in `k4a`, 118.9 in
  `k16b`, 118.7 in `p1b`, 118.4 in `p16a` and 118.4 in `p16b`; `p16b`'s sampler request at 8,192 took 125.8 against
  114.5 in `p16a`.
- **Classes against the defaults:** `k4` negligible (a gain at 8,192 only), `k16` loss, `p1` negligible (one loss,
  +0.17 ms at 32,768 on pass 2, where pass 1 was within the spread), `p16` negligible. A one-token hop is 1,360 B a
  chunk at the default 8 chunks, 2,720 B at 4 and 680 B at 16; the poll pause between 1 and 16 µs moves no decode
  step on the repeated request by more than 0.22 ms. The threads of each kernel (128 and 512, default 256) are
  [the next section](#the-mailboxs-threads-rig-2-2026-11-30-15341629).
- **Health:** eleven loads, all valid, none stopped by the RAM watchdog; draft acceptance identical and the greedy
  replies the same in every arm at every depth; no graph reallocation.

### The mailbox's threads (rig 2, 2026-11-30, 15:34–16:29)

**The mailbox keeps 256 threads a kernel: 128 and 512 threads read as the default does at every depth, within the
spread between loads.** Lane `mbthr` (registry Q1945, its second run): every arm is the mailbox for hops up to 64 KiB
with 8 chunks a hop and polls at most 4 µs apart, the control (`mbd`) at its default 256 threads a kernel and the two
other arms at 128 and 512 (`GGML_CUDA_HOP_MAILBOX_THREADS`), on top of the v5 preset with its staged ring in 4 chunks
(`GGML_CUDA_HOP_CHUNKS=4`, at this repository's commit `f5ada918`). Every value is one load; build `eee615cdb`, stock
clocks, seven loads (a warm-up, then each arm twice, the second round in reverse order). Each server's start line lists
the threads variable as set in its arm.

- **Decode step on the repeated request (pass 2), ms:** the defaults 98.43 and 98.40 at depth 0, 108.64 and 108.43 at
  8,192, 114.43 and 114.54 at 32,768. 128 threads (`t128`) 98.37 and 98.48 (+0.01), 108.66 and 108.41 (−0.00),
  114.62 and 114.24 (−0.05), negligible at each depth. 512 threads (`t512`) 98.38 and 98.40 (−0.03, negligible),
  108.54 and 108.34 (−0.10, negligible), 114.31 and 114.42 (−0.12, gain: the larger spread is 0.11).
- **Decode step on the first request at each depth (pass 1), ms:** the defaults 101.91 and 103.23, 120.27 and 111.61
  (`mbda` slow), 119.08 and 118.53. `t128` 103.55 and 103.21, 111.61 and 111.93, 118.39 and 118.62; `t512` 103.36
  and 103.29, 111.79 and 112.12, 120.14 and 118.41 (`t512a` slow); negligible at each depth, with the control's two
  loads 1.33 and 8.67 ms apart at 0 and 8,192.
- **Prompt reading, tok/s:** 8,192 tokens at 214.9 and 213.2 with the defaults; `t128` 212.1 and 214.4 (−0.4 %),
  `t512` 215.2 and 214.6 (+0.4 %). The 24,836 new tokens at depth 32,768 at 187.3 and 184.7; `t128` 184.0 and 183.0
  (−1.3 %), `t512` 184.1 and 184.9 (−0.8 %). The 64-token prompt at depth 0 at 53.2 and 50.8; `t128` 50.3 and 52.4
  (−1.3 %), `t512` 50.5 and 51.9 (−1.6 %). All negligible: the hops of a prompt's micro-batches of 64 and 256 tokens
  (696,320 and 2,785,280 B) are larger than 64 KiB and go through the staged ring in every arm.
- **Generation over all depths, tok/s:** the defaults 25.88 and 26.12 (`mbda`'s slow requests); `t128` 26.10 and
  26.11 (+0.4 %), `t512` 26.05 and 26.11 (+0.3 %), both negligible.
- **Slow requests, in every arm the control included:** `mbda`'s first request at 8,192 took 120.27 ms a step against
  111.61 in `mbdb`, and its sampler request at depth 0 110.3 against 101.2 in `mbdb`; `t512a`'s sampler request at
  32,768 took 129.2 against 118.4 in `t512b`.
- **Classes against the defaults:** `t128` negligible; `t512` negligible (a gain at 32,768 on the repeated request
  only). Each side of a hop is one block: at 8 chunks a one-token hop is 85 copies of 16 B a chunk, one pass at any of
  the three thread counts, and a four-token verify hop 340 a chunk, three passes at 128 threads, two at 256 and one at
  512; neither moved a decode step beyond the spread. With the chunks and the poll pause above, the mailbox's settings
  are decided: 8 chunks, 4 µs and 256 threads.
- **Health:** seven loads, all valid, none stopped by the RAM watchdog; the greedy replies the same and the draft
  acceptance identical in every arm at every depth; no graph reallocation.

### The bytes lane (rig 1, 13:55–15:20)

**With the preset's Q8_0 hops, the hops are about 2.5 % of a decode step and a few percent of prompt time; the link's
bandwidth is not what limits this rig.** Every value is one load; build `eee615cdb`, the v5 preset, stock clocks. F16 and
F32 hops round the residual differently from Q8_0, so their replies (and their tokens per second) differ; the step
time on the repeated request is the comparable measure.

- **Decode step on the repeated request (pass 2), ms:** F16 hops (twice the preset's bytes) 101.14 and 101.19 at depth
  0 against the preset's 98.71 and 98.79 (+2.41), 111.32 and 111.47 at 8,192 against 108.88 and 109.03 (+2.44), 116.55
  and 116.74 at 32,768 against 114.50 and 114.51 (+2.14). A four-token verify pass sends 8 hops of 43,520 B in Q8_0
  and of 81,920 B in F16, so the extra 307,200 B cost about 7.9 ns a byte, close to C140's bench (7.6 ns a byte for the
  staged hop in 2 chunks): the preset's own hop bytes take an est. 2.6–2.8 ms of a 99–115 ms step.
- **F32 hops** (four times the bytes, no cast) cost more than linear: 112.24 and 112.20 at depth 0 (+13.47 ms), 122.26
  and 122.19 at 8,192 (+13.27), 128.26 and 128.46 at 32,768 (+13.85), about 14 ns a byte.
- **The driver's own staged peer copy** (`drv`, Q8_0) is slower than the preset's ring for decoding: 99.56 and 99.83
  at depth 0 (+0.94 ms), 109.50 and 109.61 at 8,192 (+0.60), 115.62 and 115.30 at 32,768 (+0.95).
- **Prompt reading, tok/s:** F16 hops 214.0 and 214.6 at 8,192 against 215.9 and 216.7 (−0.9 %), 183.3 and 182.4 for
  the 24,836 new tokens at 32,768 against 188.3 and 187.8 (−2.8 %): doubling the hop bytes costs 1–3 % of prompt speed.
  F32 hops cost much more (177.8 and 177.7, −17.8 %; 164.1 and 163.4, −12.9 %). The driver's copy was +0.9 % at 8,192
  (217.4 and 219.0, gain) and −1.3 % at 32,768 (186.3 and 184.9, loss).
- **What this bounds:** a faster link (Gen2, est. twice the bytes per second) would save about half of the preset's
  hop bytes, est. 1.3–1.4 ms a decode step (about 1.2 %) and est. 0.5–1.5 % of prompt time.
- **Health:** nine loads, none stopped by the RAM watchdog.

### The ring lane (rig 1, 15:25–16:50)

**Four chunks a hop instead of two save 0.30, 0.29 and 0.22 ms of a decode step at the three depths; larger slots
change nothing; over whole requests every arm is within the spread.** Every value is one load; build `eee615cdb`, the v5 preset, stock
clocks.

- **Decode step on the repeated request (pass 2), ms:** four chunks (`c4`) 98.58 and 98.43 at depth 0 against the
  preset's 98.87 and 98.74 (−0.30, gain), 108.65 and 108.67 at 8,192 against 108.93 and 108.97 (−0.29, gain), 114.29
  and 114.53 at 32,768 against 114.68 and 114.58 (−0.22, negligible). Eight chunks (`c8`) 98.61 and 98.51 (−0.25,
  gain), 108.68 and 108.86 (−0.18, negligible), 114.24 and 114.40 (−0.31, gain). Slots of 1 MiB (`s1m`) 98.74 and
  98.82 (−0.03), 108.96 and 109.18 (+0.12), 114.43 and 114.61 (−0.11), all negligible. C140's bench predicted about
  −0.3 ms a verify pass for four chunks (8 hops × 41 µs); the lane measured that.
- **Prompt reading, tok/s:** `c4` 217.2 and 219.3 at 8,192 against 217.1 and 220.6 (−0.3 %, negligible) and 185.1 and
  184.6 for the 24,836 new tokens at 32,768 against 187.6 and 186.3 (−1.1 %, loss); `c8` 215.2 and 207.1 (−3.5 %,
  negligible: one slow load) and 188.4 and 188.0 (+0.7 %, negligible); `s1m` 216.7 and 216.9 (−0.9 %) and 185.5 and
  185.8 (−0.7 %), negligible. Larger slots do not make prompt hops faster.
- **Generation over all depths:** `c4` +0.8 %, `c8` −1.0 %, `s1m` +0.3 %, all negligible. `c8` had slow requests
  (`c8b` at depth 0 on pass 1, 109.96 ms a step against 103.11 for `c8a`; `c8a` at 8,192 on pass 1, 127.22 against
  113.80; `c8b`'s sampler request at 8,192, 160.5 ms a step against 114.6), so eight chunks are not the safer choice.
- **What it means:** four chunks are the one ring setting that gained, on decode only, by about the 0.3 ms its hop
  bench predicted, and they cost 1.1 % of prompt speed at depth 32,768. The agent check decides it (Q1943).
- **Health:** nine loads, none stopped by the RAM watchdog; draft acceptance identical in every arm at every depth.

### Tensor split (rig 1, 16:50–16:57)

**Flash-Next does not fit nine 6 GB cards in tensor split: every card needs its own copy of 1,883 MiB of weights on
top of its share.** Build `41d48f303` (fork branch `pascal-p106-v5-tp-drmshare`, linked with NCCL 2.32.6),
`llama-bench` with `-ngl 99 -fa 1 -lm dio -ts 6/6/6/6/5/6/5/6/3`, the fused GDN steps off, no preset switches.

- **Layer split** (`-sm layer`, the control): prompts of 512 tokens at 75.90 tok/s and of 2,048 tokens at 151.98,
  generation of 32 tokens at 14.70 (each the mean of 3 repetitions; standard deviation 1.16, 1.69 and 0.03; table in
  [tensor/layer.md](tensor/layer.md)). These are `llama-bench` diagnostics without the preset, not the rig's speed.
- **Tensor split, every arm** (all-reduce through NCCL, in BF16, and the Meta backend's own exchange): stopped while
  loading, `cudaMalloc` of 6,144.35 MiB on card 1 out of memory (the card has 6,068 MiB).
- **Why:** llama.cpp's tensor split cuts the weights it has a rule for across the cards and copies every other weight
  whole onto each card ([run/tp_sizes.py](run/tp_sizes.py) sums the file's tensors by that rule;
  [tensor/tp_sizes.txt](tensor/tp_sizes.txt)). For this file 34,107.2 MiB are cut (the experts 32,400.0 MiB) and
  1,883.3 MiB are copied: the hyper-connection matrices (`hc_attn_up`, `hc_attn_down`, `hc_ffn_up`, `hc_ffn_down`,
  300.0 MiB each over 48 layers), the token embedding 260.5 MiB, the expert routers 240.0, the shared experts 101.4,
  the sparse-attention indexer's projections 37.5 and smaller tensors. With an even ninth of the cut weights a card
  holds 3,789.7 + 1,883.3 = 5,673.0 MiB of weights before any KV cache or compute buffer, with the preset's split card 1
  holds about 6,060. Fitting Flash-Next needs rules that cut the hyper-connection matrices, the shared experts and the
  routers too (Q1949).
- **What it could give once it fits, est.:** a 256-token prompt micro-batch makes 96 all-reduces of 256 × 2,560 values
  (1,310,720 B each in BF16); a ring all-reduce moves about 1.8 times that through each card's link in each direction,
  and the four cards behind each switch share one PCIe 1.0 x1 uplink, so est. ≥ 3.6 s of transfer for 256 tokens
  against the 1.18 s layer split takes for them at depth 8,192: prompts est. lose. Decode passes are small, so latency
  rules there: tensor split gains only if 96 all-reduces plus a ninth of each layer on every card beat a whole layer on
  one card, the two numbers Q996 measures. A model that fits as it is (Qwen3.6-35B-A3B, Q1950) measures it end to end.

### The NCCL lane, second run (rig 2, 19:09–20:23)

**Card hops through NCCL are a loss on this board: every decode step is longer, and the first request after a load is
much slower.** Build `6b71f2ebd`, NCCL 2.32.6 (its shared host memory transport), `NCCL_BUFFSIZE` 1 MiB, 2 channels.
NCCL carried the hops this time: 6,848 a load for `ncd` (hops up to 64 KiB, 281.89 MiB) and 7,936 for `nca` (every hop,
3,037.42 MiB), as each server logged when it stopped.

- **Decode step on the repeated request (pass 2), ms:** `ncd` 100.18 and 99.40 at depth 0 against the preset's 98.77
  and 98.61 (+1.10), 109.10 and 109.26 at 8,192 against 108.68 and 108.56 (+0.56), 115.64 and 115.56 at 32,768
  against 114.46 and 114.39 (+1.18); `nca` +0.70, +0.52, +1.27; all a loss. NCCL's send and receive cost more than the
  staged ring for the same 43,520-byte hop, as `sendrecv_perf` said (517.96 µs at 32 KiB for a pair, both ways at once).
- **The first request after a load:** pass 1 at depth 0 took 144.80 and 142.34 ms a step for `ncd` and 144.69 and
  138.54 for `nca` against 103.38 and 103.17, with NCCL running this time; so generation over all depths reads −7.9 %
  and −7.1 % (loss). NCCL makes its connections when a pair first talks, which the first requests pay (est.; not
  measured apart).
- **Prompt reading, tok/s:** at 8,192, `ncd` 203.1 and 192.2 against 218.2 and 215.4 (−8.8 %, loss), `nca` 203.2 and
  206.5 (−5.5 %, loss); at 32,768 `ncd` +0.2 % (negligible) and `nca` 189.7 and 190.3 against 188.2 and 186.5 (+1.4 %,
  gain). `ncd` leaves the prompt's large hops on the staged ring and still loses at 8,192, so NCCL costs more than its
  hops; its proxy threads share the host's two cores with the server (est.).
- **The mailbox for decode hops** (`mbd`, the comparison arm): +0.30, −0.12 ms at depths 0 and 8,192 (negligible) and
  one slow load at 32,768 (126.09 against 114.21 for the other); in this run it did not gain.
- **Health:** nine loads, none stopped by the RAM watchdog; draft acceptance identical in every arm at every depth.

### The NCCL lane, first run (rig 2, 16:35–17:49)

**This run did not measure NCCL hops: the NCCL path closed while the server started, so every timed hop took the
staged ring.** Build `0c61e0607` with NCCL 2.32.6. NCCL made its communicators for the nine cards at the first hop and
moved 8 hops (0.17 MiB); the summary that came when llama-server freed its first context, during start-up, also
destroyed the communicators, and every later hop fell back to the staged ring. Fixed in `6b71f2ebd` (the communicators
stay, the count is logged at every context freed); the lane runs again on that build.

- **Decode step on the repeated request (pass 2), ms:** with NCCL closed, `ncd` and `nca` ran the preset's ring and
  matched it: `ncd` 99.38 and 98.72 at depth 0 against 98.68 and 98.75 (+0.33), 108.86 and 108.91 at 8,192 against
  109.71 and 109.29 (−0.61), 114.57 and 114.56 at 32,768 against 114.41 and 114.63 (+0.05); `nca` +0.03, −0.67,
  −0.11.
- **The first request after a load was slower in both NCCL arms** (pass 1 at depth 0: `ncd` 157.98 and 123.05 ms a
  step, `nca` 119.34 and 119.77, against 103.58 and 103.42), so generation over all depths reads −6.3 % and −4.0 %.
  The cause was not measured; the second run shows whether it stays with NCCL running.
- **The mailbox for decode hops (`mbd`) gained again:** 98.33 and 98.18 at depth 0 (−0.46), 108.94 and 108.53 at
  8,192 (−0.76), 114.10 and 114.23 at 32,768 (−0.35), all three a gain; prompts within the spread (−2.4 %, −0.8 %,
  −0.1 %), generation over all depths −0.2 % (negligible). With the mailbox lane that is two runs on two rigs where
  it gains on decode.
- **Health:** nine loads, none stopped by the RAM watchdog; draft acceptance identical in every arm at every depth.

### NCCL's all-reduce and send/receive (rig 2, 17:49–17:56, no model loaded)

**One NCCL all-reduce across the nine cards takes 293.48 µs at 4 KiB and 24.8 ms at 1 MiB: tensor split through
NCCL would spend est. 70 ms of a decode pass and est. 3 s of each 256-token prompt micro-batch in all-reduces.**
NVIDIA's nccl-tests (`826b3e6`, [run/allreduce.sh](run/allreduce.sh)) against NCCL 2.32.6 for compute 6.1, every
transport "SHM/direct" (through host memory), 10 warm-up and 50 timed iterations, no wrong values in any arm. Each value
is one run, out-of-place time; the table also has the in-place time ([allreduce/allreduce.md](allreduce/allreduce.md),
[allreduce/allreduce.csv](allreduce/allreduce.csv)).

- **All-reduce over the nine cards, BF16, µs:** 293.48 at 4,096 B, 409.87 at 8,192, 606.11 at 16,384, 1,093.91 at
  32,768, 24,775.40 at 1,048,576, 96,899.60 at 4,194,304 (43 MB/s of payload). F32 takes the same time for the same
  bytes (294.72 at 4,096, 23,911.80 at 1 MiB): the link, not the sum, sets it. Launched as a CUDA graph it saves 8.72 µs
  at 4,096 B (284.76) and 21.14 at 8,192 (388.73); NCCL's default buffers instead of 1 MiB change nothing
  below 256 KiB and are slower at 256 and 512 KiB (6,951.78 against 6,277.66).
- **Over the four cards behind one switch:** 178.61 µs at 4,096 B, 21,456.90 at 1 MiB: fewer ring steps, the same
  shared uplink.
- **Send and receive between two cards** (`sendrecv_perf`, both directions at once), µs at 4,096 / 16,384 / 32,768 B:
  cards 0 and 1 inside one switch 197.73 / 360.82 / 617.53, cards 3 and 4 (a switch to the chipset card) 142.34 /
  293.93 / 517.96, cards 0 and 5 across the switches 144.07 / 297.52 / 518.48. Two cards behind one switch are the
  slowest pair: both directions cross the same uplink.
- **What it prices, est.:** a four-token verify pass makes 96 all-reduces of 20,480 B (about 728 µs each between the
  measured 16 and 32 KiB): about 70 ms, against the 98.7 ms the whole layer-split step takes at depth 0. Tensor split
  would have to do a ninth of each layer on every card in the remaining 29 ms to break even, before the kernels lose
  efficiency at a ninth of the rows (Q996's S). A 256-token micro-batch makes 96 all-reduces of 1,310,720 B, about
  30.8 ms each: about 3.0 s against layer split's 1.18 s for those tokens. Through NCCL, tensor split would read prompts
  about 2.5 times slower and at best tie on decode; a GPU-driven all-reduce that is several times faster at these sizes
  (Q996's star through pinned host memory, est. 70–130 µs) is what could change that, and Q1949 waits on it.

### The timing lane, second run (rig 1, 17:00–18:25)

**A hop's time can be compared between settings, boundary by boundary, but not read as an absolute: the cards' clocks,
related to the host's by the switch's calibration, disagree by up to milliseconds, the same way in every load.** Build
`c38235f98`; every hop of a four-token verify pass timed, 844 per boundary per load
([timing2/hops_by_boundary.md](timing2/hops_by_boundary.md), made by [run/hop_timing_table.py](run/hop_timing_table.py)
from the gzipped CSVs in [timing2/](timing2/)).

- **The stamps' own cost, decode step on the repeated request, ms:** `q8t` 99.17 and 99.12 at depth 0 against the
  preset's 98.73 and 98.79 (+0.38), 109.12 and 109.40 at 8,192 against 108.86 and 108.96 (+0.35), 114.89 and 115.03
  at 32,768 against 114.59 and 114.59 (+0.37); the first run measured +0.46, +0.55 and +0.55.
- **The clocks:** the medians of hops into and out of card 4 (the card on the chipset root port) are −1,493.1 and
  +3,097.9 µs in one load and −1,426.5 and +3,027.9 in the other, and 1→2 is −67.5 and −87.7: a destination cannot start
  before its source has finished, so these carry clock errors of milliseconds, although the last calibrations reported half
  round trips of 7,975, 6,766, 6,768, 6,693, 5,620, 3,227, 6,703, 6,643 and 6,790 ns for cards 0 to 8. The errors repeat from load to load (every boundary's median within 70 µs between
  the two loads of an arm), so they cancel in a comparison of two arms at the same boundary. The cause is not found;
  absolute per-hop times need it fixed (Q1951).
- **F32 against Q8_0 hops, per boundary:** a four-token F32 hop (163,840 B) takes 958, 1,055, 1,082, 924, 1,129, 1,003,
  958 and 1,019 µs longer than the Q8_0 hop (43,520 B) at boundaries 0→1 to 7→8 (first loads of each arm),
  8,127.5 µs a pass for 8 × 120,320 more bytes: 8.4 ns a byte, about the same at every boundary, card 4's included.
  The bytes lane's step slope was 7.9 ns a byte.
- **The mailbox against the staged ring, per boundary** (hops up to 64 KiB, first loads): 13.9, 24.9, 8.5, 25.1, 42.3,
  14.1, 20.5 and 16.5 µs shorter, 165.8 µs a verify pass in all; the mailbox lane measured 0.30, 0.45 and 0.12 ms
  less a decode step and the NCCL lane's `mbd` 0.46, 0.76 and 0.35, so most of the
  mailbox's gain is not in the hop itself (est.: less host work per hop).
- **Health:** nine loads, none stopped by the RAM watchdog; draft acceptance identical in every arm at every depth.

### The write-combined lane (rig 2, 17:56–19:09)

**Write-combined host memory for the hop buffers changes nothing measurable; the mailbox for decode hops gained a
third time.** Build `926fea4d4`. The switch's own log line is at info level, which the server's log leaves out; each
load's setting is in `loads.tsv` (`GGML_CUDA_HOP_WC=1` for `wcr`, `=2` for `mbdw`), and the switch was checked on a
build machine (18 buffers write-combined).

- **Decode step on the repeated request (pass 2), ms:** the ring's slots write-combined (`wcr`) 98.71 and 98.62 at
  depth 0 against the preset's 98.58 and 99.55 (−0.40), 108.73 and 108.72 at 8,192 against 108.88 and 108.65 (−0.05),
  115.48 and 114.40 at 32,768 against 114.43 and 114.39 (+0.53), all negligible. The mailbox's slots write-combined
  (`mbdw`) 98.31 and 98.26, 108.32 and 108.44, 114.77 and 114.46, against the plain mailbox's (`mbd`) 98.21 and 98.21,
  108.46 and 108.51, 114.18 and 114.28: the same within the spread.
- **The mailbox for hops up to 64 KiB against the preset:** −0.86 ms at depth 0 (negligible: the control's two loads
  were 0.96 apart), −0.28 at 8,192 and −0.18 at 32,768 (gain, gain). Three lanes on two rigs now show it gaining on
  decode.
- **Prompt reading and generation:** every arm within the spread (`wcr` −0.3 % at 8,192 and −0.8 % at 32,768, `mbdw`
  +0.7 % and −1.1 %; generation over all depths −0.8 %, +0.2 % and +0.2 %).
- **Health:** nine loads, none stopped by the RAM watchdog; draft acceptance identical in every arm at every depth.

### The coding-agent check of four chunks a hop (rig 1, 18:26–20:12)

**Four chunks a hop are a gain on the agent check and went into Flash-Next's v5 preset** (its eighth change,
[release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env)). `bench/agent_check/preset_agent.sh`,
arms `pre c4 pre2 c42` (`GGML_CUDA_HOP_CHUNKS=4` added to the preset in `c4` and `c42`), alternated on one rig, engine
(`eee615cdb`) and boot; 12 tasks a
run, 12/12 in all four ([agent-c4/](agent-c4/): `agent.tsv`, `classes.tsv` from `bench/agent_check/class_arms.py`, the
report's tables).

- **A task at equal work:** 1.42 and 1.43 minutes against the preset's 1.44 and 1.44 (−1.0 %, gain).
- **Generation:** 29.38 and 29.29 tok/s against 28.66 and 28.81 (+2.1 %, gain).
- **Prompt reading:** 156.6 and 156.5 tok/s against 159.8 and 157.7 (−1.4 %, loss), as the ring lane's −1.1 % at
  depth 32,768 said.
- **First token:** median 3.14 and 3.18 s against 2.37 and 3.27, p90 8.91 and 8.35 against 8.85 and 8.40, a task's
  first turn 4.90 and 4.95 against 4.98 and 4.96 (all negligible).
- **The minutes for all tasks** (22.1 and 23.8 against 17.3 and 20.0) follow what each run generated (38,000 and
  40,815 J of card energy a task against 29,991 and 34,497: longer replies at temperature 1), which equal work holds
  fixed; the cards' joules a task at equal work were 29,437 and 29,428 against 29,814 and 29,762 (−1.2 %).

### The coding-agent check of the mailbox for decode hops (rig 1, 2026-11-30, 13:56–15:46)

**On the agent check the mailbox for hops up to 64 KiB is negligible against the v5 preset:** every speed measure is
within the spread of the preset's two runs. It stays behind its switch, off by default. `bench/agent_check/preset_agent.sh`,
arms `pre mbd pre2 mbd2` (`GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64` added to the preset in `mbd` and
`mbd2`), alternated on one rig, engine (`eee615cdb`) and boot. The preset is
[release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env) at commit `6513e440`, which includes
four chunks a hop (`GGML_CUDA_HOP_CHUNKS=4`, the section above). 12 tasks a run; files in [agent-mbd/](agent-mbd/).

- **Tasks passed:** `pre` 11/12, `mbd` 12/12, `pre2` 12/12, `mbd2` 12/12. In `pre`, `bugfix-javascript-complex-numbers`
  ran to the task's time limit (34 turns, 12.0 minutes; 5 turns and 0.9, 0.7 and 0.7 minutes in `mbd`, `pre2` and
  `mbd2`). One more task, `bugfix-python-scale-generator`, took 11.4 minutes in `pre` against 1.9, 1.9 and 3.0, on
  one long reply.
- **A task at equal work:** 2.77 and 2.83 minutes against the preset's 2.95 and 2.81 (−2.8 %, negligible: the preset's
  spread is 0.14). The work held fixed is `pre`'s, which includes those two long tasks, so these minutes are about
  twice the four-chunk check's.
- **Generation:** 29.33 and 28.83 tok/s against 27.34 and 29.08 (+3.1 %, negligible against a spread of 1.74).
- **Prompt reading:** 156.6 and 151.9 tok/s against 150.6 and 149.5 (+2.8 %, negligible against the mailbox runs'
  spread of 4.7). Prompt-sized hops stay on the staged ring in this setting, as in the mailbox lane.
- **First token:** median 2.46 and 2.80 s against 2.36 and 3.21, p90 8.92 and 8.34 against 8.72 and 8.31, a task's
  first turn 4.92 and 4.95 against 5.28 and 4.98 (all negligible). The longest wait was 19.55 and 19.46 s against
  20.20 and 19.84 (−0.52 s). By the rule that is a gain, since both spreads are smaller (0.09 and 0.36).
- **The cards' joules a task at equal work:** 57,285 and 58,536 against 60,390 and 58,226 (−2.4 %, negligible). The
  minutes for all tasks (19.4 and 15.1 against 35.4 and 16.9) follow what each run generated.
- **The same class with other work held fixed** (diagnostics, the same runs):
  - with `pre2`, the preset's run without a long task, as the reference: a task at equal work 1.38 and 1.41 minutes
    against 1.47 and 1.40 (−2.8 %, negligible; `agent_ref_pre2.tsv`, `classes_ref_pre2.tsv`);
  - with the timed-out task left out of every run: 2.07 and 2.09 minutes against 2.13 and 2.09 (−1.4 %), generation
    29.29 and 28.87 tok/s against 28.16 and 29.03 (+1.7 %), prompts 152.3 and 152.7 against 155.4 and 150.5 (−0.3 %),
    all negligible (`agent_skip_runaway.tsv`, `classes_skip_runaway.tsv`).
- **Health:** four loads, none stopped by the RAM watchdog. The lowest MemAvailable was 335 and 252 MiB with the
  mailbox against 315 and 277 for the preset. Swap use rose to 833 MiB in `pre` and 442 in `mbd`, and stayed at 8 in
  `pre2` and 9 in `mbd2`. Graph reallocations: 0 in
  every run. Malformed tool calls: 0 of 268. The report's go/no-go (`gonogo.md`) says NO-GO on memory, as for four
  chunks, and on the proxy rows, because the timed-out task's last request has no reply. The build logs no count of
  the hops the mailbox carried; each `mbd` server's start-up list of switches shows both mailbox variables read.

The tables, from the repository's root, with `OUT` the check's collected `agent/` folder:

```bash
python3 -I bench/agent_check/agent_tables.py $OUT pre pre mbd pre2 mbd2
python3 -I bench/agent_check/class_arms.py $OUT/agent.tsv mbd=mbd,mbd2 pre=pre,pre2 > classes.tsv
OUT_TAG=_ref_pre2 python3 -I bench/agent_check/agent_tables.py $OUT pre2 pre mbd pre2 mbd2
SKIP_TASKS=bugfix-javascript-complex-numbers OUT_TAG=_skip_runaway \
  python3 -I bench/agent_check/agent_tables.py $OUT pre pre mbd pre2 mbd2
python3 -I bench/agent_check/class_arms.py $OUT/agent_ref_pre2.tsv mbd=mbd,mbd2 pre=pre,pre2 > classes_ref_pre2.tsv
python3 -I bench/agent_check/class_arms.py $OUT/agent_skip_runaway.tsv mbd=mbd,mbd2 pre=pre,pre2 > classes_skip_runaway.tsv
```

### Tensor split on Qwen3.6-35B-A3B (rig 1, 20:21–20:57)

**On a model that fits, tensor split is much slower than layer split on this rig: prompts 2.6 and 7.1 times slower,
generation 35 % slower through NCCL, and worse without it.** Qwen3.6-35B-A3B Q4_K_M (19.01 GiB, a copy
of the owner's file, no download), build `41d48f303` with NCCL 2.32.6, `run/tensor_bench.sh` with
`TS=1/1/1/1/1/1/1/1/1` and `ARMS="layer tensor tensorbf tensor0 tensorac"`; `llama-bench` defaults, the fused GDN
steps off; each value the mean of 3 repetitions ([tensor_qwen36/](tensor_qwen36/)).

| Arm | Prompt 512 tok/s | Prompt 2,048 tok/s | Generation 32 tok/s |
|---|---:|---:|---:|
| layer split | 280.73 | 759.01 | 28.22 |
| tensor split, all-reduce through NCCL | 109.93 | 107.66 | 18.30 |
| the same in BF16 (`GGML_CUDA_NCCL_BF16_MIN_NE=0`) | 110.10 | 107.58 | 19.37 |
| without NCCL (`GGML_CUDA_ALLREDUCE=none`) | 20.55 | 20.49 | 8.89 |
| NCCL, asynchronous all-reduce and two token chunks (`GGML_META_ASYNC_AR=1 LLAMA_TP_CHUNKS=2`) | 110.00 | 107.51 | 16.68 |

- **Prompts:** tensor split reads 2,048 tokens no faster than 512 (107.66 against 109.93 tok/s): its all-reduces
  through host memory set the pace. Layer split reads 2,048 tokens 2.7 times faster than 512 because its micro-batches
  run on several cards at once.
- **Generation, est.:** 54.6 ms a token in tensor split through NCCL against 35.4 in layer split. Qwen3.6's 40 layers
  make est. 80 all-reduces a token of 4,096 B (2,048 values in BF16), at NCCL's ~295 µs about 24 ms; the other ~31 ms
  is almost all of layer split's 35.4 ms. Splitting each layer over nine cards cut the cards' own work very little:
  small kernels at a ninth of the rows and nine cards' launches from the two-core host (est., not measured apart). With
  the star exchange (about 100 µs at that size, est. 8 ms a token) it would come to about 39 ms, still not faster than
  layer split.
- **The ported switches:** BF16 all-reduces and the asynchronous all-reduce with token chunks change nothing that the
  repetitions separate; they help where the links are fast (the owner's three RTX 3090s), not here.
- **What it means:** on this rig tensor split loses on prompts by design (the shared uplinks) and gains nothing on
  generation until the per-card work scales; the next measure is Q996's S, a layer's kernels at a ninth of their rows
  on one P106, before any engine work for tensor split (Q1949).

### Our own exchange: a star through pinned host memory (rig 2, 20:47–20:49, no model loaded)

**A star all-reduce driven by the cards (each writes its part to host memory, the host sums, each reads the sum back)
is 3.3 times faster than NCCL for one token's data, 1.5 to 1.8 times for a verify pass's, and the same for prompt-sized
data, where the switches' shared uplinks set the time.** [bench/star_allreduce](../../../bench/star_allreduce/README.md),
run by [run/star.sh](run/star.sh); every element of every round checked against its exact sum, no wrong value in any
arm ([star/star.csv](star/star.csv)). Each value is the median of 2,000 rounds (200 above 256 KiB).

- **Nine cards, 5 blocks a card, µs a round:** 107.72 at 5,120 B (p99 119.56), 399.79 at 20,480, 1,684.14 at 81,920,
  6,864.99 at 327,680, 28,136.84 at 1,310,720. NCCL took 295.49 at 4,096 B and 409.22 at 8,192, 611.89 at 16,384 and
  1,107.88 at 32,768, 24,778.60 at 1 MiB. The host's sum is 18.25 µs of the 107.72 at 5,120 B.
- **Blocks a card:** 1 block 124.99 µs at 5,120 B, 4 blocks 114.75, 5 blocks (one per SM) 107.72.
- **Fewer cards:** cards 0-3 behind one switch 105.57 µs at 5,120 B and 26,535.28 at 1,310,720; cards 3 and 4 on two
  separate links 58.06 and 14,062.16. Nine cards take about as long as the four behind one switch: the uplink each
  switch shares sets the time, at every size from 20 KB up.
- **What it prices, est.:** for Flash-Next in tensor split, a four-token verify pass makes 96 all-reduces of 20,480 B,
  96 × 399.79 µs = 38.4 ms (through NCCL about 70 ms), a one-token pass 96 × 107.72 µs = 10.3 ms, a 256-token prompt
  micro-batch 96 × 28.1 ms = 2.7 s against layer split's 1.18 s. Half-size (8-bit) partials would halve the large ones.
  A star cuts the decode exchange by about half; it cannot make prompts in tensor split faster than layer split on
  these uplinks.

### NCCL's latency settings (rig 2, 20:29–20:37, no model loaded)

**None of NCCL's settings makes its all-reduce faster here: its own choice per size already is the fastest, about
290 µs at 4 KiB.** The same nccl-tests build and script (`ARMS="ar9 arLL arLL128 arSimple arTree arTreeLL arMemcpy arCh1
sr34 sr34memcpy"`), each arm one change from the plain run; no wrong values
([allreduce2/allreduce.md](allreduce2/allreduce.md), [allreduce2/allreduce.csv](allreduce2/allreduce.csv)).

- **The plain run again:** 295.49 µs at 4,096 B, 409.22 at 8,192, 611.89 at 16,384, 24,778.60 at 1 MiB (the first
  run: 293.48, 409.87, 606.11, 24,775.40).
- **The protocols:** the low-latency protocol alone (`NCCL_PROTO=LL`) is as fast at 4,096 B (302.44) and slower from
  8,192 on (458.70, 758.72 at 16,384, 46,618.70 at 1 MiB); `Simple` alone is slower at 4,096 (846.33) and the same from
  8,192 on (401.16, 608.30); `LL128` is slower at every size (1,038.41 at 4,096). So NCCL already takes `LL` for the
  smallest messages and `Simple` above.
- **The tree** (`NCCL_ALGO=Tree`, a chain inside one machine) is slower at every size up to 1 MiB (853.18 at 4,096,
  2,292.93 at 16,384), with or without `LL`.
- **Copy engines for the shared memory transport** (`NCCL_SHM_USE_CUDA_MEMCPY=1`): the same as the plain run (290.82,
  605.19, 24,795.40), and for a pair's send and receive the same too (141.57 against 143.12 µs at 4,096). **One
  channel** instead of two: the same (294.82, 602.02, 24,351.50).
- **What it means:** about 290 µs for the smallest all-reduce over nine cards is NCCL's floor on this board, from its
  ring of 16 steps through host memory. Tensor split needs an exchange several times faster than that, which only a
  different design gives (Q996: every card writes its part to pinned host memory, the host sums, every card reads
  the sum back, two legs instead of sixteen).

### The standalone checks (rig 1, 15:12–15:24, no model loaded)

**The host writing into a card's video memory is no faster than the card reading host memory, stream memory
operations signal slower than events, and for prompt-sized hops a kernel-driven copy is the fastest path alone but the
slowest in the engine.** `run/hop_paths.sh`; every value a median.

- **`vram_write`, MB/s at 16 MiB:** the processor writing through the card's BAR1 window (246 MiB of video memory
  host-visible on a P106-090) 178.5 (`cpu_memcpy`) and 178.7 (`cpu_nt`) on card 0, 179.2 and 179.4 on card 4, 178.6 and
  178.8 on card 5, against the card's own copy from pinned host memory (`dma_h2d`) at 189.0, 199.9 and 189.0, and to
  host memory (`dma_d2h`) at 213.4 on all three. At a prompt micro-batch (2,785,280 B) the processor took 15,582.28,
  15,527.13 and 15,583.29 µs against the card's 14,749.18, 13,948.55 and 14,747.23 (5–11 % slower); at a four-token
  verify hop (43,520 B) 245.82, 244.22 and 245.80 against 242.50, 228.23 and 242.54; only at one token's hop (10,880 B)
  is it ahead, 63.07, 62.05 and 62.99 against 69.31, 65.09 and 69.33 (the card's copy start-up). One 4-byte read of the
  window takes 2.39 µs behind a switch and 1.74 µs on the chipset port. Every word read back as written. A host relay into
  the next card's memory (registry Q1941) therefore cannot beat today's second leg, and would hold a host core for the
  whole copy.
- **`memops_check`:** `cuStreamWriteValue32` and `cuStreamWaitValue32` run on a P106-090 under driver 580 (1,000 rounds
  per pair, no timeout; the three legacy attributes read 0), but the signal from one card's stream to another's took
  16.09, 18.44, 22.67 and 13.08 µs (pairs 0→1, 3→4, 3→5, 4→5) against an event's 9.81, 7.52, 9.57 and 9.59 µs (Q752).
- **`megakernel_p106 --hop`, median µs** ([hop_paths/](hop_paths/)), cards 0→1 (one switch); the other three pairs (3→4, 4→5, 3→5) within 8 % of it at every size:

  | Path | 10,880 B | 43,520 B | 696,320 B | 2,785,280 B |
  |---|---:|---:|---:|---:|
  | the driver's peer copy | 142.1 | 479.4 | 6,998.4 | 19,741.9 |
  | the staged ring in 2 chunks (the preset's `GGML_CUDA_HOP_CHUNKS`) | 126.9 | 380.6 | 5,355.4 | 21,318.1 |
  | the staged ring in 4 chunks | 129.5 | 336.3 | 4,554.9 | 18,058.9 |
  | the staged ring in 8 chunks | 148.2 | 340.4 | 4,175.0 | 16,455.1 |
  | the streamed mailbox in 4 chunks | 135.9 | 342.3 | 3,942.5 | 15,262.5 |
  | the streamed mailbox in 8 chunks (its default) | 161.6 | 362.4 | 3,943.2 | 15,263.3 |

  Alone, the mailbox moves a prompt micro-batch fastest (it streams both links at once), but in the engine it made prompt
  reading 14–16 % slower (the mailbox lane): its copies are kernels on the cards' five SMs, competing with the prompt's
  own work, where the staged ring's copies run on the copy engines beside it. For a four-token verify hop, 4 chunks are
  about 43 µs faster than the preset's 2 (the ring lane measures it in the engine). In the engine a hop larger than the
  ring is cut into slot-sized chunks (256 KiB) whatever `GGML_CUDA_HOP_CHUNKS` says.

### The timing lane, first run (rig 2, 15:21–16:35)

**Timing every hop costs about 0.5 ms of a decode step; the first build's per-hop summary covered only the server's start-up.** Build `926fea4d4`.

- **The stamps' own cost, decode step on the repeated request, ms:** the preset with timing on (`q8t`) 99.08 and 99.10 at depth 0 against 98.62 and 98.65 (+0.46), 109.40 and 109.26 at 8,192 against 108.70 and 108.86 (+0.55), 114.83 and 115.43 at 32,768 against 114.43 and 114.74 (+0.55). Prompt reading within the spread. The F32 arm with timing (`f32t`) repeats the bytes lane: +14.44, +14.40 and +15.72 ms.
- **The summary came too early:** it was written when the first CUDA context was freed, and llama-server frees one while it starts, so each load's summary held only its first 8–16 hops (warm-up passes of about 6 ms each) and the first hop into the last card used that card's clock before its calibration. Fixed in `c38235f98`: a summary of everything so far at every context freed, timing going on, every card calibrated before its first timed hop. The lane runs again on that build.

Pending: tensor split on Qwen3.6-35B-A3B (Q1950). Each result is added here with every load's value.

## Files

| File | What |
|---|---|
| [run/hops.sh](run/hops.sh) | the lanes (`LANE=bytes`, `mailbox`, `ring`, `timing`, `wc`, `nccl`, `mbset`, `mbthr`) on top of `bench/deep_lane/remote.sh` |
| [run/hop_paths.sh](run/hop_paths.sh) | the standalone checks (`vram_write`, `memops_check`) and C140's hop bench (`megakernel_p106 --hop`) on an idle rig, ~15 minutes |
| [run/tensor_bench.sh](run/tensor_bench.sh) | tensor split against layer split on the rig with `llama-bench`, the all-reduce through NCCL and without |
| [mailbox/table.md](mailbox/table.md), [mailbox/classes.tsv](mailbox/classes.tsv) | the mailbox lane's tables: every load's generation, step, prompt reading and draft figures by depth, and each arm's class against the preset |
| [bytes/table.md](bytes/table.md), [bytes/classes.tsv](bytes/classes.tsv) | the bytes lane's tables, the same figures |
| [hop_paths/](hop_paths/) | the standalone checks: `vram_<card>.csv` (`vram_write`), `memops_<A>_<B>.txt` (`memops_check`), `hop_<A>_<B>.csv` (`megakernel_p106 --hop`, CSV columns section, mix, stages = bytes, variant, grid, key, value, unit) |
| [ring/table.md](ring/table.md), [ring/classes.tsv](ring/classes.tsv) | the ring lane's tables (chunks and slot size), the same figures |
| [timing/table.md](timing/table.md), [timing/classes.tsv](timing/classes.tsv) | the timing lane's first run (the stamps' cost) |
| [nccl/table.md](nccl/table.md), [nccl/classes.tsv](nccl/classes.tsv) | the NCCL lane's first run (NCCL closed at start-up: the ring in every arm, and the mailbox's decode arm) |
| [run/allreduce.sh](run/allreduce.sh), [run/allreduce_table.py](run/allreduce_table.py) | NCCL's all-reduce and send/receive benches on the nine cards (nccl-tests), and the tables from their output |
| [allreduce/allreduce.md](allreduce/allreduce.md), [allreduce/allreduce.csv](allreduce/allreduce.csv) | their times by message size, per arm |
| [run/hop_timing_table.py](run/hop_timing_table.py) | per-boundary hop medians from `GGML_CUDA_HOP_TIMING_FILE` CSVs |
| [timing2/](timing2/) | the timing lane's second run: `table.md`, `classes.tsv`, `hops_by_boundary.md` and every timed hop (`hoptiming-<arm>-<pid>.csv.gz`: src, dst, bytes, path, host_ns, src_done_ns, dst_go_ns) |
| [wc/table.md](wc/table.md), [wc/classes.tsv](wc/classes.tsv) | the write-combined lane's tables |
| [mbset/table.md](mbset/table.md), [mbset/classes.tsv](mbset/classes.tsv) | the mailbox's settings (2026-11-30), each arm's class against the mailbox at its defaults |
| [mbthr/table.md](mbthr/table.md), [mbthr/classes.tsv](mbthr/classes.tsv) | the mailbox's threads a kernel (2026-11-30), each arm's class against the mailbox at its defaults |
| [agent-c4/](agent-c4/) | the coding-agent check of four chunks a hop: `agent.tsv` (one row a run), `classes.tsv` (each measure's class against the preset), `compare.md`, `gonogo.md`, `report_table.md` |
| [agent-mbd/](agent-mbd/) | the coding-agent check of the mailbox for decode hops (2026-11-30): the same files, plus `agent_ref_pre2.tsv` and `classes_ref_pre2.tsv` (`pre2`'s work held fixed) and `agent_skip_runaway.tsv` and `classes_skip_runaway.tsv` (the task that timed out in `pre` left out of every run) |
| [nccl2/table.md](nccl2/table.md), [nccl2/classes.tsv](nccl2/classes.tsv) | the NCCL lane's second run (NCCL carrying the hops) |
| [allreduce2/allreduce.md](allreduce2/allreduce.md), [allreduce2/allreduce.csv](allreduce2/allreduce.csv) | NCCL's latency settings, each one change from the plain all-reduce |
| [run/star.sh](run/star.sh), [star/star.csv](star/star.csv) | our own star all-reduce through pinned host memory (`bench/star_allreduce`) on the rig, every arm's rounds by size |
| [tensor_qwen36/](tensor_qwen36/) | tensor split against layer split on Qwen3.6-35B-A3B Q4_K_M, `llama-bench` per arm |
| [run/tp_sizes.py](run/tp_sizes.py) | sums a GGUF's tensors by how tensor split places them (cut across the cards or copied onto each), pure Python |
| [tensor/layer.md](tensor/layer.md), [tensor/tp_sizes.txt](tensor/tp_sizes.txt) | the tensor-split run's layer-split control (`llama-bench`) and the file's tensors by placement |

## Commands

From the repository's root, on a machine that runs only ssh and tar (everything timed runs detached on the rig):

```bash
RIG=<rig> LANE=bytes BIN=<llama-server on the rig> MODEL=<first shard on the rig> MODEL_DRAFT=<MTP draft on the rig> \
  TEXT_LOCAL=<recorded agent text, proxy.jsonl.bodies.gz> STEP=dry bash docs/data/2026-11-28_hop_speedup/run/hops.sh
# then STEP=start, STEP=wait, and STEP=collect OUT=<folder>; the same with LANE=mailbox or LANE=ring
python3 -I bench/deep_lane/deep_table.py <OUT> --control q8
# LANE=mbset's and LANE=mbthr's control is their first arm, the mailbox at its defaults
python3 -I bench/deep_lane/deep_table.py <OUT> --control mbd
# tensor split against layer split, llama-bench of a build linked with NCCL (fork pascal-p106-v5-tp-drmshare)
RIG=<rig> BENCH_BIN=<local llama-bench> MODEL=<first shard on the rig> OUT=<folder> \
  bash docs/data/2026-11-28_hop_speedup/run/tensor_bench.sh
# NCCL's all-reduce and send/receive (nccl-tests built with MPI=0 against a static NCCL for compute 6.1), then the tables
RIG=<rig> BIN_DIR=<folder with all_reduce_perf and sendrecv_perf> OUT=<folder> \
  bash docs/data/2026-11-28_hop_speedup/run/allreduce.sh
python3 -I docs/data/2026-11-28_hop_speedup/run/allreduce_table.py <folder>/out
# the model's tensors by tensor-split placement (on any machine with the GGUF shards that hold the weights)
python3 -I docs/data/2026-11-28_hop_speedup/run/tp_sizes.py <shard 1> <shard 2>
```

The build was `pascal-p106-v5-cand-b12674` at `eee615cdb` (the fork [miner-llama](https://github.com/Cinderella-Man/miner-llama)),
built for compute 6.1 with `scripts/build_llamacpp_docker.sh`; the preset was
[release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env) at this repository's commit
`60e20eb6`.

## Provenance and licence

Measured by this project on its own rigs; the tables and scripts are this repository's. The prompts are cut from this
project's own recorded agent sessions (the v3.0 release check), sent as token ids; their text is not reproduced here.
The model is UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, under the makers' licences.
