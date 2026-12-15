# Strata's layer-split engine on nine stages with its Pascal code (2026-12-15)

Registry: Q466 (the Strata Phase A probe), Q1982-Q1985 in [quants/experiments.md](../../../quants/experiments.md); the
research note is [strata.md](../../research/notes/strata.md). The question: could [Strata](https://github.com/Niko1221/Strata)
replace llama.cpp as Miner Llama's base for nine P106-090 cards, and what would it need? This folder holds what was
checked without a rig, on the quality machine's three RTX 3090s, on the night of 2026-12-14/15. **No speed is
measured here**: the quality machine does not take speed measurements, and an RTX 3090 is not a P106.

Strata v0.2.31 (tag `v0.2.31`, `53f58154d`, 2026-12-13). The model: UkisAI's Swift-1.5 GSQ-RCO Q2_0 of
Qwen3.8-Flash-Next, the file of Miner Llama's v5 Flash-Next preset, in its three shards (the n-gram table in the third).

## How the Pascal code ran on a newer card

Strata has a test switch, `STRATA_EMULATE_CC=61`, that makes every host decision (compute capability, shared memory a
block) answer as a Pascal card would. With a build whose device code is compute_61 (Pascal) code, the engine then runs
exactly the kernels and paths a P106 would get. Two such builds were used: compute_61 PTX compiled by the driver at
load (`61-real;61-virtual`), and compute_61 code compiled ahead of time to sm_86 as well (`-gencode
arch=compute_61,code=sm_86`, so no JIT). Both gave the same tokens.

## Result

- **The layer-split engine builds for Pascal on a CPU without AVX** with Strata's own switches
  (`-DSTRATA_EXPERIMENTAL_SM60=ON`, CUDA 12.9.2, `-DSTRATA_ISA_FLOOR=none`): 195 s, 0 errors, a 98,803,152-byte binary.
- **The all-cards engine (`strata-split-N`) does not build for Pascal**: `moe_mma.cuh(303): error: name must be a
  namespace name` (`using namespace nvcuda`, WMMA); its prompt kernels have tensor-core paths only. It also allows only
  2, 3, 4, 6 or 8 cards (`card_split.hpp`: the 48 value heads must split evenly, and CUDA allows eight peers a card).
- **Our file packs as it is** with Strata's `terminal/tools/iq_pack.py` (3 s; one layer's gate, up and down in different
  shards, handled; 96 router tensors converted F32 → BF16 exactly; the experts stay in the GGUF).
- **Nine stages run after one change** (`run/patch_nine_stages.sh`: `SplitDrive::kMax` 8 → 16 in
  `engine/src/program/generate.cpp`), and give **the same greedy tokens as three stages** in every request, at 16,384
  and at 131,072 tokens of context. A later stage may not share the primary card (the engine refuses it).
- **On the card**, a stage holding six layers needs ~5.3-5.4 GiB at 131,072 tokens before its CUDA context (table
  below); a P106-090 has 6,068 MiB. The head card with a drafter does not fit as split here.
- **On the host**, with Strata's defaults, the engine needs more than a 4 GB rig has: 2,271 MiB of private memory and
  440 MiB pinned with one card and one stage, ~285 MiB more private for each further CUDA context and ~82 MiB more
  pinned for each further stage; est. ~5.6 GiB for nine cards and nine stages. Nine stages were killed by the
  out-of-memory killer in a 3 GiB memory cgroup (three CUDA contexts). Most of the private part is CUDA loading every
  kernel into every context at start, which Strata asks for (`CUDA_MODULE_LOADING=EAGER` unless the caller sets it):
  with `CUDA_MODULE_LOADING=LAZY` a context costs ~17 MiB instead of ~285, every card holds ~260 MiB less, and nine
  stages ran in a 3 GiB and a 2,560 MiB cgroup (peak 2,387 and 2,386 MiB) with the same tokens; est. ~2.7-3.3 GiB
  with nine contexts.
- **It launches 1,576 kernels a decode window** with its Pascal code (three stages, windows of up to four tokens).
- Its hand-off between stages is 12,804 FP32 values a token, 51,216 B (`include/strata/core/verify.hpp:255`,
  `handoff_floats`).

### Runs

Greedy; two requests, 512 and 4,096 prompt tokens cut from one real text at fixed offsets, 128 tokens generated;
windows of up to 4 tokens with Strata's own n-gram drafts; every routed expert held on the cards (`--mmap-experts`,
no copy in RAM); the n-gram table read from the disk (`--ple-io direct`) except in e4.

| Arm | Stages and cards | Context | Result | Host: private / pinned, MiB |
|---|---|---:|---|---|
| e4 | 3 (16, 16, 16 layers), one a card | 16,384 | runs, coherent text; the table locked in RAM by Strata's policy (VmLck 27,466 MiB) | — |
| e4d | 3, one a card | 16,384 | the same tokens | 2,842 / 739 |
| e5 | **9** (6,6,6,5,5,5,5,5,5 layers), 1 + 4 + 4 on three cards | 16,384 | **the same tokens as three stages** | — |
| e5b | 9 | **131,072** | the same tokens | 2,883 / 1,231 |
| e5m | 9, in a 3 GiB cgroup | 16,384 | killed by the OOM killer at the end of loading (anon 2,726,784 kB) | — |
| e5m4 | 9, in a 4 GiB cgroup | 16,384 | runs at the cap; the same tokens | 2,856 / 1,231 |
| e5r | 9, two CPUs, `MALLOC_ARENA_MAX=2`, 4 GiB | 16,384 | the same tokens | 2,863 / 1,231 |
| e5x | 9, as e5r, no JIT (sm_86 code from compute_61) | 16,384 | the same tokens | 2,841 / 1,231 |
| e5y | 9, as e5x, `MALLOC_MMAP_THRESHOLD_=65536` | 16,384 | the same tokens | 2,485 / 1,231 |
| e1 | 1, one card (the experts it cannot hold read from the mapped file) | 16,384 | runs | 2,271 / 440 |
| e2 | 2, one a card | 16,384 | runs | 2,522 / 656 |
| e5s2 | 9, windows of up to 2 tokens | 16,384 | the same tokens | 2,815 / 1,231 |
| e5mtp | 9, with the Swift MTP head as Strata's drafter (below) | 16,384 | **the same tokens as plain greedy**; drafts accepted 73 of 159 and 78 of 147 | 2,824 / 1,231 |
| e5lazy | 9, as e5x with `CUDA_MODULE_LOADING=LAZY CUDA_MODULE_DATA_LOADING=LAZY` | 16,384 | the same tokens; ~260 MiB less on every card | 1,267 / 1,231 |
| e5lazy3, e5lazy2 | as e5lazy in a 3 GiB and a 2,560 MiB cgroup | 16,384 | **run**; the same tokens; cgroup peak 2,387 and 2,386 MiB | 1,265 / 1,231 |
| e1lazy | 1, as e1 with lazy loading | 16,384 | runs | 1,233 / 440 |
| e5pw | 9, the drafter, **two windows in flight** (`--pipeline-windows 2`) | 16,384 | the same tokens; "9 stages overlap across windows" | 2,929 / 1,233 |
| e5pwt | as e5pw with `STRATA_DECODE_TIMING=1` | 16,384 | a guessed window tried on 8 of 55 and 16 of 51 windows, 4 and 7 of them on the path ([pipeline_window_counts.txt](pipeline_window_counts.txt)) | — |

A bare CUDA context costs ~150 MiB of host memory on this driver (`run/ctx_rss.py`: VmRSS 18, 170, 318, 466 MiB for
0 to 3 contexts); a context of the engine costs ~285 MiB (e1, e2, e4d), with its kernels loaded into each.

### The drafter

Strata reads only its own MTP drafter folder (`dense.bin`, `experts.bin`, `draft_vocab.bin`). `run/mtp_swift_rt.py` is
Strata's `terminal/tools/mtp_qwen4_rt.py` (MIT) changed for a Flash-Next MTP head in llama.cpp's layout: the block index
(48), n_embd from the tensor, the hyper-connection down and inject as separate tensors, and projections and experts not
stored as Q8_0 dequantized and written as Q8_0. On the Swift-1.5 MTP head (Q4_K and IQ4_NL experts) it wrote 114,357,248 B
of dense weights (26 tensors), 2,673,868,800 B of experts and a 32,768-token draft vocabulary; the engine loaded it as
"2703 MiB of VRAM (experts 2550, dense 109)". With it, greedy decoding gives the same tokens as without it, in both
requests, on nine stages and with two windows in flight (e5mtp, e5pw). Two windows in flight keep 191 MiB of the first
card and ~100 MiB of each other stage's card for the second verifier and the recurrent-state copies.

### Memory a stage needs on the card (e5, e5b; the engine's own start-up lines)

| Part | Six layers | Five layers |
|---|---:|---:|
| routed experts, all resident | 3.96 GiB (3,072 slots) | 3.30 GiB (2,560 slots) |
| dense weights of its layers | 0.38 GiB | 0.32-0.34 GiB |
| session at 16,384 tokens | 0.06-0.09 GiB | 0.06-0.09 GiB |
| session at 131,072 tokens (FP16 K/V) | 0.32 GiB with one attention layer, 0.59 with two | the same |
| prompt buffers (512-token chunks) | 0.35 GiB | 0.35 GiB |
| verify window buffers (up to 6 tokens) | 0.05 GiB | 0.05 GiB |
| the head stage's session and head at 131,072 | | 0.99 GiB |

Cards used in e5b (three RTX 3090s, so one CUDA context each): 5,952 MiB for the first stage, 20,680 MiB for four
stages of 22 layers, 19,400 MiB for four stages of 20 layers and the head.

### Where the host memory goes (gdb, `run/hostmem_gdb.sh`, `run/gdb_summary.py`)

Readable mappings of 8 MiB or more during the load: the GGUF files (file-backed); pinned buffers of the prompt path
(16 × 20 MiB), the token table in mapped host memory (260 MiB), weight staging (144 MiB pinned, 216 MiB inside the
CUDA driver), CUDA contexts (173 and 100 MiB inside the driver), the n-gram row cache (90 MiB). The rest of the
private memory, ~1.5-2 GiB, is many blocks under 64 KiB from worker threads (glibc arena heaps).

### Kernels a decode window (`run/e6_kernels.sh`, Nsight Systems with graph nodes traced)

Three stages, the Pascal code; a run generating 1 token and a run generating 129 on the same 4,096-token prompt:
60,621 and 246,560 launches; the 118 extra windows (10 drafts accepted) took 185,939, **1,575.8 kernels a window**.
The largest per window: activation quantization (`native_quantize_q8_1_kernel`) 146, BF16 products on the Pascal path
(`bf16_f32_mmvf_kernel<256>`) 115, the hyper-connection kernels (`gr_norm_split`, `gr_down_staged`, `gr_up_multi`)
97, 93 and 92, the Q2_0 matrix-vector kernel 55 ([kernels_per_window.txt](kernels_per_window.txt)).

## Files

| File | What |
|---|---|
| [kernels_per_window.txt](kernels_per_window.txt) | e6: kernel launches a decode window, by kernel |
| [gdb_hostmem_summary.txt](gdb_hostmem_summary.txt) | readable host mappings of 8 MiB or more and pinned allocations of 16 MiB or more during the load, by caller |
| [pipeline_window_counts.txt](pipeline_window_counts.txt) | e5pwt: windows tried, held and rolled back with two windows in flight |
| `run/build_strata_sm61.sh` | builds Strata's engine in `nvidia/cuda:12.9.2-devel-ubuntu24.04` (Pascal, SSE4.2 floor) |
| `run/patch_nine_stages.sh` | the nine-stage change, and the test-only switch for stages sharing a card |
| `run/pack_swift_q2.sh` | Strata's pack of the model with its own `iq_pack.py` |
| `run/mtp_swift_rt.py`, `run/mtp_convert.sh` | the MTP head as Strata's drafter folder |
| `run/run_strata.py`, `run/arm.sh`, `run/arms_night.sh` | the engine through its line protocol; one arm; every arm of the night |
| `run/e6_kernels.sh` | the kernel count under Nsight Systems |
| `run/hostmem_gdb.sh`, `run/gdb_summary.py` | host allocations under gdb, grouped by caller |
| `run/ctx_rss.py` | host memory of bare CUDA contexts |
| `run/detok_runs.py` | the generated text, and whether runs give the same tokens |

Strata is MIT licensed; `run/mtp_swift_rt.py` is a changed copy of one of its tools and keeps that licence.

## Commands

`WORK` is a folder on a fast disk with the Strata tree (`src-0231`, from `git archive v0.2.31 engine terminal
tools/packaging`), the model shards in `models/swift_q2_0/` and the scripts in `run/`; `IDS` is a file of
comma-separated token ids of real text; builds run in `nvidia/cuda:12.9.2-devel-ubuntu24.04`.

```bash
SRC=$WORK/src-0231 B=$WORK/build-sm61 run/build_strata_sm61.sh                     # Pascal + PTX, the SSE4.2 floor
cp -a $WORK/src-0231 $WORK/src-0231-p9 && run/patch_nine_stages.sh $WORK/src-0231-p9   # nine stages
SRC=$WORK/src-0231-p9 B=$WORK/build-sm61-p9 run/build_strata_sm61.sh
SRC=$WORK/src-0231-p9 B=$WORK/build-sm61x86-p9 ARCHS=61-real \
  EXTRA="-DCMAKE_CUDA_FLAGS=-gencode=arch=compute_61,code=sm_86" run/build_strata_sm61.sh   # no JIT on an sm_86 card
SRC=$WORK/src-0231 GGUF=$WORK/models/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  OUT=$WORK/pack-swift-q2_0 run/pack_swift_q2.sh
run/arms_night.sh e5        # and e4, e4d, e5b, e5m, e5m4, e5r, e5x, e5y, e1, e2, ...
run/e6_kernels.sh $WORK/build-sm61x86-p9/strata e6-kernels-3stage
python3 -I run/detok_runs.py $WORK/pack-swift-q2_0/tokenizer/vocab.json $IDS $WORK/runs/e4-3stage-sm61 $WORK/runs/e5-9stage-sm61
```

The scripts set `CUDA_VISIBLE_DEVICES`, `STRATA_EMULATE_CC=61` and, for nine stages on three cards,
`STRATA_SPLIT_REPEAT_DEV=1` (the patch's test-only switch that lets stages share a card; on a rig every stage has its
own card and it stays unset).
