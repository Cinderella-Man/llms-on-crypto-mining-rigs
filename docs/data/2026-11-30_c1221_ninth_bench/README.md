# C1221: a kernel bench for Q996's S, one layer's weight products at one card's share of nine (2026-11-30)

Registry [Q996](../../../quants/experiments.md) asks for S: how much faster one layer's weight products run on one
P106 when tensor split hands that card its share of each weight, against the whole layer on one card. Tensor split
gives each of the nine cards a part of every weight matrix and adds the parts up across the cards (an all-reduce)
after each layer. On 2026-11-28 it lost badly on Qwen3.6-35B-A3B
([2026-11-28_hop_speedup](../2026-11-28_hop_speedup/README.md)), and the cards' own work barely got faster. If the
products run several times faster at a card's share while the host-side exchange is the limit, tensor-split engine
work (Q1949) stays open; if not, the track closes.

This folder is part (a)'s tool: the test cases, their shapes and where each came from, the build, and the command for
the rig. The timing itself runs on a rig (row R253) and lands in its own folder.

## What the reading of the split rule already shows

The shapes come from Miner Llama's own tensor-split rule (`llama_meta_device_get_split_state` in
`src/llama-model.cpp`, `pascal-p106-v5` at `2d839da1d`), reproduced by [run/split_shares.py](run/split_shares.py).
Each split weight is cut along its rows (Q, K, V, the GDN projections, the experts' gate and up) or along its inputs
(the attention and GDN outputs, the experts' down), in steps of a *granularity*: a multiple of the quant block of the
tensor that sets it, and of 128. Nine cards then share 512 or 640 expert rows in steps of 256 or 128 rows. Weights the
rule leaves whole (the shared expert, the router, Flash-Next's hyper-connection and indexer matrices) run in full on
every card. The largest share is what one layer waits for:

| Products of one layer | Flash-Next (Swift GSQ-RCO Q2_0) | Qwen3.6-35B-A3B (Q4_K_M) |
|---|---|---|
| Routed experts (gate, up, down) | 5 of 9 cards, 128 of 640 rows each (1/5): Q2_0's 64-value blocks, so 128-row steps | **2 of 9 cards, 256 of 512 rows each (1/2)**: Q4_K's 256-value blocks |
| Full attention (Q, K, V, out) | 2 of 9 cards, half each: 2 KV heads | 2 of 9 cards, half each: 2 KV heads |
| GDN (qkv, gate, alpha, beta, out) | 8 of 9 cards, 1/8 each: 256-row steps from the out projection's 256-value blocks | 9 of 9 cards, at most 1/8 (1,024 of 8,192 qkv rows) |
| Shared expert, router | whole on every card | whole on every card |
| Hyper-connections (4 matrices a layer), QSA indexer | whole on every card | (none) |

A layer's products all rotate together, so in an attention layer the two cards with the expert halves also hold the
two attention halves. What one token's weights weigh per layer, and what the busiest card reads of them
([layer_bytes.tsv](layer_bytes.tsv)):

| Layer | MB a token, whole layer | split dense | routed experts (used) | whole on every card | busiest card | whole / busiest, est. S if time followed bytes |
|---|---|---|---|---|---|---|
| Flash-Next GDN (25) | 73.95 | 26.87 | 13.82 | 33.26 | 39.38 | 1.88 |
| Flash-Next attention (19) | 74.48 | 23.66 | 13.82 | 36.99 | 51.59 | 1.44 |
| Qwen3.6 GDN (0) | 55.39 | 35.79 | 14.16 | 5.45 | 17.00 | 3.26 |
| Qwen3.6 attention (3) | 48.57 | 28.97 | 14.16 | 5.45 | 27.01 | 1.80 |

Flash-Next's whole-on-every-card part is mostly its four BF16 hyper-connection matrices (6.55 MB each a layer) and
its F32 router (5.24 MB): with today's rule, 45 % of a Flash-Next GDN layer's bytes and 50 % of an attention layer's
are read on every card. So even
kernels that ran exactly in proportion to their bytes would give one token an S of 1.88 (GDN layer) and 1.44
(attention layer) on Flash-Next, 3.26 and 1.80 on Qwen3.6 (estimates; the bench measures the real times, launch costs
and all). Row 9e (Q1949)'s cut of the
hyper-connection matrices and shared experts is what would move Flash-Next's ceiling.

Per product (both layers of each model, the rows each card gets before the layer's rotation, which only moves the
pattern to other cards): [shapes.tsv](shapes.tsv). The bench times every share a card gets, so R253's S is the real
busiest card's.

## The cases

`test_ninth` in `tests/test-backend-ops.cpp` on fork branch `pascal-p106-v5-ninth-bench` (`81b809e0b`, one commit on
`pascal-p106-v5` `2d839da1d`, test only). 144 cases ([cases.tsv](cases.tsv), as C++ in [cases.inc](cases.inc)): each
product in full and at each distinct non-zero share, at 1 token (decode), 4 (a three-draft verify) and 256 (the
preset's prompt micro-batch); products of a model's two layers that have the same type and shape share a case
(`cases.tsv` lists the products each case stands for).

- **Layers and types.** Flash-Next: GDN layer 25 and full-attention layer 19 of Swift GSQ-RCO Q2_0, the file the v5
  preset loads (`release/flash-next-v5/settings.env`); its types vary by layer, and these two have its most common
  ones (qkv and gate Q3_K, out IQ4_XS; Q, K Q3_K, V, out Q4_K; shared expert Q2_0/Q3_K/Q2_0 and Q2_0/Q3_K/Q4_0;
  experts Q2_0, as in every layer). Qwen3.6-35B-A3B: GDN layer 0 and attention layer 3 of the Q4_K_M; all its GDN
  layers and all its attention layers have the same types (Q8_0 dense, Q4_K experts, F32 router).
- **`MUL_MAT`** for the dense products (weights `k × m`, activations `k × n`), **`MUL_MAT_ID`** for the routed
  experts (all 512 or 256 experts with each card's rows, 10 or 8 used a token, random ids; gate and up read one
  activation row for every expert, down one row per expert). The weights sit in a weights buffer, as a model's do.
- **The L2 cache kept cold.** A model's pass reads each weight once, but `test-backend-ops perf` runs one op again
  and again; a weight that fits the P106's L2 cache (a ninth often does) would then come from the cache and look
  faster than in the model, and inflate S. So each case runs its op in turns over copies of its weights, as many as
  make the bytes a turn reads 16 MiB in all at least (`perf_copies` in the case's name; at most 512 copies and
  2 GiB). The 512 cap leaves 15 cases with tiny weights (the shared expert's one-row gate `ffn_gate_inp_shexp`, GDN's
  alpha and beta at a card's 2 to 6 rows) cycling 2.23, 4.19, 4.46, 5.24 or 15.73 MB, each more than the P106's
  1.5 MB L2. The copies share the activations, as a layer's products do, and each `MUL_MAT_ID` copy has its own
  expert ids. `eval_perf` gained an opt-in hook for this (`perf_max_tensors`, `perf_extra_outs`, `perf_build`); every
  other case runs and counts as before.
- **Off by default.** The cases join the test and perf lists only with `GGML_TEST_NINTH=1`; select them with
  `-o MUL_MAT,MUL_MAT_ID -p '^ninth='` (one model: `-p '^ninth=fn,'` or `'^ninth=q36,'`).

## The build and its check

- **Build** (2026-11-30, a single V100 32 GB machine without Docker, natively: [run/build_native.sh](run/build_native.sh),
  527 s): `llama.cpp-20261130-81b809e0b-pascal-p106-v5-ninth-bench.tar.gz`, 723,138,004 B, md5
  `85a49f0ea97570cb288656f217da1cad`; `NATIVE=1 TESTS=1 CHECK_TOOLS=0`, web page b12674, CUDA 12.9.86, gcc 13.3.0, CUDA
  architecture 61 as in the rigs' tarballs (sm_61 code plus its compute-6.1 PTX); 0 AVX, GLIBC_2.38.
  `test-backend-ops` 101,697,856 B, md5 `20d70f5ee5dc541b824e3ce5f14f4399`, 0 AVX instructions; it needs only the
  system's libraries, libgomp, the CUDA 12.9 runtime and cuBLAS at the rigs' own `/usr/local/cuda-12.9` and the
  driver, so the rig gets it alone: `c1221-ninth-bench-81b809e0b.tar.gz` (the program and `BUILDINFO.txt`),
  68,067,913 B, md5 `285942ad6ff11ae62310450ee68106c4`.
- **Smoke on the CPU:** two cases in perf mode on the build machine's CPU (a 4-row `MUL_MAT` with 512 copies, an
  expert `MUL_MAT_ID` with 8) ran; their times were not kept.
- **Eval check on the V100** ([run/eval_check.sh](run/eval_check.sh), 2026-11-30 15:15–15:19): the 144 cases on a
  V100 against the CPU, the card running the build's compute-6.1 PTX (the build holds no code for the V100's own
  architecture, so the driver compiles the PTX, and the host takes the P106's kernel tables). **144 of 144 pass in
  both arms:** the fork's default kernels for that card, and the Pascal kernels on any card
  (`GGML_CUDA_MMVQ_PASCAL=2`) with the v5 Flash-Next preset's kernel switches, the 1- and 4-token kernels a P106 takes.
  The expert products take MMQ at every size, as on a P106; the 29 dense quantized products at 256 tokens went to
  cuBLAS on the V100 (a card with FP16 tensor cores gets them from 64 tokens up), where a P106 runs MMQ, so those 29
  were checked through another kernel than the one the rig times. `CUDA_FORCE_PTX_JIT=1` is not used: it also asks
  cuBLAS for PTX that cuBLAS does not ship, and `cublasCreate` then fails.

## The rig run (part a, row R253)

One P106 of a nine-card rig, nothing else running on the rig, the bundle unpacked on the rig's model disk:

```bash
tar xzf c1221-ninth-bench-81b809e0b.tar.gz -C $WORK
BIN=$WORK/c1221-ninth-bench-81b809e0b/bin OUT=$OUT GPU=0 bash run/rig_perf.sh
```

`rig_perf.sh` sets the v5 Flash-Next preset's kernel switches (which kernel takes a 2-8-token product) and
`GGML_CUDA_GRAPHS_FORCE=1`, `GGML_TEST_NINTH=1`, and `GGML_TEST_RAW_QUANT=1` (random bytes for the quantized weights:
quantizing a full expert tensor from floats would take ~3.4 GB of the rig's 4 GB of host memory; the values do not
change the time). Its output, `perf.sql`, goes through `tbo_sql.py` and `s_table.py` into the S tables.

## Where the shapes came from

| Model | Shapes and hyperparameters | Types |
|---|---|---|
| Qwen3.8-Flash-Next | Unsloth's UD-IQ2_XS header (shards 1 and 2), read with [run/gguf_header.py](run/gguf_header.py) (header only; no download: an existing copy): `qwen4exp`, 48 layers, 2,560 wide, 24 query and 2 KV heads of 256, a full-attention layer every 4th, 512 experts with 10 used, experts and shared expert 640 wide, GDN 16 key and 48 value heads of 128, 4 hyper-connection streams of rank 320, a QSA indexer of 4 heads of 128 | Swift GSQ-RCO Q2_0's own, from the `old_type` column of [2026-11-04_pascal_mix/design/pmix-q2-fast/plan.tsv](../2026-11-04_pascal_mix/design/pmix-q2-fast/plan.tsv); the same shapes as the header |
| Qwen3.6-35B-A3B | the Q4_K_M's tensor list [2026-10-24_q149_kquant/qwen36-q4km-tensors.tsv](../2026-10-24_q149_kquant/qwen36-q4km-tensors.tsv) (19.007 GiB, the 19.01 GiB file of the 2026-11-28 tensor-split run), and its header's `qwen35moe.*` keys as a llama.cpp load prints them: 40 layers, 2,048 wide, 16 query and 2 KV heads of 256, attention every 4th layer, 256 experts with 8 used, experts and shared expert 512 wide, GDN 16 key and 32 value heads of 128 | the same list |

## Files

| File | What it is |
|---|---|
| [shapes.tsv](shapes.tsv) | each of the 64 products of the four layers: op, type, `ne0` (K) and `ne1` (rows), experts, how the split cuts it and its granularity, the rows (or K) each of nine cards gets, the cards with work, the largest share |
| [layer_bytes.tsv](layer_bytes.tsv) | the weight bytes one token reads in each of the four layers: whole, by kind, on each card; the bytes ratio (est. S for one token) |
| [cases.tsv](cases.tsv) | the 144 timed cases: model, op, type, `k`, `m`, `n`, experts, used experts, broadcast, the weight tensor's bytes, the products and parts (`full`, `card<rows>`) it stands for |
| [cases.inc](cases.inc) | the same cases as the C++ list in `make_test_cases_ninth()` |
| [run/split_shares.py](run/split_shares.py) | writes the four files above from the layers' tensors and the fork's split rule |
| [run/gguf_header.py](run/gguf_header.py) | a GGUF file's metadata and tensor list from its header, no numpy, Miner Llama's type names |
| [run/build_native.sh](run/build_native.sh) | the build, detached-safe: `scripts/build_llamacpp_docker.sh` with `NATIVE=1 TESTS=1 CHECK_TOOLS=0` |
| [run/eval_check.sh](run/eval_check.sh) | the cases in eval mode against the CPU through the P106's compute-6.1 PTX, two kernel arms |
| [run/rig_perf.sh](run/rig_perf.sh) | part (a) on the rig: the cases timed on one P106 |
| [run/tbo_sql.py](run/tbo_sql.py) | `test-backend-ops --output sql` to TSV (the only output format with `passed` and `time_us`), or a pass count |
| [run/s_table.py](run/s_table.py) | S per product and per layer from the rig's times: the whole layer on one card against the busiest card under the split, mirrored products in full on every card |

## Commands

```bash
# the shapes and the case list (any machine)
python3 -I run/split_shares.py docs/data/2026-11-30_c1221_ninth_bench
# Flash-Next's header
python3 -I run/gguf_header.py $MODELS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf \
    $MODELS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf > fn_header.tsv
# the build (a CUDA 12.9 machine; the fork as remote "fork" of $WORK/src)
SCRIPT=scripts/build_llamacpp_docker.sh WORK=$WORK OUT=$OUT TAG=build1 HF_UI_VERSION=b12674 JOBS=8 \
    bash run/build_native.sh fork/pascal-p106-v5-ninth-bench
# the check on a newer card through the P106's PTX
BIN=$WORK/<unpacked tarball>/bin OUT=$OUT bash run/eval_check.sh
# part (a) on the rig, one P106, nothing else running
BIN=<unpacked bundle>/bin OUT=$OUT GPU=0 bash run/rig_perf.sh
python3 -I run/tbo_sql.py $OUT/perf.sql > perf.tsv
python3 -I run/s_table.py perf.tsv docs/data/2026-11-30_c1221_ninth_bench <output folder>
```

## Licence and provenance

The shapes and types are read from the models' own GGUF headers and tensor lists (Qwen3.8-Flash-Next and
Qwen3.6-35B-A3B under their makers' licences; Swift GSQ-RCO Q2_0 by UkisAI, Unsloth's UD-IQ2_XS); no weights are
used or published. The scripts and the test code are MIT, as the rest of this repository and the fork.
