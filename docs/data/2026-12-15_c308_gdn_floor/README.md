# The delta-net update toward its state floor, and a recurrent layer's gates in one launch (C308, Q868; 2026-12-15)

What this is: the code of registry row Q868 in [quants/experiments.md](../../../quants/experiments.md), the first half
of row 4 of Strata's designs ported into Miner Llama (the top section of the queue), and its checks. Qwen3.8-Flash-Next
has 36 recurrent (Gated DeltaNet) layers. Each keeps a 128 × 128 FP32 state for each of its 48 value heads, 3.15 MB a
layer, which every token reads and writes once: at a P106-090's measured 173 GB/s that is est. 36 µs a layer, against
est. ~60 µs at one token and ~90 µs at four for the update today (the 2026-11-10 release profile's "state and conv"
part, 2.65 and 3.79 ms a pass over the 36 layers, less the conv window). Before the update, each layer computes two
small BF16 products of its normed input (beta and alpha, 2,560 × 48 each) and turns them into the update's gates with
four element-wise operations: five launches a layer.

The change adds two switches, both off by default, on the fork branch `pascal-p106-v5-gdn-floor` (`ba3aada60`, three
commits on C1119's `pascal-p106-v5-rs-replay` at `5a1238905`; the rig build is the second, `c29b65366`, and the third
adds a test case):

- **`GGML_CUDA_GDN_FLOOR`**: the update at head size 128 on a new kernel built to keep the state's memory traffic
  going: each block stages the inputs of up to 8 tokens (and of replayed ones) in shared memory while its state loads
  are in flight, and each warp carries two groups of four state columns that share the reads of k and q.
- **`GGML_CUDA_GDN_AB`**: the beta and alpha products with their gates (sigmoid; add `dt`, softplus, multiply by `a`)
  as one launch instead of five.

Both give the same bits as the nodes they replace. They were built and checked on the quant machine's three RTX 3090s,
running the rig build's compute-6.1 code with the P106's kernel paths forced (the V100 box these checks usually run on
was offline). Nothing here is timed: what they save on a P106 is a rig pair's question.

## Result in plain words

- **The same bits, as designed (`[same]`).** On the v5 preset's file (UkisAI's Swift GSQ-RCO Q2_0) on three cards,
  Flash-Next's greedy replies to two prompts (256 tokens each, the MTP draft verifying up to 4 tokens a pass) are the
  same token ids with either switch, with both, and with neither, with upstream's replay rollback (`LLAMA_RS_REPLAY=1`)
  and without it, and the draft is accepted exactly as often (236 drafted and 176 accepted on the code prompt, 270 and
  164 on the prose prompt, in every arm). Every token's top-5 probabilities are the same in every value with both
  switches as without (256 positions a prompt). `llama-perplexity`'s stored log-probabilities on the agent text are the
  same file byte for byte at 1- and 4-token micro-batches; the KLD of both switches against neither is 0.000000 (the
  largest 0.000036 and 0.000051: the file's own 16-bit rounding). The branch with the switches unset gives the base
  build's replies token for token, and on the CPU all 152 architectures' logits are the base's bit for bit with the
  switches unset and set.
- **144 fewer kernels a decoded token, 180 fewer a 4-token pass.** With both switches, a decoded token runs 2,470
  kernels instead of 2,614 and a 4-token pass 2,450 instead of 2,630 (three cards, `nsys`). The gates block takes the
  place of five launches a layer at one token (two BF16 products, the add, the sigmoid, and softplus and multiply fused
  by the existing unary-mul fusion) and six at four tokens (where that fusion does not apply): 36 layers × 4 and × 5.
  The delta-net update stays one launch a layer, on the new kernel.
- **The kernels give the right answers.** `test-backend-ops` against the CPU: 372 cases of `GATED_DELTA_NET`,
  `GATED_DELTA_NET_STATE_ROWS`, `GATED_DELTA_NET_CACHE_FUSION` and `GDN_AB` pass unset, with the update kernel at 1, 2
  and 4 column groups a warp, with the gates block and with both. The new `GATED_DELTA_NET_SNAP` (the snapshot form
  compared whole, 2 to 17 tokens) passes 18 of 18 in the same arms. With the faults, every case the new code takes fails: 148 + 14 for the update (every plain
  head-128 case; the KDA ones and other head sizes run the default kernel and pass), 16 for the gates block (the two
  9-token cases, above the BF16 kernel's 8, run unfused and pass). In every arm 103 more cases are skipped on CUDA: 99
  snapshot cases whose copy of two or more slots into the cache is a strided view the backend does not take, and 4
  whose q and k strides differ.
- **Memory unchanged.** After the load, 14,466 / 13,712 / 16,868 MiB on the three cards with and without the switches
  (14,348 / 13,604 / 16,768 with `LLAMA_RS_REPLAY=1`, as C1119 measured).
- **Not the four products in one launch.** Only the beta and alpha products (with their gates) are merged; `attn_qkv`
  and `attn_gate` keep their own launches (why: below, The change; registry Q1997).
- **Next is the rig.** What the update kernel saves on a P106 (est. from ~60 µs a layer at one token and ~90 at four
  toward its 36 µs floor) and what the 144 to 180 launches save (est. ~0.3-0.4 ms a pass at ~2.3 µs a CUDA graph node)
  is a rig pair's to measure, registry Q1996: the delta-net kernel's own time by `GGML_CUDA_PROFILE` at 1, 2 and 4
  column groups, then the agent pair.

## The change

- **The update kernel** (`gated_delta_net_floor_cuda`, `ggml/src/ggml-cuda/gated_delta_net.cu`). The default kernel
  (`gated_delta_net_cuda`) gives each warp four columns of a head's state, 8 lanes a column and 16 rows a lane, and
  reads each token's q, k, v, gate and beta from global memory inside the token loop, between its two reductions; with
  384 blocks of 128 threads for Flash-Next's 48 heads, each token adds an L2 round trip to every block's life. The new
  kernel:
  - issues the state loads first, then stages q and k of the head's key head, v of the block's columns, the gates and
    betas of up to 8 tokens (and of up to 8 replayed tokens) in shared memory with coalesced loads, so both sets of
    loads are in flight together; longer micro-batches and replays run in chunks of 8 with a barrier between;
  - gives each warp `GGML_CUDA_GDN_FLOOR_CG` groups of four columns (default 2, so 192 blocks of 32 columns): the
    groups share every k and q value a lane reads, and their reductions run as independent chains;
  - keeps each column's arithmetic: the same 16 rows a lane (r × 8 + lane), the same fused multiply-adds in the same
    order, the same 8-lane butterflies, so outputs, states, rollback snapshots and pending replay rows are the default
    kernel's bit for bit. It takes every form the default kernel takes for plain (not KDA) heads of 128: decode and
    k-token passes, the rollback snapshots (`n_rs_seq`), the state read in place from its cache row (C19), and
    upstream's replay (`LLAMA_RS_REPLAY=1`, C1119), with the pending k, v, gate and beta rows written as before.
  - Registers on compute 6.1 (`cuobjdump`, [cpu/kernel_resources.tsv](cpu/kernel_resources.tsv)): 71 to 79 at one
    column group, 96 to 114 at two, 168 to 220 at four; shared memory 8,768 to 16,512 bytes; no spills.
- **The gates block** (`mul_mat_vec_bf16_pascal_ab`, `ggml/src/ggml-cuda/mmvf-pascal.cu`, and the matcher
  `ggml_cuda_gdn_ab_run` in `ggml-cuda.cu`). In the CUDA backend's graph walk, the eight nodes
  `MUL_MAT ssm_beta, RESHAPE, SIGMOID, MUL_MAT ssm_alpha, RESHAPE, ADD ssm_dt, SOFTPLUS, MUL ssm_a` run as one kernel:
  its first half of blocks computes beta's rows, the second alpha's, each row summed exactly as the fork's BF16 Pascal
  kernel (`mul_mat_vec_bf16_pascal`) sums it at the launch shape it would pick for that product, then the gates are
  formed with the element-wise kernels' own arithmetic (`1 / (1 + expf(-x))`; `x + dt`, `x > 20 ? x : log1pf(expf(x))`,
  `× a`). 1 to 8 tokens, BF16 weights; a shape the BF16 kernel would give to its 32-lane one-token-order kernels
  (`GGML_CUDA_MMVF_PASCAL_EXACT`) runs unfused. Only the sigmoid's and the final product's outputs leave the block,
  which `ggml_can_fuse_subgraph_ext` checks.
- **The graph side.** qwen4exp builds these nodes interleaved with others; with `GGML_CUDA_GDN_AB` set it expands the
  beta and gate tensors at once, so the eight nodes are consecutive: the same nodes and values, only their order.
- **Why not all four input products.** The registry row asked for the four products of the normed input (`attn_qkv`,
  `attn_gate`, `ssm_alpha`, `ssm_beta`) as one launch. In Flash-Next's file `attn_qkv` and `attn_gate` have different
  types in 20 of the 36 recurrent layers, and Q3_K (30 of them) runs on the fork's k-column kernel at one token and its
  own multi-token kernel at 2 to 4, while IQ4_XS, Q4_K and Q2_0 run on two other kernel families: one launch for all
  four needs those kernels' bodies inside one kernel and one input quantization per format. That is registry Q1997;
  the gates block takes the part every layer shares.
- **Test cases** (`tests/test-backend-ops.cpp`): Flash-Next's 16 key and 48 value heads of 128 at 1, 2, 3, 4, 5, 8, 9
  and 17 tokens and one and two sequences; upstream's replay at those heads with 12 pending tokens (chunked) at 1, 4 and
  9 tokens, kept and not kept; the state read in place at 48 heads, 1 to 9 tokens, with 1 and 4 rollback snapshots;
  `GDN_AB` (the eight nodes in qwen4exp's order) at 1 to 9 tokens at 2,560 × 48 and 1,024 × 16. With the fault
  switches (checks only) the update adds 0.01 to every delta, the gates block 1 to every gate.

## Files

| File | What |
|---|---|
| `run/run.sh` | the build and every check, steps `src rig res archs tbo greedy compare probs logits count` |
| `cpu/build_md5.txt` | the rig tarball's md5 and size, and its programs' md5 |
| `cpu/kernel_resources.tsv` | the new kernels' registers, shared memory and local memory (spills), compute 6.1 (`cuobjdump`) |
| `cpu/archs_cpu_logits.tsv` | `test-llama-archs` on the CPU: each architecture's logits against the base build's, switches unset and set |
| `gpu/backend_ops_summary.tsv` | `test-backend-ops` per arm and build: switches, ops, passed, run, failed, skipped on the card |
| `gpu/backend_ops_cases.tsv` | every case's result in every arm (OK, FAIL, not supported) |
| `gpu/greedy_replies.tsv` | Flash-Next's greedy replies: each switch, both, and replay on and off against unset; the base against unset; the top-5 probabilities of both against unset |
| `gpu/greedy_memory.tsv` | each card's memory after the load, per arm |
| `gpu/logits.tsv` | `llama-perplexity`'s logits files compared byte for byte, and the KLD of both switches against neither, at 1- and 4-token micro-batches |
| `gpu/launches.tsv` | kernels per decoded token and per 4-token pass, unset and both (nsys) |
| `gpu/launches_changed_kernels.tsv` | every kernel whose count changes, per token and per pass |
| `run/tables.py` | the GPU tables from `run.sh`'s work folders |

## How it was run

- **Build** (`src`, `rig`): `scripts/build_llamacpp_docker.sh fork/pascal-p106-v5-gdn-floor` with `TESTS=1`, `JOBS=8`,
  `HF_UI_VERSION=b12722`, in a container at `--cpu-shares=256`: the rigs' tarball,
  `llama.cpp-20261215-c29b65366-pascal-p106-v5-gdn-floor.tar.gz`, 1,664,217,388 B, md5
  `d171f802350db665356ab42ea1960c4a`. The base is C1119's rig build of `5a1238905` (md5
  `77c90f813ff91cf4bda2047207ece817`). 0 warnings in the changed files. The branch's third commit (`ba3aada60`) adds
  `GATED_DELTA_NET_SNAP` only; its own build (md5 `69c921b3c62d43dbd710cad0f6d6c513`) ran those cases (`OPS`, `TBO_ARMS`).
- **The cards' settings** for every GPU step: the rig build's compute-6.1 code JIT-compiled for the 3090s, the P106's
  paths forced (`scripts/pascal_forced.sh`: `GGML_CUDA_MMVQ_PASCAL=2`, `GGML_CUDA_MMVF_PASCAL=2`, 5-SM launch shapes,
  cuBLAS in F32 without TF32), and for the model the v5 preset (`release/flash-next-v5/settings.env`) with the card split
  changed to `-ts 1,1,1`. The switched arms set them to `2` (any GPU); the update kernel's default of 2 column groups
  a warp is what a P106 would take.
- **Greedy** (`greedy`, `probs`): `llama-server` with the preset and its MTP draft (three drafts a step, so verify passes
  of up to 4 tokens), two prompts, 256 tokens at temperature 0 and top-k 1, `return_tokens`; each arm with
  `LLAMA_RS_REPLAY` unset and at `1`; then unset and both again with `n_probs` 5.
- **Logits** (`logits`): `llama-perplexity -c 512 --chunks 4 -b 512 -ub 1` (and `-ub 4`), each chunk scored on its
  second half, on the held-out agent text of [2026-10-27_ornith_kld](../2026-10-27_ornith_kld/README.md)
  (`agent-heldout.txt`), writing the `--kl-divergence-base` file unset and with both switches, compared with `cmp`; then
  both switches scored against the unset file.
- **Launches** (`count`): `nsys profile -t cuda --cuda-graph-trace=node` around `llama-bench -p 0 -n 8` and `-n 16`, and
  `-p 4 -n 0 -r 2` and `-r 4`, `--no-warmup`, `-ts 1/1/1 -fa 1`, with the preset's environment; kernels per token are
  (tg 16 less tg 8) / 8, per pass (four passes less two) / 2. Counts only; no time is reported.

```bash
# on the build machine, from a folder holding run.sh, build_llamacpp_docker.sh, pascal_forced.sh and settings.env
export W=<work folder> REPO=<that folder> HEAD_SHA=c29b65366aed46b2a65a7d5eafa5a0892795685f
export CLONE=<a llama.cpp clone with the fork's history> CCACHE_SEED=<a ccache folder> LOCK=<build lock file>
export BASE=<the base's unpacked rig build> JOBS=8 HF_UI_VERSION=b12722
STEPS="src rig res archs" bash run.sh
export GPU_LOCK=<lock directory> GPUS=0,1,2 TS=1,1,1 MODEL=<Swift GSQ-RCO Q2_0, first shard> DRAFT=<its MTP draft>
export PRESET=<release/flash-next-v5/settings.env> MOUNTS="<folders of the model, draft, base and text>"
export NSYS=<nsys> TEXT=<agent-heldout.txt> JIT_SEED=<a PTX JIT cache, optional>
STEPS="tbo greedy logits count" bash run.sh
STEPS=probs bash run.sh
# the snapshot cases, from the third commit's build in another work folder
W=<another folder> HEAD_SHA=ba3aada6021a8ae2dceb69952959e75bc04deff6 OPS=GATED_DELTA_NET_SNAP \
    TBO_ARMS="unset floor floor-cg1 floor-cg4 floor-fault" STEPS="src rig tbo" bash run.sh
python3 -I run/tables.py <W> <the other W> gpu
```

## What a rig check needs

- The tarball above on a rig, `GGML_CUDA_GDN_FLOOR=1` and `GGML_CUDA_GDN_AB=1` against unset on the v5 preset
  (registry Q1996): the decode step at depth 0 with `GGML_CUDA_PROFILE`, for the delta-net kernel's own time (36 a
  token) at `GGML_CUDA_GDN_FLOOR_CG=1`, `2` and `4` against the default kernel, and the gates block against the five or
  six launches it replaces; then the agent pair with both switches at the best column count, two runs each. `1` acts on
  compute 6.1 only.
- Occupancy on a P106 (65,536 registers and 96 KB of shared memory an SM): the update kernel fits 7 blocks an SM at
  one column group (71 registers), 5 at two (96), 3 at four (168), so 896, 640 and 384 threads; the profile decides.
- Not covered by this change: `attn_qkv` and `attn_gate` in the same launch (Q1997), and the conv window with the
  gates block in one launch (Q1998).

## Provenance and licence

The code is the fork's (MIT). The update kernel's design follows Strata v0.2.31's split update kernels
(`gdn_step_split_kernel`, MIT: more blocks a head) and the gates block its `gdn_ab_multi_kernel` (MIT: the a/b
products with their gates), read but not run; each keeps the fork's own arithmetic. The model file is UkisAI's
Swift-1.5 Qwen3.8-Flash-Next GSQ-RCO Q2_0 and its MTP draft (the Qwen Community License 1.0); the agent text is the
project's own. No file was downloaded for this row. The tables summarize the runs' logs.
