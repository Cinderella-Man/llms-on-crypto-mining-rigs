# Flash-Next's hyper-connection read in two kernels (C21, Q439; 2026-12-15)

What this is: the code of registry row Q439 in [quants/experiments.md](../../../quants/experiments.md), the second of
Strata's designs ported into Miner Llama (the top section of the queue), and its checks. Qwen3.8-Flash-Next keeps four
parallel copies of its residual stream (hyper-connections) instead of layer norms. Before each of a layer's two halves
(the token mixer and the MoE) the model reads them: an RMS norm of each copy, a BF16 product down to 320 values and a
second one back up to 10,240, a sigmoid gate, and the mean of the four copies; after each half it writes them back. In
Miner Llama that is about ten graph nodes a half, 96 halves a token. Strata's engine does the read in two kernels
(`fused_gr`, MIT) and folds the previous half's write into them. This change does the same in the fork's CUDA backend,
behind a switch, `GGML_CUDA_HC_FUSED`, off by default, on the fork branch `pascal-p106-v5-hc-fused` (`d9493e574`, three
commits on `pascal-p106-v5-cand-b12723` at `caf27fdae`). It was built and checked on the quant machine, three RTX 3090s,
running the rig build's compute-6.1 code through the driver with the P106's kernel paths forced (the V100 box these
checks usually run on was offline). Nothing here is timed: what it saves on a P106 is a rig pair's question.

## Result in plain words

- **Fewer kernels, as planned.** On the v5 preset's file (UkisAI's Swift GSQ-RCO Q2_0) on three cards, a decoded
  token runs 2,614 kernels with the switch unset and 2,039 with it on, 575 fewer; a 4-token verify-sized pass 2,630
  and 2,055, also 575 fewer. The read and write took 771 kernels a token (8 for each of the 96
  half-layers, plus 3); fused they take 196: 2 for each half-layer and 4 writes on their own (the two card boundaries,
  layer 1 with its n-gram embedding, and the last layer). Strata's own count is 672 to 192; on nine cards it would be
  est. ~202 here (8 boundaries).
- **The kernels give the right answers.** `test-backend-ops` against the CPU: 39 of 39 cases pass with the switch on, at
  1, 2 and 4 rows a warp in the first kernel, and with it unset. With the fault compiled in, every fused case fails
  (34) and the 7 that do not use the fused read (9 tokens, and the lone write) pass.
- **Nothing changes with the switch unset.** Flash-Next's greedy replies are the base build's token for token, and on
  the CPU all 152 architectures' logits are the base's bit for bit, with the switch unset and set (qwen4exp's node order
  changes with it; its values do not).
- **The sums are in another order: `[order]`.** With the switch on, the greedy replies part at a near-tie: at token 124
  of the code prompt the unfused nodes give the top two tokens 0.4960 and 0.4397, the fused read 0.4415 and 0.4920; at
  token 56 of the prose prompt 0.3656 and 0.3480 against 0.3178 and 0.3289. On the agent text the fused read against
  the unfused (both at 4-token micro-batches) has a mean KLD of 0.006279 ± 0.001301, the same top token 99.118 ± 0.293 %
  and a perplexity ratio of 0.999864 ± 0.004124; changing only the micro-batch size of the unfused nodes (2 tokens
  against 4) moves it more, 0.018354 ± 0.008594 and 98.725 ± 0.351 %. This file is that sensitive to summation order.
- **Next is the rig.** The time it saves on a P106 (est. ~575 launches at ~2.3 µs as CUDA graph nodes, ~1.3 ms a pass,
  plus whatever the two kernels' own time gains or loses against the eight) is a rig pair's to measure, registry Q1988.

## The change

- **Where it hooks in.** A fusion in the CUDA backend's graph walk (`ggml_cuda_try_fuse`), so the graph, the CPU path
  and every other backend stay as they are. It matches, by the nodes' sources rather than their positions, the chain
  qwen4exp builds with the fused DSV4 hyper-connection ops:
  `[SIGMOID, SCALE, DSV4_HC_POST]` (the previous half's write, when it comes right before), `RMS_NORM`, `MUL(w_norm)`,
  the BF16 down product (merged with the four inject rows, or the inject product on its own), `SCALE`, `SILU`, the BF16
  up product and `DSV4_HC_PRE` (the sigmoid gate and the mean). The chain must be 1 to 8 tokens, BF16 weights, four
  streams and a width that is a multiple of 512, and every intermediate result must be read only inside the chain;
  otherwise the nodes run as before.
- **Kernel 1** (`hcf_down`) forms the updated residual R' = R + w·block_out on the fly, stages R'·w_norm in shared
  memory 512 values at a time, once per block for every token, and multiplies it with its rows of the down (and inject)
  matrix; when a stream's tiles are done it has that stream's sum of squares, so it scales the stream's partial products
  by its RMS factor then. It writes only a scratch buffer from the CUDA pool: R', the 324 product rows and the RMS
  factors. A block of 8 warps takes 8, 16 or 32 rows (1, 2 or 4 a warp): 4 on a 5-SM card, 11 blocks.
- **Kernel 2** (`hcf_up`) gives each group of 8 lanes one column of all four streams (four rows of the up matrix), so
  the sigmoid gate and the mean over the streams happen in the group's registers. It reads the scratch and the weights
  only, and writes R' (the write's output), the inject rows and the mixed stream.
- **Why the scratch.** Once nodes are fused, the graph allocator may have put an output of the chain in the memory of an
  input whose last listed reader was inside the chain (the previous half's block output, its inject rows, the old
  residual). Reading graph inputs only in kernel 1 and writing graph outputs only in kernel 2 makes that harmless.
- **A write with no read after it** (a card's last half, the last layer before the output mixer): `[SIGMOID, SCALE,
  DSV4_HC_POST]` as one launch (`hcf_post`).
- **The graph side.** Swift Qwen3.8-Flash-Next's GGUF stores the down and inject matrices separately, and qwen4exp then
  builds the inject product after the gate and mean, behind the block. With `GGML_CUDA_HC_FUSED` set, qwen4exp builds
  it right after the norm and expands each read's mixed stream at once, so the chain's nodes are together: the same
  nodes and values, only their order.
- **Summation order.** The products are summed in another order than the unfused kernels (the RMS factor applied per
  stream after the partial sums, other lane splits), so results differ in the last bits: the fork's `[order]` class.
- **Test cases.** `test-backend-ops` `HC_READ`: the chain as qwen4exp builds it (separate and merged inject matrices,
  with and without the folded write, 1, 2, 3, 4, 5, 8 and 9 tokens at width 2,560 and low rank 320, and 1 and 4 tokens
  at 512 and 64), comparing the mixed stream, the inject rows and R' with the CPU; `HC_WRITE`: the write alone at 1, 4
  and 9 tokens. `GGML_CUDA_HC_FUSED_FAULT=1` (checks only) leaves the last stream out of kernel 1's products, which the
  cases must catch.

## Files

| File | What |
|---|---|
| `run/run.sh` | the build and every check, steps `src rig res archs tbo greedy compare probs kld count` |
| `cpu/build_md5.txt` | the rig tarball's md5 and size, and its programs' md5 |
| `cpu/kernel_resources.tsv` | the new kernels' registers, local memory (spills) and shared memory, compute 6.1 (`cuobjdump`) |
| `cpu/archs_cpu_logits.tsv` | `test-llama-archs` on the CPU: each architecture's logits against the base build's, switch unset and set |
| `gpu/backend_ops_summary.tsv`, `gpu/backend_ops_cases.txt` | `test-backend-ops` `HC_READ` and `HC_WRITE` per arm; each case's line with the switch on and with the fault |
| `gpu/greedy_replies.tsv` | Flash-Next's greedy replies: switch unset against on, base build against unset |
| `gpu/greedy_near_ties.tsv` | at the first difference, the probabilities each arm gave the two tokens and the third |
| `gpu/kld.tsv` | KLD on the agent text against the unfused nodes at 4-token micro-batches |
| `gpu/launches.tsv` | kernels per decoded token and per 4-token pass, unset and on (nsys) |
| `gpu/launches_changed_kernels.tsv` | every kernel whose count changes, per token and per pass |

## How it was run

- **Build** (`src`, `rig`): `scripts/build_llamacpp_docker.sh fork/pascal-p106-v5-hc-fused` with `TESTS=1`, `JOBS=8`,
  `HF_UI_VERSION=b12722` (the candidate's page), in a container at `--cpu-shares=256`: the rigs' tarball,
  `llama.cpp-20261215-d9493e574-pascal-p106-v5-hc-fused.tar.gz`, 1,639,126,594 B, md5
  `a7663a6f81877a2e859a54137766b777`. The base is the candidate's own rig build of `caf27fdae` (md5
  `779a6b2473045c77a643a9871ffbc96f`). 0 warnings in the changed files.
- **The cards' settings** for every GPU step: the rig build's compute-6.1 code JIT-compiled for the 3090s, the P106's
  paths forced (`scripts/pascal_forced.sh`: `GGML_CUDA_MMVQ_PASCAL=2`, `GGML_CUDA_MMVF_PASCAL=2`, 5-SM launch shapes,
  cuBLAS in F32 without TF32), and for the model the v5 preset (`release/flash-next-v5/settings.env`) with the card split
  changed to `-ts 1,1,1`. The fused arms set `GGML_CUDA_HC_FUSED=2` and `GGML_CUDA_HC_FUSED_RW=4` (a P106's choice: the
  3090's 82 SMs would pick 1).
- **Greedy** (`greedy`, `probs`): `llama-server` with the preset and its MTP draft (three drafts a step, so verify passes
  of up to 4 tokens), two prompts, 256 tokens at temperature 0 and top-k 1, `return_tokens`; then both arms again with
  `n_probs` 5.
- **KLD** (`kld`): `llama-perplexity -c 512 --chunks 4 -b 512 -ub 4` (or `-ub 2`), each chunk scored on its second half
  (1,024 tokens), on the held-out agent text of [2026-10-27_ornith_kld](../2026-10-27_ornith_kld/README.md)
  (`agent-heldout.txt`, 4,157,046 B).
- **Launches** (`count`): `nsys profile -t cuda --cuda-graph-trace=node` around `llama-bench -p 0 -n 8` and `-n 16`, and
  `-p 4 -n 0 -r 2` and `-r 4`, `--no-warmup`, `-ts 1/1/1 -fa 1`, with the preset's environment; kernels per token are
  (tg 16 less tg 8) / 8, per pass (four passes less two) / 2, so loading and the first graph capture cancel out. Counts
  only; no time is reported.

```bash
# on the build machine, from a folder holding run.sh, build_llamacpp_docker.sh, pascal_forced.sh and settings.env
export W=<work folder> REPO=<that folder> HEAD_SHA=d9493e5742030ed7cca1c522aaacf6d05bbd072b
export CLONE=<a llama.cpp clone with the fork's history> CCACHE_SEED=<a ccache folder> LOCK=<build lock file>
export BASE=<the base's unpacked rig build> JOBS=8 HF_UI_VERSION=b12722
STEPS="src rig res archs" bash run.sh
export GPU_LOCK=<lock directory> GPUS=0,1,2 TS=1,1,1 MODEL=<Swift GSQ-RCO Q2_0, first shard> DRAFT=<its MTP draft>
export PRESET=<release/flash-next-v5/settings.env> MOUNTS="<folders of the model, draft, base and text>"
export NSYS=<nsys> TEXT=<agent-heldout.txt> JIT_SEED=<a PTX JIT cache, optional>
STEPS="tbo greedy probs kld count" bash run.sh
```

## What a rig check needs

- The tarball above (or a later build of the branch) on a rig, `GGML_CUDA_HC_FUSED=1` against unset on the v5 preset:
  the decode step at depth 0 and the agent pair (Q1988). `1` acts on compute 6.1 only.
- Kernel 1 on 5 SMs: at 4 tokens and 4 rows a warp it takes 127 registers (2 blocks an SM) and 11 blocks for 10 slots,
  so the 11th (the 4 inject rows) runs as a light second wave; the rig's per-kernel profile sets whether 2 rows a warp
  (21 blocks) or another split is better (Q1989).
- Not covered by this change: hyper-connections in 8 bits (the kernels read BF16 only; Q1990 if an 8-bit form ships,
  Q1986) and the output mixer before the head, which qwen4exp builds with plain ops and so stays unfused (Q1991).

## Provenance and licence

The code is the fork's (MIT). Its design follows Strata v0.2.31's `fused_gr` (MIT) and the V100 fork's `hc-fused.cu`
(MIT), read but not run. The model file is UkisAI's Swift-1.5 Qwen3.8-Flash-Next GSQ-RCO Q2_0 and its MTP draft (the
Qwen Community License 1.0); the agent text is the project's own. No file was downloaded for this row. The tables
summarize the runs' logs; the token ids in `gpu/greedy_near_ties.tsv` are the model's vocabulary ids.
