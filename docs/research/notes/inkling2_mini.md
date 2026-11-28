# Inkling 2 Mini on a P106 mining rig: what runs, and what it would take

Research date: 2026-11-28. Nothing was downloaded or run for this note: the facts come from the maker's model card and
`config.json`, the Hugging Face API (file lists and sizes, read 2026-11-28), the GGUF makers' cards and published
tensor-type lists, and the source of upstream llama.cpp and of Miner Llama's v5 engine. Every speed is an estimate,
marked est., built from numbers measured on the rig. Registry rows: Q1952 to Q1959 in
[quants/experiments.md](../../../quants/experiments.md), section "Rigs and other models".

## Verdict

**Yes, it can run on one rig, with room to spare.** A 4-bit file (Unsloth's UD-Q4_K_XL, 17.63 GB) with a
131,072-token context needs est. 24.1 GiB of the rig's 52.90 GiB, where Swift Qwen3.8-Flash-Next Pascal Q2 GGUF
(`pmix-q2-fast`) leaves 71 and 69 MiB free on its fullest card at the same context (two runs). Before it runs well,
the engine needs two things: upstream's newer attention code (merged into the v5 engine with the next upstream merge),
and one small fix of my own so that each repeated layer keeps its cache on the card that holds its weights. Plain
decoding is est. 19.4 tok/s against Flash-Next's 29.38 tok/s on the coding-agent check, so it would have to win on
quality, on context length or through its own draft model; only the agent check can say which.

## The model

| | Inkling 2 Mini |
|---|---|
| Maker, repository | Thinking Machines Lab, [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), released 2026-11-20 |
| Licence | Apache 2.0, with the maker's [acceptable use policy](https://thinkingmachines.ai/model-acceptable-use-policy/) |
| Lineage | its own architecture and tokenizer (tiktoken, 201,024 tokens of which 200,058 are used); not built on Qwen, which its card compares it with |
| Parameters | 26.4B in total, 3.4B active per token in one pass, 5.4B active counting the three passes (the maker); 26,070,390,272 in the text model's GGUF |
| Layers | 24 layers of weights; the middle 12 (layers 6 to 17) run three times, so a token visits 48 layers |
| Width | hidden size 2,304 |
| Attention | 24 query heads, 8 key/value heads of 128; 20 local layers with a 1,024-token window and 4 global layers (5, 11, 17, 23), so 40 local and 8 global visits a token; no RoPE: a learned relative-position bias (16 dimensions, 1,024 tokens) and log-scaled queries on the global layers; attention sinks |
| Other parts | short causal convolutions (4 taps) on the keys, values and layer outputs, which keep a small running state; the outputs of earlier 6-layer blocks mixed into each layer's input; a rank-64 controller between passes |
| Experts | 128 routed experts, 8 per token, no shared expert, expert width 1,152 |
| Context | 1,048,576 tokens |
| Images | a 23-layer vision encoder; projector files of 0.64 GB (F16 or BF16) |
| Draft model | its own three-layer block drafter (blocks of 8 tokens), 0.64 GB in the maker's release |
| Maker's weights | one 19.53 GB file in NVFP4 (4-bit) and MXFP8 (8-bit), plus the drafter |
| Maker's scores | SWE-bench Verified 79.2 % (bash only) against 77.8 % for Qwen3.8-27B in the same table; Terminal Bench v2.1 71.6 % against 73.0 % |

The maker warns that the model sometimes gets stuck in long reasoning loops, especially while debugging code, and
recommends limits on output tokens and agent turns. On an agent check that shows up as time per task.

## The GGUF files

Sizes from the Hugging Face API. The KL divergence column is Unsloth's own measurement against their UD-Q8_K_XL.

| File | Size | Bits a weight | Unsloth's KLD |
|---|---:|---:|---:|
| Unsloth UD-IQ1_S | 7.764 GB | 2.38 | 0.0911 |
| Unsloth UD-Q2_K_XL | 9.139 GB | 2.80 | 0.0595 |
| Unsloth UD-IQ3_XXS | 11.663 GB | 3.58 | 0.0269 |
| Unsloth UD-Q3_K_XL | 13.632 GB | 4.18 | 0.0174 |
| Unsloth UD-IQ4_XS | 15.734 GB | 4.83 | 0.0109 |
| Unsloth UD-Q4_K_XL | 17.630 GB | 5.41 | 0.0107 |
| bartowski Q4_K_M | 18.658 GB | 5.73 | — |
| Unsloth UD-Q8_K_XL | 22.867 GB | 7.02 | reference |
| bartowski Q6_K | 24.699 GB | 7.58 | — |
| bartowski Q8_0 | 27.820 GB | 8.54 | — |
| bartowski bf16 | 52.227 GB | 16.03 | — |

- **Which layout the engine reads:** Unsloth's files at the top of their repository use Unsloth's own looped layout and
  need Unsloth's builds. The same tensors in upstream llama.cpp's layout are in the repository's `Mainline_Support/`
  folder (named `.gguf_file`, renamed to `.gguf` after download); those need upstream b12611 or later. bartowski's
  files were made with upstream b12600 in upstream's layout.
- **The expert down-projections are 1,152 wide,** which the 256-wide K and IQ types cannot hold, so every file stores
  them in a 32-wide type (Q5_0, Q8_0 or IQ4_NL) whatever its name says (bartowski's card: 31.3 % of the weights).
- **Every GGUF above is a re-quantization of a BF16 copy of the maker's 4-bit weights.** A 4-bit GGUF rounds those
  weights a second time; Q8_0 keeps them almost exactly, which is why the first rig file is a Q8_0 made from the
  maker's own checkpoint (Q1960). Upstream llama.cpp can now also keep the maker's NVFP4 experts as they are
  (`convert_hf_to_gguf.py`'s pass-through, upstream [#33062](https://github.com/ggml-org/llama.cpp/pull/33062),
  b12826); nobody has published such a file yet. It would hold exactly the maker's expert weights at est. 20 GB
  (Q1956).
- **Draft files:** Unsloth's `Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file` (0.504 GB) is the drafter in
  upstream's format.

## Engine support

**Upstream llama.cpp** reads the model as the architecture `inkling2_loop`, from these changes:

| Change | Pull request | First tag |
|---|---|---|
| Inkling 2 (text and vision) | [#32217](https://github.com/ggml-org/llama.cpp/pull/32217) | b12406 |
| Inkling 2 Mini, the looped architecture | [#32694](https://github.com/ggml-org/llama.cpp/pull/32694) | b12600 |
| the loop's cache slots shared after the scale pass (without it the second and third passes lose the NVFP4 expert scales) | [#32704](https://github.com/ggml-org/llama.cpp/pull/32704) | b12611 |
| the vision encoder's clip through `ggml_l2_norm` | [#32940](https://github.com/ggml-org/llama.cpp/pull/32940) | b12696 |
| the DSpark block drafter | [#32218](https://github.com/ggml-org/llama.cpp/pull/32218) | b12720 |
| the attention bias passed as a small table plus indices | [#33053](https://github.com/ggml-org/llama.cpp/pull/33053) | b12757 |
| the DFlash2 drafter | [#33073](https://github.com/ggml-org/llama.cpp/pull/33073) | b12785 |
| CUDA: the short convolution, depth mix, loop controller and L2 clip fused | [#33060](https://github.com/ggml-org/llama.cpp/pull/33060) | b12793 |
| CUDA flash attention with the indexed bias, in the tile and vector kernels | [#33063](https://github.com/ggml-org/llama.cpp/pull/33063) | b12801 |
| NVFP4 pass-through in the converter | [#33062](https://github.com/ggml-org/llama.cpp/pull/33062) | b12826 |
| the log-scaled positions expanded after the embeddings | [#33186](https://github.com/ggml-org/llama.cpp/pull/33186) | b12828 |

Tensor split for this architecture is an open request ([#32751](https://github.com/ggml-org/llama.cpp/pull/32751),
not merged as of b12839).

**Miner Llama's v5 engine** (`pascal-p106-v5`) merged upstream b12674, so it already has the first three rows: it
loads the model today. The candidate merge of b12723 adds the vision fix and the DSpark drafter. On a P106 card the
architecture's random test models pass: in the b12723 candidate's check on rig 1, `test-llama-archs -b CUDA0` gave a
card-against-CPU nmse of 6.23e-10 for `inkling2_loop` and 2.74e-10 for `inkling2`
([data](../../data/2026-11-26_c1118_b12723_p106/README.md)).

**Pascal (compute 6.1) points:**
- **Nothing needs BF16 or FP4 hardware.** The GGUFs hold K, legacy and IQ types plus F32; NVFP4 tensors run through the
  CUDA matrix-vector kernel with `dp4a` and a table, which Pascal has; the projector has an F16 file. The fused kernels
  of #33060 are plain CUDA and come with the merge; whether they build and agree on compute 6.1 is part of the
  merge's check (Q1952).
- **The attention bias at long context, in the v5 engine as it stands.** Without RoPE, the model adds a
  position-dependent bias to every attention score. Until #33053 and #33063 the engine builds it as a full mask of
  heads × cached cells × micro-batch tokens: at 131,072 cells and a micro-batch of 256 that is 3.00 GiB in F32 for one
  tensor, and the graph holds more than one such tensor on each card that runs a global layer. That forces micro-batches
  of 32 tokens (0.38 GiB a tensor) at the context Flash-Next runs, which would make prompts slow. With b12801 or later
  the kernel reads a small table plus indices, and the problem is gone. The fork's own sparse Pascal attention kernel
  must then either read the indexed bias too or hand biased calls to upstream's tile and vector kernels (Q1952).
- **The repeated layers' cache sits on the wrong cards in a layer split.** The looped model turns its 24 layers into 48
  cache slots, one per layer visit, and the engine spreads all 48 slots over the cards by index. The weights of layers 6
  to 17 sit on the cards of slots 6 to 17, but the cache of their second and third passes (slots 24 to 47) lands on
  later cards. Each of those 24 visits then crosses cards: the attention runs where its cache is and the projections
  where their weights are. On one big card nobody notices; on nine cards behind PCIe 1.0 x1 links it adds hops to every
  token, and with the v5 engine's full mask the mask itself would cross (12.0 MiB in F32 a global visit at 131,072
  cells). The fix is to place each slot on the card of the layer it repeats and to balance the split over the 24 layers
  of weights, counting three caches for each repeated layer (Q1953). This comes from reading the code; it is not
  measured.

## Fit on one rig

The rig has nine cards with 6,019 MiB free each before anything loads: 52.90 GiB. Per token the model caches 32 KiB in
its 8 global visits (8 × keys and values of 8 heads × 128 × 2 bytes) in F16, or 17 KiB in Q8_0; the 40 local visits
keep at most 1,024 + 256 cells each (200 MiB at a micro-batch of 256), and the convolution states take 3.66 MiB.
Compute buffers are counted as est. 400 MiB a card (3.52 GiB), which assumes the indexed bias of b12801. Each cell:
total GiB needed / GiB left over, est.

| File | Weights | 131,072 F16 | 262,144 F16 | 524,288 F16 | 1,048,576 F16 | 1,048,576 Q8_0 |
|---|---:|---:|---:|---:|---:|---:|
| Unsloth UD-Q2_K_XL | 8.51 GiB | 16.2 / 36.7 | 20.2 / 32.7 | 28.2 / 24.7 | 44.2 / 8.7 | 29.2 / 23.7 |
| Unsloth UD-Q3_K_XL | 12.70 GiB | 20.4 / 32.5 | 24.4 / 28.5 | 32.4 / 20.5 | 48.4 / 4.5 | 33.4 / 19.5 |
| Unsloth UD-Q4_K_XL | 16.42 GiB | 24.1 / 28.8 | 28.1 / 24.8 | 36.1 / 16.8 | 52.1 / 0.8 | 37.1 / 15.8 |
| bartowski Q4_K_M | 17.38 GiB | 25.1 / 27.8 | 29.1 / 23.8 | 37.1 / 15.8 | does not fit | 38.1 / 14.8 |
| NVFP4 pass-through (est. 20 GB) | 18.63 GiB | 26.3 / 26.6 | 30.3 / 22.6 | 38.3 / 14.6 | does not fit | 39.3 / 13.6 |
| Unsloth UD-Q8_K_XL | 21.30 GiB | 29.0 / 23.9 | 33.0 / 19.9 | 41.0 / 11.9 | does not fit | 42.0 / 10.9 |
| bartowski Q6_K | 23.00 GiB | 30.7 / 22.2 | 34.7 / 18.2 | 42.7 / 10.2 | does not fit | 43.7 / 9.2 |
| bartowski Q8_0 | 25.91 GiB | 33.6 / 19.3 | 37.6 / 15.3 | 45.6 / 7.3 | does not fit | 46.6 / 6.3 |
| bartowski bf16 | 48.64 GiB | does not fit | does not fit | does not fit | does not fit | does not fit |

- **Every file up to Q8_0 fits at 131,072 tokens** with at least 19 GiB to spare, est. Flash-Next's v5 preset at
  131,072 tokens peaked at 5,997 and 5,999 MiB of the output card's 6,068 MiB
  ([data](../../data/2026-11-26_r124_flash_131k_rig2/README.md)).
- **The full 1,048,576 tokens fit with a Q8_0 cache** for every file up to Q8_0, est.; with an F16 cache only up to
  UD-Q3_K_XL. A layer split cannot pack the cards perfectly (one layer's experts are est. 1.08 GB in Q8_0 and 0.69 GB
  in UD-Q4_K_XL), so a margin under 2 GiB is not a fit until a load shows it.
- **Room for fewer cards:** at 131,072 tokens UD-Q4_K_XL needs est. 24.1 GiB, five cards' worth. Fewer cards mean
  fewer hops, or two copies of the model on one rig for two agents (Q1959).
- **The 4 GB host** holds only the token embedding (on the host by default; 0.49 GB in Q8_0, read a row at a time
  through the memory map) and the server. Prompt-cache checkpoints of the local layers' cache are 200 MiB each in F16,
  so they belong on the cards (the Qwen3.6 v5 preset keeps its newest two there), not in host memory.

## Speed, est.

**Decoding.** In a layer split one card works at a time, so a token's time is the sum over its layers. The model below
is calibrated on Qwen3.6-35B-A3B Q4_K_M in layer split on nine P106 cards, measured on rig 1 on 2026-11-28: 28.22 tok/s
generating 32 tokens, 35.4 ms a token ([data](../../data/2026-11-28_hop_speedup/README.md)). Its est. 1.70 GB a token
(about 3.0B active weights at 4.54 bits) takes 9.85 ms at the card's measured 173 GB/s and its eight hops about
1.0 ms, which leaves est. 0.613 ms of fixed cost a layer (launches from the two-core host, small kernels on five SMs).
Inkling 2 Mini reads est. 4.94B weights a token (its 5.4B active less the token embedding, of which only one row is
read), makes 48 layer visits, and with the cache fix of Q1953 about 18 hops (the repeated layers cross their cards three
times), est. 0.15 ms each since the block mix carries more than one stream across a boundary.

| File | Read a token | Reading | Fixed cost of 48 visits | Hops | A token | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Unsloth UD-Q2_K_XL | 1.73 GB | 10.0 ms | 29.4 ms | 2.7 ms | 42.1 ms | 23.7 est. |
| Unsloth UD-Q3_K_XL | 2.58 GB | 14.9 ms | 29.4 ms | 2.7 ms | 47.1 ms | 21.2 est. |
| Unsloth UD-Q4_K_XL | 3.34 GB | 19.3 ms | 29.4 ms | 2.7 ms | 51.4 ms | 19.4 est. |
| NVFP4 pass-through | 3.79 GB | 21.9 ms | 29.4 ms | 2.7 ms | 54.0 ms | 18.5 est. |
| Unsloth UD-Q8_K_XL | 4.33 GB | 25.0 ms | 29.4 ms | 2.7 ms | 57.2 ms | 17.5 est. |
| bartowski Q8_0 | 5.27 GB | 30.5 ms | 29.4 ms | 2.7 ms | 62.6 ms | 16.0 est. |

- **The fixed cost dominates,** so a smaller file buys little: UD-Q2_K_XL against Q8_0 is est. 23.7 against 16.0
  tok/s. Upstream's fused kernels (#33060) cut the visits' kernel count, which is where the time goes.
- **Depth costs:** the 8 global visits read 32 KiB of F16 cache per cached token: est. +6.2 ms a token at 32,768 cached
  tokens and +24.8 ms at 131,072. The local visits add at most est. 1.0 ms.
- **Prompts:** Qwen3.6's layer split read 2,048-token prompts at 759.01 tok/s; scaled by active weights (3.0B to 5.4B),
  Inkling 2 Mini est. 422 tok/s.
- **Speculation:** the numbers above are plain decoding. The model ships its own block drafter (8 tokens a block);
  whether it pays on Pascal, as the MTP draft did for Flash-Next, is Q1957.

## Against Swift Qwen3.8-Flash-Next Pascal Q2 GGUF

| | Swift Qwen3.8-Flash-Next Pascal Q2 GGUF, v5 preset | Inkling 2 Mini, UD-Q4_K_XL |
|---|---|---|
| Model | 125B mixture of experts, about 6B active, plus a 51B n-gram table on the SSD | 26.4B, 5.4B active over 48 layer visits |
| On the cards at 131,072 tokens | all nine to the edge: 71 and 69 MiB left on the fullest card in two runs | est. 24.1 GiB of 52.90 |
| Longest context that fits | 131,072 | est. 524,288 with an F16 cache, 1,048,576 with Q8_0 |
| Quantization | 2-bit experts | 4-bit, Unsloth's KLD 0.0107 against their 8-bit file |
| Coding-agent check | 29.38 and 29.29 tok/s, a task in 1.42 and 1.43 minutes at equal work, 12 of 12 tasks in both runs (2026-11-28, with the MTP draft) | not run; plain decoding est. 19.4 tok/s before any draft |
| Makers' coding score | SWE-bench Verified 82.8 for the full-precision model (harness not stated, [flash_next_variants.md](flash_next_variants.md)) | 79.2 % (bash only) |

The makers' scores use different harnesses, and Flash-Next's 2-bit file loses some of its model's quality while
Inkling 2 Mini at 4 bits keeps nearly all of its own. Which one a coding agent finishes more tasks with, and faster,
only the coding-agent check on the rig can show (Q1955).

## What it would take

1. **The next upstream merge reaches b12828** (Q1952). It brings the indexed attention bias, the fused kernels and every
   Inkling fix listed above; the fork's sparse attention kernel must read the bias or pass biased calls on, and the
   merge's checks cover the Inkling test models on compute 6.1. This is the merge that keeps the engine current anyway.
2. **The looped layers' cache on their own cards** (Q1953): a small change to the layer placement, checked by counting
   the graph's cross-card copies on a build machine with a random `inkling2_loop` model, so no download is needed. It
   would also help upstream's users with more than one GPU.
3. **Our own files from the maker's checkpoint** (Q1960): the maker's 19.53 GB download, a BF16 GGUF as the quality
   reference and a Q8_0 GGUF (est. 27.8 GB) for the rig. Q8_0 costs est. 3.4 tok/s against UD-Q4_K_XL (16.0 against
   19.4) and still fits 524,288 tokens with an F16 cache. First load on a rig (Q1954): 131,072 tokens, then 262,144,
   524,288 and 1,048,576; greedy replies against a build machine's.
4. **The coding-agent check against Flash-Next's v5 preset** (Q1955).
5. **Later:** our own NVFP4 pass-through file, the maker's exact expert weights (Q1956; the maker's 19.53 GB download);
   the block drafter on Pascal (Q1957); two copies on one rig (Q1959). Tensor split stays parked: on Qwen3.6-35B-A3B it
   was 2.6 and 7.1 times slower on prompts and 35 % slower generating than layer split (Q1958).

## Sources

- The maker: [model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and its `config.json`;
  [announcement](https://thinkingmachines.ai/news/inkling-2-mini/); [Hugging Face's
  post](https://huggingface.co/blog/inkling2mini).
- GGUFs: [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (its `Mainline_Support/`
  and `dspark/` READMEs), [bartowski/Inkling-2-Mini-GGUF](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF) (its
  `layouts/` tensor-type lists).
- Engine: upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) at b12839 (`src/models/inkling2.cpp`,
  `src/models/inkling2-loop.cpp`, `src/llama-graph.cpp`, `src/llama-model.cpp`), the pull requests in the table above,
  and Miner Llama's [`pascal-p106-v5`](https://github.com/Cinderella-Man/miner-llama/tree/pascal-p106-v5).
- Rig numbers: [the hop speed-up data](../../data/2026-11-28_hop_speedup/README.md) (Qwen3.6 in layer split, Flash-Next's
  agent check), [Flash-Next at 131,072 tokens](../../data/2026-11-26_r124_flash_131k_rig2/README.md),
  [mining_rig.md](../../mining_rig.md) (bandwidth, free memory).
