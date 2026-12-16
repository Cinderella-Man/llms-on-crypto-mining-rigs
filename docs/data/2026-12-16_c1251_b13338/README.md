# C1251: upstream b13338 merged into Miner Llama v5

Registry: [Q2003](../../../quants/experiments.md) (C1251). Upstream llama.cpp's release b13338 (`d316259b1`,
2026-12-15, 615 commits after b12723) merged into Miner Llama's cumulative branch `pascal-p106-v5` at `357ead6d8`
([C1250](../2026-12-15_c1250_one_v5/README.md): b12723 and nine fork branches, every switch off), as a merge, not a
rebase, on the candidate branch `pascal-p106-v5-b13338`. The P106 check of the merged engine is R269.

## The merge

53 files conflicted, most of them in the CUDA backend, where upstream's 84 commits since b12723 moved code the fork
had changed:

- the fusions and the graph optimization moved out of `ggml-cuda.cu` into `fusion.cu`, the mat-mul dispatch into
  `mm.cu`;
- `common.cuh` was split into seven headers, `mmq.cuh` into config, tile-loader and dot-product headers;
- weight scales became a map keyed by the weight (`llama_weight_scales`) instead of per-layer tensors;
- the attention kernels took typed Q, mask and sinks with strides in elements, and MUL_MAT and MUL_MAT_ID may write
  BF16 results.

Each resolution is a row of [conflicts.tsv](conflicts.tsv): the file, the number of hunks, what was kept and why. The
rows marked "no conflict" are ports that git merged without a conflict but that no longer compiled or no longer did
what the fork's code meant: a fork call to an API that upstream changed, or fork code inside a block that upstream
moved.

### Upstream defaults kept off

Each of these would change how a release file runs on a P106, and none has run on one yet. The switch turns
upstream's behaviour on; a rig row measures it before any preset takes it.

| Switch | Upstream change | What it changes |
|---|---|---|
| `LLAMA_KV_ROWS=1` | #33007 (upstream: on unless `LLAMA_KV_ROWS_DISABLE`) | attention through row lists: the QSA selection of Flash-Next's sparse layers and a unified cache's sequences |
| `LLAMA_SHARE_COMPUTE_BUFFERS=1` | #34202 (upstream: on unless `=0`) | a draft context's graphs in its target's compute buffers: less card memory, but the fork's drafting may run beside the target's evaluation |
| `GGML_SCHED_FAST_HOST_INPUT=1` | #30685 | host inputs copied asynchronously, then a wait on the split backend's whole stream, behind the fork's evaluations in flight |
| `GGML_CUDA_FA_TILE_QUANT=1` | #31234 | the tile attention kernel reading Q4_0/Q8_0 K/V blocks itself instead of an F16 copy: other attention values for a quantized cache |
| `GGML_CUDA_GDN_PROLOGUE=1` | #33868, #34076 | the delta-net layer's q/k norms and gates fused into its kernel, and the node gathering in front of it; Flash-Next's gates run in the fork's `GGML_CUDA_GDN_AB` block in the v5 preset |
| `GGML_CUDA_SHORT_ROWS=1` | #33187 | soft_max and sum_rows of rows up to 8 values one thread a row, summed in another order (Flash-Next's v5 preset has no rows that short: [R276](../2026-12-16_r276_short_rows_rig1/README.md)) |
| `GGML_CUDA_HC_UP_FUSE=1` | #34052, #34207 | the hyper-connection pre/post weights' MUL, ADD, SIGMOID and SCALE in one kernel, and an HC_PRE that computes them itself |

Upstream's recurrent states read in place from the cache (#30139) stay on, but only with one state group: the move
writes group 0's cells, which the fork's pipelined decoding (several groups) may still need.

### Fixed after the merge

- `src/llama-kv-cache-dsv4.cpp`: upstream's DeepSeek-V4.1 prompt pruning (#33578) decides which tokens a call computes
  in full from the call's first output. A state stored inside a call at a cut (`llama_state_seq_store_at`, C217) then
  lacked raw-window rows that a call ending at the cut keeps, and test-llama-context's `store_at` and `store_at_p`
  failed on the generated DeepSeek-V4.1 model. The pruning now works per segment between a call's cuts, so each
  segment prunes as a call of its own (`cb42101ac`). Both cases pass on the DeepSeek-V4 and V4.1 models, with and
  without `LLAMA_RS_REPLAY=1`.

## CPU checks

Built twice from source in containers (`-DGGML_CUDA=OFF -DGGML_RPC=ON`, shared libraries): the base `357ead6d8` and
the merge `170f47875`, then each check below on both. `run/run.sh` runs them all (`cpu_tests.sh` from `scripts/`).

| Check | Base `357ead6d8` | Merge `170f47875` |
|---|---|---|
| build, every target | no errors | no errors; one new warning, a CMake note from upstream's web UI assets |
| ctest | 84 tests, 83 pass | 87 tests (upstream added three), 83 pass |
| test-llama-archs (plain, write, compare) | 157 pass | 163 pass |
| pipelined decoding: identity, sampled, race, recurrent, streams (generated Qwen3.5 dense and MoE, Qwen3-Next, Flint, Flash-Next models) | all pass | all pass |
| hand-run tests (hop casts, route-once, byte switches, MoE ids, thread safety, context model, eval callback) | all pass | all pass |

The ctest failures on the merge:

- `test-kv-cache-scales` fails on both builds: the test image has no PyTorch.
- `test-jinja-py`: upstream's new case for the `int` filter (#33880) expects `'inf'|int(5)` to give 5. Python's Jinja2
  3.1.2 in the Ubuntu 24.04 image raises `OverflowError` there, so the Python reference fails. The C++ engine's own
  test, `test-jinja`, passes.
- `test-llama-context` and its `LLAMA_RS_REPLAY=1` run: the DeepSeek-V4.1 store cases fixed above.

### Logits per architecture

Upstream's weight-scale map (#28898) no longer creates the optional `.scale` tensors, so the random models that
test-llama-archs generates differ between a b12723-based build and a b13338-based one, and its own compare mode cannot
span the merge. `run/archs_files.sh` instead has every build score the same model files, written by the merge's
generator (`LLAMA_ARCHS_MODEL_DIR`), and compares the logits of one batch and of steps of 1-8 tokens:

| Pair | Compared | Differ |
|---|---|---|
| merge against base `357ead6d8` | 143 | 5: grovemoe (nmse 2.700e-03), llama4 (2.778e-03), qwen2vl (3.475e-08), spark2_5 (4.311e-09), inkling2 (2.172e-10) |
| upstream b13338 against base | 143 | the same 5, with the same values |
| merge against upstream b13338 | 152 | 1: qwen4exp (nmse 2.017e-14); 0 with `LLAMA_KV_ROWS=1` |

So every change against the base comes from upstream itself (llama4: #33758), and the merge with every switch unset
matches upstream b13338 on every architecture except Flash-Next's, where the fork's QSA selection runs instead of
upstream's row lists. Nine model files have no base result: five architectures are new since b12723 (bienenelfe1,
ergo, hy_v4_flash, minicpm5_moe, raon1), the base has no MoE gemma4, and the base build stops on the merge's files for
cohere2, command-r and qwen4exp.

## Card checks

On three RTX 3090s (no speed measurements), the merge's rig tarball (`170f47875`) against the base's, each with the
fork's compute-6.1 paths forced where the check says so:

| Check | Result |
|---|---|
| pipelined decoding on the cards (`bench/pipespec/gpu_pipe_check.sh`: F32, Q8 and the Flash-Next mix, one card and a split; five checks each on five generated models) | all pass on both |
| release files' greedy replies (256 tokens, a coding and a prose request) | Flint Pascal Q8 GGUF and Ornith-1.5-122B Pascal N2P GGUF: the same token ids as the base; Swift Qwen3.8-Flash-Next Pascal Q2 GGUF: parts at token 124 (code) and 56 (prose) |
| test-backend-ops MUL_MAT (P106 kernels forced, also with 2 rows a thread and J=64) | 5857 of 5857 on each arm |
| test-backend-ops FLASH_ATTN_EXT (unset, the Pascal tile kernel forced, every Pascal attention switch) | 4853 of 4853 on each arm |
| test-backend-ops, the other operators | merge 3419 of 3421, base 3068 of 3071: the large CPY F32 to Q4_1/Q5_0/Q5_1/Q8_0 cases fail by errors of 4e-9 to 1.8e-8 against limits of 3e-9 to 1.2e-8, on both builds and other cases each run |
| MUL_MAT_ID and MUL_MAT replayed from the kept CPU record | every recorded case passes on both; recording the merge's new MUL_MAT_ID cases stopped at the first BF16 result with a skipped slot (fixed below) |
| the fork's own switches: delta-net floor and gates block, hyper-connection read, ninth cases, IQ2/IQ1_M products, graph source types, mailbox hops, tensor-split chunks | all pass; each deliberate fault is caught |
| Flash-Next with the fork's own switches (replay, lookahead, delta-net, hyper-connection read) | the same replies as the merge without them, except the fused hyper-connection read (as on the base) |
| test-llama-context on the cards | the DeepSeek-V4.1 store cases (fixed above) |
| looped Inkling model on a 3-card layer split against one card | parts at nmse 2.229e-08 (Inkling 2 Mini's shape) and 1.950e-14 (the fixture); bit for bit with `GGML_CUDA_DISABLE_FUSION=1` |

### Fixed after the card checks

- `ggml/src/ggml-cuda/moe-tail.cu`: upstream's MUL_MAT_ID may write BF16. The fork's zeroing of skipped MoE slots
  wrote F32 only and stopped the test at its first BF16 case with a skipped slot; it now writes zeros of the
  result's element size (`9db04e32e`).

### Flash-Next's replies

The merge's greedy replies part from the base's at token 124 (code) and 56 (prose), on `170f47875` and on `9db04e32e`
alike, with the same text: upstream's short-row kernels (#33187) and fused hyper-connection weights (#34052, #34207),
off behind `GGML_CUDA_SHORT_ROWS` and `GGML_CUDA_HC_UP_FUSE` since `2bb4cc527`, are not the cause. These two tokens
look like near ties: on the base, the fork's own fused hyper-connection read (`GGML_CUDA_HC_FUSED`) flips the very same
ones. Upstream's own Flash-Next changes since b12723 (fused SIGMOID, SCALE and hyper-connection post, #33707; the
PLE convolution, #33380 and #34164; the MTP input, #33702 and #33778) are among the candidates.

### Flash-Next's quality

`run/kld_engines.sh` scores Swift Qwen3.8-Flash-Next Pascal Q2 GGUF with each engine, the base's rig build and the
final tip's, against Swift-1.5's Q8_0 reference logits on agent text: C1237's method
([2026-12-15_c1237_hc8_kld](../2026-12-15_c1237_hc8_kld/README.md)) with the engine as the only difference, the
whole v5 preset as a P106 runs it, 12 stretches of 8,192 tokens each scored on its second half, every arm loaded
twice. The rule, fixed in the script before the run: the merge changes quality in a reading when the mean per-stretch
difference is beyond the repeats' spread and |t| >= 3.

| Reading | KLD, base engine | KLD, merge | Merge minus base, per stretch | t | Verdict |
|---|---|---|---|---|---|
| L, long calls (`-b 4096 -ub 256`) | 0.284769 | 0.282233 | -0.002540 ± 0.002062 | -1.23 | no measurable change |
| S, calls of 1,024 tokens (micro-batches of 64) | 0.287180 | 0.285823 | -0.001360 ± 0.001492 | -0.91 | no measurable change |
| V, four-token calls (a verify pass) | 0.285228 | 0.287113 | +0.001880 ± 0.002613 | 0.72 | no measurable change |

Each repeat read its first load's figures to the last digit (spread 0), every arm read the same reference
perplexity, every log names the hop cast before the eight layers, the taper and the same tensor types, and the three
references the base engine wrote for the movement below read the Q8_0 reference's tokens. The merge's own movement, scored against the base engine's logits on the same stretches: KLD 0.004670 (L), 0.004630 (S)
and 0.006199 (V), the same top token in 98.773, 98.777 and 98.555 % of positions. That is less than the 8-bit
hyper-connections' movement (0.006647 in L), which showed no measurable cost either. Tables in [kld/](kld/):
`kld.tsv` (each arm), `chunks.tsv` (each stretch), `paired.tsv`, `verdict.tsv`, `checks.tsv`, `runs.tsv`
(`run/c1251_kld_table.py`).

### Inkling 2 on a layer split

Upstream fused Inkling 2's short conv, depth mix, loop controller, L2 clip and situ chains (#33060) and its
relative-position bias (#33726) on CUDA. On one card every chain is fused; a layer split cuts some of them, which then
run unfused and round differently, so the looped model's logits depend on the split:

| Model | `LLAMA_LOOP_SLOTS` | Fusions on | `GGML_CUDA_DISABLE_FUSION=1` |
|---|---|---|---|
| looped fixture | 0, 1, 2 | nmse 1.950e-14, 1.714e-14, 1.714e-14 | bit for bit |
| Inkling 2 Mini's shape, looped | 0, 1, 2 | nmse 2.229e-08, 2.132e-08, 2.206e-08 | bit for bit |
| Inkling 2 Mini's shape, plain | 0, 1, 2 | nmse 2.396e-15 each | bit for bit |

The fusions stay on (Inkling 2 has no release file yet); [Q2021](../../../quants/experiments.md) measures them on a rig.
`run/run.sh` now checks the loop slots' placement with the fusions off and records the fused distance beside it.

## The final run, on `9db04e32e`

The same check set on the candidate's tip (rig tarball `llama.cpp-20261216-9db04e32e-pascal-p106-v5-b13338.tar.gz`,
md5 `df24864cde66c3ef53f3b154680533fd`), against the same base:

| Check | Result |
|---|---|
| build | every target, no new warning on the rig build; on the CPU build the one CMake note from upstream's web UI assets |
| ctest | 87 tests, 85 pass: `test-jinja-py` (the image's Jinja2 3.1.2) and `test-kv-cache-scales` (no PyTorch, on the base too) |
| pipelined decoding on the CPU and on the cards | all pass |
| release files' greedy replies | Flint Pascal Q8 GGUF and Ornith-1.5-122B Pascal N2P GGUF: the same token ids as the base; Swift Qwen3.8-Flash-Next Pascal Q2 GGUF: parts at token 124 (code) and 56 (prose), as on `170f47875` |
| MUL_MAT, FLASH_ATTN_EXT | 5857 of 5857 and 4853 of 4853 on every arm |
| MUL_MAT_ID | the 2677 cases new since the kept record recorded on the card against the CPU, all pass; then all 2858 replayed, all pass |
| the other operators | merge 3419 of 3421, base 3070 of 3071: the large CPY F32 to Q4_1/Q5_1 cases again, other cases than in the first run |
| the fork's own switches | all pass; each deliberate fault is caught |
| test-llama-context on the cards | all pass, with and without `LLAMA_RS_REPLAY=1` |
| looped Inkling model on a 3-card split | the fusions' distance above (this run's `run.sh` was the copy from before the change), the same values |

Memory per card after the load and after the two requests (MiB, three RTX 3090s, `-ts 1,1,1`; the first run's are
the same to the MiB):

| File | Base after load | Merge after load | Base after requests | Merge after requests |
|---|---|---|---|---|
| Swift Qwen3.8-Flash-Next Pascal Q2 GGUF | 14465, 13767, 16867 | 14465, 13767, 16869 | 14567, 13853, 16961 | 14567, 13853, 17023 |
| Flint Pascal Q8 GGUF | 15949, 17577, 13847 | 15949, 17579, 13849 | 15999, 17627, 13901 | 15999, 17631, 13901 |
| Ornith-1.5-122B Pascal N2P GGUF | 15243, 16455, 15421 | 15285, 16497, 15463 | 15329, 16541, 15495 | 15371, 16583, 15535 |

Ornith takes 42 MiB more on every card from the load on, and Flash-Next 62 MiB more on its last card after the
requests. Verbose loads of both builds (`run/fn_diag.sh` with `-lv 4`) show where:

- **Ornith:** its graph holds 218 more nodes (4980 against 4762), and the compute buffer each card reserves for it is
  40.91 MiB larger (426.52 against 385.61 MiB on the first card, 372.51 against 331.60 on the others). The weights,
  KV cache, recurrent states and state stores are the same size. Which of upstream's changes adds the nodes is
  [Q2022](../../../quants/experiments.md).
- **Swift Qwen3.8-Flash-Next:** its main graph holds 30 fewer nodes (6363 against 6393) and its MTP draft's 2 more
  (186 against 184), upstream's own Qwen4-Exp graph changes; the last card's compute buffer is 1 MiB larger (396.20
  against 395.20 MiB) and every other buffer the same. The 62 MiB appear only once requests run, so they are taken
  while decoding, not reserved at the load (the CUDA memory pool's growth is not logged).

How much of either a P106 sees, where the margins are 6 GB a card, is R269's to measure on a rig.

## Files

| File | What it holds |
|---|---|
| [conflicts.tsv](conflicts.tsv) | every conflicted file and every post-merge port: hunks, what was kept, why |
| [kld/](kld/) | Flash-Next's KLD: `kld.tsv` (each arm and reading), `chunks.tsv` (each stretch), `paired.tsv`, `verdict.tsv` (the rule and validity checks), `checks.tsv`, `runs.tsv` |
| [run/run.sh](run/run.sh) | the whole check set: the rig tarball, the base's, machine code compared, test-llama-archs, the CPU checks (`scripts/` `cpu_tests.sh`), the release files' loads, the card suite, each fork switch's own check |
| [run/archs_files.sh](run/archs_files.sh) | every architecture's logits from three builds on the same model files |
| [run/fn_diag.sh](run/fn_diag.sh) | a release file's greedy replies and memory per card under several builds or switches, optionally verbose |
| [run/kld_engines.sh](run/kld_engines.sh), [run/kld_depth.sh](run/kld_depth.sh), [run/tokens_check.py](run/tokens_check.py), [run/c1251_kld_table.py](run/c1251_kld_table.py) | Flash-Next's KLD with two engines, its driver (C976's), the reference token check and the tables |
| `run/tables.py`, `run/bin_compare.sh`, `run/sass_*`, `run/own_iq.sh` | the check set's helpers, as in [C1250](../2026-12-15_c1250_one_v5/README.md) |

## Commands

Every script takes its machines and folders from the environment, as its header lists. The check set, once on the
merge (`170f47875`) and once on the tip (`9db04e32e`), against `357ead6d8`'s rig tarball:

    W=<work dir> CLONE=<llama.cpp clone> REPO=<folder holding run.sh and its helpers> HEAD_SHA=<commit>       BASE_TGZ=<base rig tarball> BASE_MD5=<its md5> FLINT_Q8=<file> ORNITH=<file> FN=<Flash-Next shard 1>       DRAFT=<its MTP draft> GPUS=0,1,2 GPU_LOCK_DIR=<lock folder> bash run.sh

The per-architecture logits: `W=<dir> SRC=<clone> REFS="base=<ref> up=<ref> head=<ref>" bash archs_files.sh`.
Flash-Next's KLD: `WORK=<dir> BIN_U=<base bin> BIN_H=<merge bin> MODEL=<shard 1> TEXT=<agent text>
Q8_BASE=<Q8_0 reference logits> PRESET_FILE=release/flash-next-v5/settings.env GPUS=0,1,2 bash kld_engines.sh`, then
`python3 -I c1251_kld_table.py <WORK> <dest>`. The memory loads: `fn_diag.sh` with `EXTRA_ARGS="-lv 4"` and
`VARIANTS="head=<merge bin> base=<base bin>"`.

All runs on three RTX 3090s, correctness and memory only: no time is read. The text and the Q8_0 reference are
C1180's (`docs/data/2026-12-07_c1180_flash_stack/`); the model files are the release files named above. Upstream
llama.cpp is MIT-licensed; the tables here are this repository's.
