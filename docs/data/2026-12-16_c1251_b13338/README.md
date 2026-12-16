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
