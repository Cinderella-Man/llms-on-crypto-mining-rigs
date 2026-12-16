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
