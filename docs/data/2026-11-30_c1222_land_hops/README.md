# C1222: the hop paths and the tensor-parallel port merged into one candidate (2026-11-30)

Two finished fork branches of 2026-11-28 sat on the v5 engine's tip without being in it. This folder is their landing
candidate: the two merges, a reading of every change for what it does with its switches unset, a build of the
candidate and of its base made the same way, and the check that every switch-off path gives the base's results.
`pascal-p106-v5` itself moves only after the candidate's checks on a rig (row R254) and the owner's word.

- **`pascal-p106-v5-hop-paths`** (`6b71f2ebd`, 7 commits, registry [Q1944](../../../quants/experiments.md),
  [Q1946](../../../quants/experiments.md), [Q1947](../../../quants/experiments.md)): `GGML_CUDA_HOP_TIMING` (each hop
  between two cards timed inside the engine), `GGML_CUDA_HOP_WC` (write-combined hop buffers) and `GGML_CUDA_HOP_NCCL`
  (a hop through NCCL's send and receive). Data: [2026-11-28_hop_speedup](../2026-11-28_hop_speedup/README.md).
- **`pascal-p106-v5-tp-drmshare`** (`41d48f303`, 4 commits, [Q1948](../../../quants/experiments.md)): the owner's
  tensor-parallel changes from [llama.cpp-drmshare](https://github.com/Cinderella-Man/llama.cpp-drmshare), the
  all-reduce lanes (`GGML_CUDA_ALLREDUCE=split`), the host-memory cut-offs (`GGML_CUDA_NCCL_BF16_MIN_NE`), the
  asynchronous all-reduce (`GGML_META_ASYNC_AR`) and `qwen35`'s token chunks (`LLAMA_TP_CHUNKS`).

Every switch is described in [docs/switches.md](../../switches.md).

## The candidate

Fork branch **`pascal-p106-v5-land-hops`** at **`9d98ef1d5`**: `pascal-p106-v5` at `2d839da1d` with two `--no-ff`
merges, `b91fae7c0` (hop-paths) and `9d98ef1d5` (tp-drmshare). Both merged without a conflict: the two branches share
one file, `ggml/src/ggml-cuda/ggml-cuda.cu`, in hunks far apart. The merged tree is exactly the base plus each
branch's own lines: `git diff 6b71f2ebd 9d98ef1d5` holds tp-drmshare's lines and nothing else, and
`git diff 41d48f303 9d98ef1d5` hop-paths' lines and nothing else.

## Every change read, with its switch unset

Each line of both branches' diffs against `2d839da1d` (1,256 lines) was read for what runs when no new switch is set.

| Change | Where | With its switch unset |
|---|---|---|
| `GGML_CUDA_HOP_TIMING` | `hop-timing.cu/.cuh` (new); two calls in the CUDA backend's copy between devices, one in each CUDA context's destructor | The copy between two different physical cards calls `ggml_cuda_hop_timing_begin`, which reads the variable once (under a mutex, the first time) and from then on returns -1 at once; `ggml_cuda_hop_timing_end(-1, …)` returns at once; the report returns at once. No allocation, no kernel, no CUDA call. Copies within one card skip the call |
| `GGML_CUDA_HOP_WC` | the staged ring's and the mailbox's host allocations | `0` adds no flag: the same `cudaHostAlloc` flags as before; the two log lines gain an empty `%s` and read as before. Only reached when `GGML_CUDA_HOP_STAGED` or `GGML_CUDA_HOP_MAILBOX` is on |
| `GGML_CUDA_HOP_NCCL`, `_MAX_KB` | `hop-nccl.cu/.cuh` (new); one more `else if` ahead of the mailbox in the copy between devices; the destructor's report | `ggml_cuda_hop_nccl_takes` reads the variables once and returns false, so the chain falls through to the mailbox, the staged ring or the driver's copy as before. In a build without NCCL (the rigs' builds) the copy function returns false and the report is empty whatever the switch says |
| `GGML_CUDA_ALLREDUCE=split`, `_SPLIT` | the CUDA backend's tensor-split all-reduce | One more value in the existing switch's list; any other value takes the same branches as before. Without NCCL, `split` falls back to the internal all-reduce with a warning |
| `GGML_CUDA_NCCL_BF16_MIN_NE` | the NCCL all-reduce (NCCL builds only) | Unset gives the same thresholds as upstream's inline test (32,768 elements for 2 ranks, 131,072 for 3, 262,144 for 4 or more) |
| `GGML_META_ASYNC_AR` | the Meta backend (tensor split); the CUDA backend exports two more functions | The Meta backend looks the two functions up where it already looks up the all-reduce, then uses neither: `async_ar` is false, the dependency table is not built, no slot is pending, and every all-reduce goes through `comm_allreduce` as before. The CUDA comm context's new streams and events are made only on the first asynchronous call, and its destructor skips them when none was made |
| `LLAMA_TP_CHUNKS`, `LLAMA_TP_CHUNK_MIN` | `src/models/qwen35.cpp`, two optional arguments in `models.h` | The chunk count stays 1 unless the model runs in tensor split and one of the two variables is set, so the layer loop builds the same graph as before (the new branch needs more than one chunk); `out_proj` defaults to true, which keeps both builder functions' old path |

What runs that no switch gates, all of it on paths the rigs' layer split uses: three function calls per copy between
cards (the timing switch's start and end, the NCCL switch's test) that return at once, and two report calls when a
CUDA context is freed that return at once. Neither touches a
card, so nothing a P106 computes can change. The tensor-split changes run only under `-sm tensor`, which no preset
uses. Nothing changed default behaviour, so nothing new needed a switch.

One gap found in the docs and fixed with this landing: `GGML_CUDA_HOP_NCCL` had no row in `docs/switches.md`, and the
`GGML_CUDA_HOP_TIMING` row still described the summary at the first context freed, which `c38235f98` changed.

## The builds

Both built on 2026-11-30 on a single V100 32 GB machine without Docker, natively, one after the other in the same
clone with the same compiler cache ([run/builds.sh](run/builds.sh)): `scripts/build_llamacpp_docker.sh` with
`NATIVE=1 TESTS=1` and every check tool (`test-llama-archs` among them; `test-cuda-graph-src-types` is not in this
tree), web page b12674, CUDA 12.9.86, gcc 13.3.0, cmake 3.28.3, CUDA architecture 61 as in the rigs' tarballs (sm_61
code plus its compute-6.1 PTX), **without NCCL**: the hop-paths branch compiles its NCCL path only with `GGML_USE_NCCL`,
and the rigs' builds have none. Both have 0 AVX instructions and need at most GLIBC_2.38.

| Build | Commit | Seconds | Tarball | Bytes | md5 |
|---|---|---|---|---|---|
| base | `2d839da1d` | 557 | `llama.cpp-20261130-2d839da1d.tar.gz` | 1,625,795,814 | `290d29d2ef477c38f222b4b759cd0a9e` |
| candidate | `9d98ef1d5` | 113 (the base's compiler cache) | `llama.cpp-20261130-9d98ef1d5-pascal-p106-v5-land-hops.tar.gz` | 1,627,087,425 | `7fe44b74fedbfc6dd6731531938883a7` |

`llama-server`: base `0e035083a5c43b9c7dbe8539d7c52e4e`, candidate `5a7bad4ab039693307b0f8543d59dddd`. Every binary
differs, since all of them link the changed ggml code.

- **Compiler warnings:** 34 lines in each build's log, the same warnings line for line once line numbers are dropped
  ([warnings.tsv](warnings.tsv)): 29 of nvcc's "declared but never referenced" for members of `moe-persistent.cu`'s
  templates, one cast that drops `volatile` in `keepalive.cu`, three missing initializers in `common/sampling.cpp`
  and nvcc's one-line remark, all in the base. No new warning.
- **Card code:** `cuobjdump` of each build's `llama-server` ([sass_compare.tsv](sass_compare.tsv),
  [run/sass_compare.py](run/sass_compare.py)): all 9,508 of the base's kernels have the same sm_61 code in the
  candidate (addresses aside), and all 10,075 PTX functions the same text. The candidate adds one kernel,
  `k_hop_stamp` (the timing switch's stamp), which runs only with `GGML_CUDA_HOP_TIMING=1`. So with every switch unset
  a P106 runs exactly the base's code; what differs is host code, read above.

## The check on a V100

[run/v100_check.sh](run/v100_check.sh), every Miner Llama switch unset unless an arm names it. The V100 runs the
builds' compute-6.1 PTX through the driver's compiler, and the host takes the P106's kernel tables (the highest
compiled architecture is 610); `CUDA_FORCE_PTX_JIT=1` is not set, since cuBLAS ships no PTX for it.

**`test-llama-archs`** (seed 42, the 180 architectures the base's `src/llama-arch.cpp` names, each in its own process,
on one card, so each model's rows are the card, the CPU, and the Meta backend's tensor split over that card):
[archs_compare.tsv](archs_compare.tsv), [archs_diff.txt](archs_diff.txt), each run's table in `archs-*-1.txt`.

| Run | Models exit 0 | Rows | Same as the base | Differ |
|---|---|---|---|---|
| base | 179 of 180 (`qwen4exp` aborts) | 737 | — | — |
| candidate | 179 of 180 (`qwen4exp` aborts) | 737 | 736 | 1: `qwen4exp`'s Meta row, the same assert one line lower |
| candidate, `qwen35`, `LLAMA_TP_CHUNKS=2 LLAMA_TP_CHUNK_MIN=1` | 1 of 1 | 4 | 3 | 1: the Meta row's error vs the CPU 1.89e-14 (base 1.88e-14), OK |
| the same with `GGML_META_ASYNC_AR=1` | 1 of 1 | 4 | 3 | 1: the same 1.89e-14, OK |

`qwen4exp` (Flash-Next's architecture) stops in both builds at `GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN)`
in `ggml-backend-meta.cpp` when its tensor-split row starts (registry Q877); its assert moved from line 571 to 572
because tp-drmshare adds an `#include` to that file. Every other row is identical, text and error values. The chunk
arms show the switch acts (the chunked graph rounds differently in the Meta row) and stays within the test's bound; on
one card the asynchronous all-reduce has nothing to reduce.

**`test-backend-ops`** in test mode (each case on the card against the CPU), the operators on the merged code's paths:
arm `default` `CPY`, `ADD`, `MUL`, `CONCAT`, `RMS_NORM` and `MUL_MAT` (the fork's own kernel choices for the card); arm
`pascal` `MUL_MAT` with the Pascal kernels forced (`GGML_CUDA_MMVQ_PASCAL=2`) and the v5 Flash-Next preset's kernel
switches ([tbo_compare.tsv](tbo_compare.tsv), [tbo_failed.txt](tbo_failed.txt)).

| Arm | Build | Results | Supported | Passed | Failed |
|---|---|---|---|---|---|
| default | base | 7,458 | 6,333 | 6,331 | 2 |
| default | candidate | 7,458 | 6,333 | 6,332 | 1 |
| pascal | base | 5,979 | 5,458 | 5,456 | 2 |
| pascal | candidate | 5,979 | 5,458 | 5,456 | 2 |

- **The default arm's failures are the copies of a 2,560 × 4 × 512 F32 tensor to Q5_1, Q5_0 (base) and Q4_1
  (candidate)**, whose error sits at the test's bound: registry Q1229. `test-backend-ops` draws new random inputs every
  run, so which of them fails changes from run to run: five more runs of just those four copies on each build
  ([cpy_repeat.txt](cpy_repeat.txt), [run/cpy_repeat.sh](run/cpy_repeat.sh)) passed 7 of 20 on the base and 6 of 20
  on the candidate, every copy failing in some runs on both. Their kernels are the same sm_61 code in both builds.
- **The pascal arm's two failures are the same two cases in both builds**:
  `MUL_MAT(type_a=q4_K|q5_K,m=2560,n=8,k=2560,...,big=250000)`, the large-activation products, give NaN. The base has
  it too, so the merges did not cause it; it is new to the registry as [Q1971](../../../quants/experiments.md) (C1224):
  Q1698 forced a P106's launch shapes on RTX 3090s and every large-activation case passed, so whether a P106 takes the
  overflowing path is open.

### What this check cannot cover

On one card no copy runs between two cards and no all-reduce runs, so the three switch-off calls in the hop copy and
the tensor-split all-reduce were not executed here. For those the evidence is the reading above and the identical card
code. The candidate's checks on a rig's nine P106s (row R254: the Flash-Next, Ornith and Flint presets load, give the
base's greedy replies and memory per card, and keep their speed within the spread) run them. The Flash-Next preset
sends hops of up to 64 KiB through the mailbox (`GGML_CUDA_HOP_MAILBOX=1`, `_MAX_KB=64`), the path whose allocations
`GGML_CUDA_HOP_WC` touched, so R254 runs that path directly. For R254 the base built here, with the same compiler and
options as the candidate, is the like-for-like partner.

## Files

| File | What it is |
|---|---|
| [archs_compare.tsv](archs_compare.tsv) | `test-llama-archs`, base against candidate and the two chunk arms against the base's `qwen35` rows: rows in each, the same, differing, in one only |
| [archs_diff.txt](archs_diff.txt) | the rows that differ, both versions |
| `archs-base-1.txt`, `archs-cand-1.txt`, `archs-chunks-1.txt`, `archs-chunksasync-1.txt` | each run's result table (colour codes and build paths removed), with each model's exit code |
| [tbo_compare.tsv](tbo_compare.tsv) | `test-backend-ops` per arm and build: results, passed, not supported, failed; cases whose pass flag differs between the builds |
| [tbo_failed.txt](tbo_failed.txt) | every failed case with the test's message |
| [cpy_repeat.txt](cpy_repeat.txt) | the four large copies five times on each build: passed and failed per run |
| [sass_compare.tsv](sass_compare.tsv) | `llama-server`'s card code, kernel by kernel: sm_61 code and compute-6.1 PTX, same, differing, new |
| [warnings.tsv](warnings.tsv) | each compiler warning and how often it appears in each build's log |
| [run/builds.sh](run/builds.sh) | both builds, one after the other, detached-safe |
| [run/v100_check.sh](run/v100_check.sh) | `test-llama-archs` and `test-backend-ops`, base against candidate |
| [run/cpy_repeat.sh](run/cpy_repeat.sh) | the large copies repeated on both builds |
| [run/sass_compare.py](run/sass_compare.py) | the card-code comparison from `cuobjdump -sass` and `-ptx` |
| [run/tables.py](run/tables.py) | the tables above from the build logs and the check's outputs |

## Commands

```bash
# the candidate (in a clone of the fork at pascal-p106-v5 2d839da1d)
git switch -c pascal-p106-v5-land-hops fork/pascal-p106-v5
git merge --no-ff fork/pascal-p106-v5-hop-paths
git merge --no-ff fork/pascal-p106-v5-tp-drmshare

# both builds ($WORK holds src/, a clone with the fork as remote "fork", and ccache/)
SCRIPT=scripts/build_llamacpp_docker.sh WORK=$WORK OUT=$WORK/logs HF_UI_VERSION=b12674 \
    CUDA_HOME=/usr/local/cuda-12.9 JOBS=8 bash run/builds.sh

# the check (B and C: the two unpacked builds)
B=$WORK/llama.cpp-20261130-2d839da1d C=$WORK/llama.cpp-20261130-9d98ef1d5-pascal-p106-v5-land-hops
BASE=$B CAND=$C SRC=$WORK/src OUT=$OUT bash run/v100_check.sh
BASE=$B CAND=$C OUT=$OUT bash run/cpy_repeat.sh
for t in B C; do d=${!t}
    cuobjdump -sass $d/bin/llama-server > $OUT/$t.sass; cuobjdump -ptx $d/bin/llama-server > $OUT/$t.ptx
done
python3 -I run/sass_compare.py $OUT/B.sass $OUT/C.sass $OUT/B.ptx $OUT/C.ptx > sass_compare.tsv
python3 -I run/tables.py $WORK/logs $OUT .
```

## Licence and provenance

`test-llama-archs` builds random models of each architecture from a seed, and `test-backend-ops` random tensors; no
model file is used. The scripts and the fork's code are MIT, as the rest of this repository and the fork; the two
merged branches are Miner Llama's own (hop-paths) and the owner's llama.cpp-drmshare commits (tp-drmshare), MIT.
