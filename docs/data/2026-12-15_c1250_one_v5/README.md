# One v5 branch: nine finished branches landed on the b12723 base (C1250)

Registry: [Q2002](../../../quants/experiments.md). Date: 2026-12-15.

**Miner Llama has one v5 branch again.** `pascal-p106-v5` now holds the b12723 candidate and the nine fork branches
finished since 2026-11-25, every switch off by default. With every switch unset the landed tree gives the base's
results on a build machine: the random models' logits bit for bit, the three release files' greedy replies token for
token and their memory on every card, the same verdicts in every test and in the card suite, and every base kernel's
machine code unchanged. Each branch's own check, rerun on the landed build with its switch on, gives the result it gave
on its own branch. The merge needed one conflict resolved, and one test fix: two ctest runs that the landing put side by
side read each other's files. What the landing does on a P106 rig (Flash-Next's agent check against `caf27fdae`, Ornith
and Flint loading with the same replies) is R269, after the next upstream merge (Q2003).

## What was merged

Miner Llama's cumulative engine branch `pascal-p106-v5` stood at `2d839da1d` (upstream llama.cpp b12674 plus every
fork feature landed until 2026-11-25). Upstream's tag b12723 had been merged on the candidate `pascal-p106-v5-cand-b12723`
(`caf27fdae`, [the merge and its checks](../2026-11-25_upstream_b12723/README.md)), which passed its rig checks, and nine
finished fork branches sat outside `pascal-p106-v5`. On 2026-12-15:

1. `pascal-p106-v5` was fast-forwarded from `2d839da1d` to `caf27fdae` (a fast-forward, checked before the push).
2. The landing branch `pascal-p106-v5-land-batch4` was cut at `caf27fdae` and each branch merged with
   `git merge --no-ff` ([merges.tsv](merges.tsv)), every switch off by default:

| Merge | Branch | What it brings | Switch (default) | Its check |
|---|---|---|---|---|
| `476f4e13b` | `-rs-replay` | upstream's replay rollback of the delta-net models made safe with the fork's checkpoints and read in place | `LLAMA_RS_REPLAY` (unset) | [C1119](../2026-12-15_c1119_rs_replay/README.md) |
| `c79f8de24` | `-gdn-floor` | the delta-net update toward its state floor; a layer's beta and alpha products with their gates in one launch | `GGML_CUDA_GDN_FLOOR`, `GGML_CUDA_GDN_AB` (0) | [C308](../2026-12-15_c308_gdn_floor/README.md) |
| `460052bda` | `-lookahead` | two MTP draft windows in one call; the state flag `LLAMA_STATE_SEQ_FLAGS_ROLLBACK` | `LLAMA_SPEC_LOOKAHEAD` (off) | [C624](../2026-12-15_c624_lookahead/README.md) |
| `267672467` | `-hc-fused` | Flash-Next's hyper-connection read in two kernels (a loss on the P106: [R264](../2026-12-15_r264_hc_fused_rig1/README.md)) | `GGML_CUDA_HC_FUSED` (0) | [C21](../2026-12-15_c21_hc_fused/README.md) |
| `c11a3fa7d` | `-land-hops` (`-hop-paths`, `-tp-drmshare`) | each card hop timed in the engine, write-combined hop buffers, hops through NCCL; the tensor-split all-reduce lanes and token chunks | `GGML_CUDA_HOP_TIMING`, `_WC`, `_NCCL`, `GGML_CUDA_ALLREDUCE=split`, `GGML_META_ASYNC_AR`, `LLAMA_TP_CHUNKS` (off) | [C1222](../2026-11-30_c1222_land_hops/README.md), [hops](../2026-11-28_hop_speedup/README.md) |
| `05e77c1c3` | `-iq2-mmq-prmt` (`-iq1m-mmq`, `-iq1m-mmq-mtok`, `-iq-mtok-fast`) | the IQ2 types' prompt products decoding with PRMT; IQ1_M's prompt products on MMQ; the rewritten multi-token IQ expert kernels | `GGML_CUDA_MMQ_IQ2_PRMT`, `GGML_CUDA_MMQ_IQ1_M`, `GGML_CUDA_MTOK_IQ_FAST` (0) | [C1189](../2026-11-30_c1189_iq2_mmq/README.md) |
| `6f2c52cb0` | `-graph-src-types` | the CUDA graph cache compares each source's type, so a same-shaped source of another type no longer replays the other type's graph | none (a fix) | [C1157](../2026-11-26_c1157_graph_src_types/README.md) |
| `d445c9e0d` | `-loop-slots` | a looped model's cache slots on the cards of the layers they run (Inkling 2 Mini); other models placed as before | `LLAMA_LOOP_SLOTS` (1) | [C1211](../2026-11-28_c1211_loop_slots/README.md) |
| `d94081066` | `-ninth-bench` | `test-backend-ops`' one-ninth-of-a-layer cases, test only | `GGML_TEST_NINTH` (unset) | [C1221](../2026-11-30_c1221_ninth_bench/README.md) |
| `357ead6d8` | (a fix on the landing branch) | ctest's two runs of `test-llama-context` never run at once (below) | none (tests only) | [ctx_lock_check.sh](run/ctx_lock_check.sh) |

Every merge adds exactly its branch's patch, file by file (the same `git patch-id` as the branch's own diff from its
merge base, for each of the 75 file changes, 63 files in all). `pascal-p106-v5-contrib2` was already in (`747d81040`).

**One conflict:** `src/models/qwen4exp.cpp`, where `-gdn-floor` and `-hc-fused` each added a reader of their switch at
the same place, after `qwen4exp_mtp_embd_first`. Both readers are kept, one after the other.

**One fix after the merges.** The CPU tree's ctest failed `test-llama-context` and `test-llama-context-rs-replay` on the
landed tree, in KV-cache state cases on a few attention models, different ones in each run. `-rs-replay` added the
second of these two ctest runs of the same program; both name each model's state file and captured log after the model
alone, in one working folder, so when ctest runs them side by side (`-j 6` here) they read each other's files. On the
branch they had run one after the other. Run alone, each passes; two at a time, 2 of 3 tests fail
([ctx_lock.tsv](ctx_lock.tsv)). The fix gives both a shared ctest `RESOURCE_LOCK`, and with it the three tests pass at
`ctest -j 2` in three runs of three, and on the final tip the whole ctest (`-j 6`) gives the base's verdict test by
test.

## Switches whose default is on, and fixes

- **`-graph-src-types`** (no switch) and **`LLAMA_LOOP_SLOTS=1`** change no release preset's results: with every
  switch unset the three release files give the base's greedy replies token for token and the same MiB on every card,
  and the card code is the base's (below). The loop-slot placement applies only to `inkling2_loop`, whose placement
  `layer_phys` overrides; every other model's is the identity.
- **`-land-hops`** with its switches unset adds three calls per card-to-card copy and two per context freed, each
  returning at once.
- **`-lookahead`** with its switch unset: the server's draft length, its verify preparation and its stores are those
  of the base (`la_w` stays 0); the state flag acts only when a caller passes it.

## The checks

On a build machine with three RTX 3090 cards (correctness only, nothing timed), running the rig build's compute 6.1
code through the driver's JIT with the fork's compute-6.1-only paths forced as on a P106, the landed tree (head) against
`caf27fdae`'s `TESTS=1` rig tarball (base, md5 `779a6b2473045c77a643a9871ffbc96f`). The driver is
[run/run.sh](run/run.sh): b12723's, with a GPU step `own` for each branch's own check. The head was first
`d94081066` (the nine merges); the final tip `357ead6d8` adds the ctest fix only, and its programs are the first
build's but for the commit id (below).

| Check | Head against base |
|---|---|
| `TESTS=1` rig build | 32 warnings on each, none new; the first build (`d94081066`) the same |
| `test-llama-archs -b CPU -s 1` of the rig builds | 157 of 157 tests pass on both; all 152 logits files the base's bit for bit, with every switch unset and with the three switches that change only Flash-Next's node order (`GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_AB=1 GGML_CUDA_HC_FUSED=1`); the first build the same |
| CPU trees: ctest | 83 of 84 on the head, 82 of 83 on the base, the same verdict test by test; the head's one more test is `-rs-replay`'s `test-llama-context-rs-replay`, which passes; `test-kv-cache-scales` fails on both, as before |
| CPU trees: the hand-run tests | 9 of 9 pass on both; 23 of 24 logs and model files the same, the other the context test's log, which counts 30 cases instead of 26 (the four new ones: `store_pend`, `store_pend_p`, `lookahead`, `lookahead_p`) |
| CPU trees: the logits (ident) | all 152 files the same |
| CPU pipe step | 25 of 25 architecture and arm pairs OK on both trees |
| card pipe step | 125 of 125 OK on both builds; plain decoding's hashes the same on all 25 |
| greedy replies, the three release files, two requests each, switches unset | the same token ids on both builds; Flash-Next's MTP draft 236 drafted and 176 accepted on the coding request, 270 and 164 on the prose one, on both |
| memory per card after the load and after the requests | the same MiB on every card (table below) |
| `test-backend-ops` live on the head, the P106 kernels forced | `MUL_MAT` 5,650 of 5,650 in each of three arms (plain, `GGML_CUDA_MMVQ_PASCAL_MT=2`, `GGML_CUDA_MMQ_J64_I64=2`); `FLASH_ATTN_EXT` 4,679 of 4,679 in each of three (unset, `GGML_CUDA_FATTN_TILE_PASCAL=2`, every Pascal attention switch) ([bops.tsv](bops.tsv)) |
| the operators next to the merged changes (`OPS_RE`: 21 operators) | head 3,070 of 3,071, base 2,833 of 2,835: every case both builds name gives the same verdict but Q1229's random large copies (an F32 tensor of 2,560 × 4 × 512 to Q5_1 or Q5_0, just above the test's bound: one on the head, two on the base; Q1229 records one to four in every run of any build); the head's 240 more cases are the merged branches' new ones ([ops_cases.tsv](ops_cases.tsv)) |
| `MUL_MAT_ID` and `MUL_MAT` replayed from the kept record (C1023's), the P106 kernels forced | every case the same verdict and error on both builds (2,389 and 5,458); with `--cpu-check 25` the processor's references the record's; the head's 156 and 192 new cases (the IQ1_M and IQ2 cases of `-iq2-mmq-prmt`) each checked live and recorded, then 2,545 and 5,650 of them pass replayed with none missing ([replays.tsv](replays.tsv), [replay_cases.tsv](replay_cases.tsv)) |
| machine code (`cuobjdump -sass`), `test-backend-ops` and `llama-server` | every base kernel's instructions in the head. Named the same and printed differently: 1,664 `mul_mat_q` stubs of 30 instructions (never run: they report a type without code for this architecture) print the line of `NO_DEVICE_CODE` in `mmq.cuh`, 1,138 instead of 1,124 (IQ1_M's rows added 14 lines above it); 26 kernels whose instructions are the same but whose label numbers or a fatbin header moved; and 6 IQ2_XXS kernels whose copies the new PRMT units renumber (as sets of copies, every base copy is in the head). New in the head: the merged branches' kernels ([sass_compare.tsv](sass_compare.tsv), [sass_norm.tsv](sass_norm.tsv)) |

Memory per card (MiB, cards 0 / 1 / 2), the same on head and base:

| Model | After the load | After the two requests |
|---|---|---|
| Swift Qwen3.8-Flash-Next Pascal Q2 GGUF (with its MTP draft) | 14,466 / 13,712 / 16,868 | 14,568 / 13,798 / 16,964 |
| Flint Pascal Q8 GGUF | 15,950 / 17,522 / 13,848 | 16,000 / 17,572 / 13,902 |
| Ornith-1.5-122B Pascal N2P GGUF | 15,244 / 16,400 / 15,422 | 15,330 / 16,486 / 15,496 |

## Each branch's own check, with its switch on, on the landed build

The driver's `own` step ([own.tsv](own.tsv)), on the first build, the P106 paths forced:

| Branch | Check | Landed build | On its branch |
|---|---|---|---|
| `-rs-replay`, `-gdn-floor` | `test-backend-ops -o GATED_DELTA_NET,GATED_DELTA_NET_STATE_ROWS,GATED_DELTA_NET_CACHE_FUSION,GDN_AB,GATED_DELTA_NET_SNAP`: unset, the fusions off (`GGML_CUDA_GDN_FUSE=0`), `GGML_CUDA_GDN_FLOOR=2` at 2, 1 and 4 column groups, `GGML_CUDA_GDN_AB=2`, both | 390 of 390 in each of the seven arms | 322 of 322 (C1119), 372 of 372 plus 18 `_SNAP` (C308) |
| `-gdn-floor` | the two deliberate faults | 228 and 374 of 390: the faults fail 162 and 16 cases, every case the new code takes | every case the new code takes fails |
| `-rs-replay`, `-lookahead` | `test-llama-context` on 150 random models, the recurrent-state cases, `LLAMA_RS_REPLAY` unset and at 1, on a card | 150 of 150 models in both; `store_pend` and `store_pend_p` 16 each, `lookahead` and `lookahead_p` 14 each | the same counts |
| `-hc-fused` | `test-backend-ops -o HC_READ,HC_WRITE`: unset, `GGML_CUDA_HC_FUSED=2`, at 1, 2 and 4 rows a warp, the fault | 39 of 39 in each; the fault 7 of 39 | 39 of 39; the fault 7 of 39 |
| `-graph-src-types` | `test-cuda-graph-src-types`, three runs | 32 of 32 evaluations right in each | 32 of 32 |
| `-ninth-bench` | `GGML_TEST_NINTH=1 test-backend-ops -o MUL_MAT,MUL_MAT_ID -p '^ninth='`: default kernels, the P106 matrix-vector kernels forced | 144 of 144 in both | 144 of 144 (on a V100) |
| `-iq2-mmq-prmt` | `test-backend-ops -o MUL_MAT,MUL_MAT_ID` on the IQ2 types and IQ1_M: unset, `GGML_CUDA_MMQ_IQ2_PRMT=2`, `GGML_CUDA_MMQ_IQ1_M=2`, `GGML_CUDA_MTOK_IQ_FAST` at 1 and 2, all three | 1,416 of 1,416 in each of the six arms; the PRMT and IQ1_M switches log their first product. These plain products have no gate, so the multi-token kernels never run in them (with their test fault every case still passes): their check is the next row | 1,424 of 1,424 (C1189, IQ2 on a V100), 357 of 357 (C1179, IQ1_M) |
| `-iq-mtok-fast` | `test-backend-ops -o 'MUL_MAT_VEC_FUSION\|MUL_MAT_ID_FUSION\|MUL_MAT_ID_SHARED'` on the four types (`-p 'type=(iq2_xxs\|iq2_xs\|iq2_s\|iq1_m),'`): unset, `GGML_CUDA_MTOK_IQ_FAST` at 1 and 2, and the test fault at 1 and at 2 | 429 of 429 unset, at 1 and at 2; the fault 241 of 429 at both (188 cases fail: the fused cases reach the fast kernels) | every arm the old kernels' results; the fault fails the fused cases those kernels take (C1138) |
| `-land-hops` | `test-hop-mailbox` on the three cards: plain, `GGML_CUDA_HOP_WC=3`, `GGML_CUDA_HOP_TIMING=1` | 27 checks, 0 failed, in each | every ring setting passes plain, with `_WC=3` and with timing |
| `-land-hops` (`-tp-drmshare`) | `test-llama-archs -a '^qwen35$'` on the three cards: plain, `LLAMA_TP_CHUNKS=2 LLAMA_TP_CHUNK_MIN=1`, and with `GGML_META_ASYNC_AR=1` | 5 of 5 tests in each | OK (on one V100) |
| `-loop-slots` | `test-llama-archs --loop-slots` on the three cards, Inkling 2 Mini's shape and the fixtures ([loop_slots.tsv](loop_slots.tsv)) | logits bit for bit the single card's at `LLAMA_LOOP_SLOTS` 0, 1 and 2; Inkling 2 Mini's shape: 446, 26, 26 splits, 444, 24, 24 card changes, 807, 68, 68 copies | 446, 26, 26 splits, 444, 24, 24 card changes, 866, 228, 236 copies (C1211, on b12674) |

The copies fell between the two runs, at the same splits and card changes; the base moved from b12674 to b12723,
whose three Inkling 2 graph changes are the candidates (Q2008).

Flash-Next with each switch that reaches it ([replies.tsv](replies.tsv); its v5 preset, the MTP draft, three cards, the
same two greedy requests), against the head with every switch unset:

| Switch | Replies | Drafted / accepted (code, prose) | On its branch |
|---|---|---|---|
| `LLAMA_RS_REPLAY=1` | the same token ids | 236 / 176, 270 / 164 (the same) | the same 256 token ids (C1119) |
| `LLAMA_SPEC_LOOKAHEAD=1` | the same token ids | 346 / 202, 434 / 180; second windows 47 (28 held, 19 dropped) and 53 (18, 35) | the same ids and the same 47, 28, 19 and 53, 18, 35 (C624) |
| `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_RS_REPLAY=1` | the same token ids | 346 / 202, 434 / 180 | the same counts with the replay (C624) |
| `GGML_CUDA_GDN_FLOOR=2 GGML_CUDA_GDN_AB=2` | the same token ids | 236 / 176, 270 / 164 (the same) | the same ids and acceptances (C308) |
| `GGML_CUDA_HC_FUSED=2` (4 rows a warp) | other from token 124 (coding) and 56 (prose) | 239 / 175, 283 / 160 | the replies part at near-ties at tokens 124 and 56 (C21; the switch reorders a sum, KLD 0.006279 against the unfused) |

Memory per card is not compared for these arms: the IQ product arms ran on the same cards at the time.

## The final build

The landing branch's tip is `357ead6d8`, the nine merges and the ctest fix, which changes only ctest's properties.
Its `TESTS=1` rig build, `llama.cpp-20261215-357ead6d8-pascal-p106-v5-land-batch4.tar.gz`, 1,920,165,317 bytes, md5
`c6c3c45b68b3e117a1c495815d9c70c7` (web page b12722, sm_61 with compute 6.1 PTX), is the rigs' tarball. Against the
first build (`d94081066`, 1,920,168,411 bytes, md5 `1d501219ccf018a7d5f5ae9ab1846ced`):

| Check | Final against the first build |
|---|---|
| programs, byte by byte and function by function ([bin_compare.tsv](bin_compare.tsv)) | the same 26 programs; each differs in 30 or 31 bytes (the commit id and the ELF build id), no function's size differs |
| machine code (`cuobjdump -sass`), `test-backend-ops` and `llama-server` | 10,652 kernels each, every one the same bytes |
| the CPU steps against the base (archs, CPU trees, ctest, hand-run tests, pipe) | as in the table above: the CPU rows are the final tip's run |
| Flash-Next, switches unset, against the base and the first build | the same token ids on both requests, 236 / 176 and 270 / 164 drafted and accepted, the same MiB on every card |

So the card results above, run on the first build, stand for the final one.

## Files

| File | What it holds |
|---|---|
| [checks.tsv](checks.tsv) | every check with its verdict, head against base |
| [merges.tsv](merges.tsv) | the nine merges: branch, tip, base, commits, files, lines, conflicts |
| [ctest.tsv](ctest.tsv) | ctest test by test on both CPU trees (the final tip's) |
| [hand.tsv](hand.tsv) | the hand-run tests' logs compared line by line |
| [pipe.tsv](pipe.tsv) | the CPU pipe step's verdicts by architecture and arm, both trees |
| [gpu_pipe.tsv](gpu_pipe.tsv) | the card pipe step's verdicts and plain decoding's hashes, both builds |
| [replies.tsv](replies.tsv) | the release files' greedy replies: tokens, draft counts, memory per card; Flash-Next's own arms |
| [bops.tsv](bops.tsv), [ops_cases.tsv](ops_cases.tsv) | the card suite's arms; the operators next to the merged changes, case by case |
| [replays.tsv](replays.tsv), [replay_cases.tsv](replay_cases.tsv) | the kept record's replays, the new cases recorded, each case head against base |
| [logits.tsv](logits.tsv) | the random models' logits files that differ (none) |
| [sass_compare.tsv](sass_compare.tsv), [sass_norm.tsv](sass_norm.tsv) | the machine code by kernel family; the differing kernels without addresses, label numbers and fatbin headers |
| [bin_compare.tsv](bin_compare.tsv) | the final build's programs against the first build's: bytes and functions |
| [own.tsv](own.tsv) | each branch's own check on the landed build |
| [loop_slots.tsv](loop_slots.tsv) | `test-llama-archs --loop-slots`' placement table: splits, copies and card changes by `LLAMA_LOOP_SLOTS` |
| [ctx_lock.tsv](ctx_lock.tsv) | the two context tests one and two at a time, before and after the fix |
| [binaries.tsv](binaries.tsv) | the tarballs' and programs' md5s |
| [run/run.sh](run/run.sh) | the driver: build, CPU steps and GPU steps |
| [run/tables.py](run/tables.py) | the tables from the driver's work folder |
| [run/sass_compare.sh](run/sass_compare.sh), [run/sass_compare.py](run/sass_compare.py) | two builds' machine code compared kernel by kernel |
| [run/sass_norm.sh](run/sass_norm.sh), [run/sass_norm.py](run/sass_norm.py), [run/sass_multiset.py](run/sass_multiset.py) | the differing kernels again, without what the kernel's own code does not decide, and as sets of copies |
| [run/bin_compare.sh](run/bin_compare.sh) | two builds' programs compared byte by byte and by the size of each function |
| [run/ctx_lock_check.sh](run/ctx_lock_check.sh), [run/ctx-lock.diff](run/ctx-lock.diff) | the context tests' clash and its fix |
| [run/own_iq.sh](run/own_iq.sh) | the own step's IQ arms spread over the cards, and the multi-token kernels' fused-product check |

## Commands

The driver ran on the build machine, detached, with the base's tarball, the release files and the kept record on its
disks:

```bash
W=<work dir> CLONE=<llama.cpp clone holding caf27fdae> REPO=<the scripts, as run.sh's usage lists> \
HEAD_SHA=d94081066320482dca213daa6a8a88609a5bfc57 \
BASE_TGZ=<caf27fdae's TESTS=1 tarball> BASE_MD5=779a6b2473045c77a643a9871ffbc96f BASE_RIG_LOG=<its build log> \
RIG_CCACHE=<compiler cache> CPU_CCACHE=<compiler cache> JIT_SEED=<PTX JIT cache> QUANT=<caf27fdae's llama-quantize> \
REC=<C1023's kept record> PREFLIGHT=<cuda_preflight.sh> GPU_LOCK_DIR=<the cards' lock folder> \
FN=<Swift Qwen3.8-Flash-Next Pascal Q2 GGUF, first shard> DRAFT=<its MTP draft> FN_WAIT=<a file the draft copy writes> \
FLINT_Q8=<Flint Pascal Q8 GGUF> ORNITH=<Ornith-1.5-122B Pascal N2P GGUF> \
MOUNTS='<the folders above>' GPUS=0,1,2 LOCK=<build lock> JOBS=8 bash run/run.sh
```

The own step's IQ arms after `unset` ran spread over the three cards with [run/own_iq.sh](run/own_iq.sh)
(`PLAN='0:prmt,mtok1 2:iq1m,mtok2 1:wait=unset,all'`) instead of one after another on the second card, and the
driver's top-level shell was stopped once its processor steps had ended, so that its last step (stopping every
container of the run's label) could not stop those arms; the card chain ran to its end. The multi-token kernels'
check: `TAG=fus OPS='MUL_MAT_VEC_FUSION|MUL_MAT_ID_FUSION|MUL_MAT_ID_SHARED' IQ_RE='type=(iq2_xxs|iq2_xs|iq2_s|iq1_m),'
PLAN='0:unset,mtok2-fault 1:mtok1,mtok1-fault 2:mtok2' bash run/own_iq.sh` (the same arms with the plain operators,
`mtok1-fault` and `mtok2-fault`, pass every case: those cases have no gate, so the fast kernels never run there).

The machine-code step's differing kernels: `MOUNTS="$W" BASE=<base bin> HEAD=<head bin> PROG=<program>
W="$W/sass-norm-<program>" bash run/sass_norm.sh`. The context tests' clash: `W=<work dir> SRC=<clone> HEAD_SHA=d94081066...
PATCH=run/ctx-lock.diff bash run/ctx_lock_check.sh`. The final tip: `run.sh` again in its own work folder with
`HEAD_SHA=357ead6d8d2940cd61ce82d31f23245a80f6c69c RUN_TAG=final STEPS="src rig base sass archs cpu compare"
GPU_STEPS=none`, then `STEPS=none GPU_STEPS=load MODELS_RUN=flashnext`; its programs against the first build's with
`A=<first bin> B=<final bin> OUT=bin_compare.tsv bash run/bin_compare.sh` and `run/sass_compare.sh`. The tables:
`python3 -I run/tables.py <a copy of the work folder, the final run's in final/> <this folder>`.

Provenance and licence: llama.cpp and Miner Llama under MIT; the release files as their model pages state.
