# Upstream's replay rollback with Miner Llama's checkpoints and in-place state read (C1119)

Registry: [Q1852](../../../quants/experiments.md). Date: 2026-12-15. Builds and checks on a build machine with three
RTX 3090 cards. Correctness and memory only: nothing here is timed.

**Upstream's replay rollback works with Miner Llama's checkpoints, reads its state in place, and gives Flash-Next the
same greedy replies with less card memory.** With `LLAMA_RS_REPLAY=1` (upstream llama.cpp #31669, in Miner Llama since
the b12723 merge, off by default) a delta-net model keeps one recurrent state per sequence plus the inputs of the last
micro-batch, and the next micro-batch runs the kept tokens again before its own. The snapshot form it replaces writes
one state copy for each drafted token. Three things were open before the switch could be measured on a P106 rig:

- **The fork's own checkpoints carry the pending tokens.** Miner Llama keeps a sequence's state in device stores
  (waiting, and since C907 without waiting) and fills stores inside a decode call (C217). All three save through the
  same state writer as a host save, and that writer includes each cell's pending inputs and their count, so no code
  change was needed there. Only the existing host-checkpoint case (`rollback`) left tokens pending when it saved; the
  store cases saved after one-token decodes or long micro-batches, which leave nothing pending. The new case
  `store_pend` covers the stores: after a verify of four tokens with two kept, as an MTP step leaves it, each kind of
  checkpoint is restored and continued against a host restore, a context that never restored and a call that ended at
  the checkpoint. It passes on all 16
  models that roll back, with the switch unset and set, on the processor and on a card. Two deliberately broken builds
  show it bites: when a saved state leaves out the pending rows, or saves their count as 0, it fails on all 8
  architectures that take the replay.
- **The gated delta net reads its state row in place with the replay too.** The fork's fusion (C19) skips the gather of
  each sequence's state and has the kernel read the cache row itself; it had refused the replay form. Its kernel reads
  each block's part of the state before it writes it, as in the snapshot form, so the branch allows it. A new operator
  test builds the replay's graph as the model does: 129 cases pass, and Nsight Compute shows one gather fewer.
- **Flash-Next gives the same greedy replies with and without the switch.** On its v5 preset with its MTP draft, both
  requests give the same 256 token ids, the same drafted and accepted counts, with the switch unset and set, on this
  branch and on the candidate it branches from. With the switch set, the three cards hold 118, 108 and 100 MiB less
  after the load.

What is left is the speed: a pair of coding-agent runs on a P106 rig with and without the switch.

## The branch

[`pascal-p106-v5-rs-replay`](https://github.com/Cinderella-Man/miner-llama/tree/pascal-p106-v5-rs-replay), three
commits on the b12723 candidate `pascal-p106-v5-cand-b12723` (`caf27fdae`), where upstream's replay is:

| Commit | What |
|---|---|
| `24812a3b2` | the tests: `store_pend` and `store_pend_p` in `test-llama-context`, the ctest `test-llama-context-rs-replay` (every case with `LLAMA_RS_REPLAY=1`), and `GATED_DELTA_NET_STATE_ROWS` cases with the replay inputs in `test-backend-ops` |
| `6cda9a97b` | `ggml_cuda_try_gdn_state_gather_fusion` no longer refuses the replay form (`src[6]`) |
| `5a1238905` | `store_pend` compares a restored continuation with a live context bit for bit (see [the first pass](#the-first-pass)) |

With `LLAMA_RS_REPLAY` unset no graph changes: Flash-Next's replies and MiB per card are the candidate's, below. The
switch stays off by default ([switches](../../switches.md)).

## Checkpoints with pending tokens

The case `store_pend` (and `store_pend_p`, the recurrent part of the state only) runs on every random model of
`test-llama-archs -s 1` that can roll back (`n_rs_seq` 3): a 20-token prompt, a verify of four tokens, a rollback that
keeps two. Then:

1. the state is filled into a device store by the no-wait fill (C907) right after the verify's call, saved on the host,
   and filled into a second store with waiting; each store's host copy must be the host blob, byte for byte;
2. the host restore, each store's restore and the live context continue six tokens one at a time: the restores give the
   same logits bit for bit, follow the live context within the case's threshold, and the host restore continues as a
   second context that never restored, bit for bit;
3. from the checkpoint, one call of ten tokens with an in-call fill after the first four (a micro-batch of four that
   replays the two kept tokens and stays pending itself): the fill must be the state of a call that ended there, byte
   for byte, and its restore must continue as that call's restored state, bit for bit.

With the switch set, 8 of these 16 architectures take the replay (`qwen35`, `qwen35moe`, `qwen4exp` (Flash-Next's),
Clover-MoE, Kimi K3 and K3.1, GLM-5-Next, Bailing-MoE 3); the other 8 roll back by snapshots either way. Every row of
[ctx_cases.tsv](ctx_cases.tsv) has the passed, skipped and failed models of each case; the recurrent cases:

| Run | Switch | `store_pend` | `store_pend_p` | `rollback` (a host checkpoint, existing) | other store cases (`store`, `store_at`, `store_nw`, each also `_p`) | all 150 models |
|---|---|---|---|---|---|---|
| processor build | unset | 16 passed | 16 passed | 16 passed | 28 passed each | 150 passed |
| processor build | set | 16 passed | 16 passed | 16 passed | 28 passed each | 150 passed |
| a card (RTX 3090) | unset | 16 passed | 16 passed | 16 passed | 28 passed each | 150 passed |
| a card (RTX 3090) | set | 16 passed | 16 passed | 16 passed | 28 passed each | 150 passed |
| broken: pending rows not saved | unset | 16 passed | 16 passed | 16 passed | 28 passed each | 150 passed |
| broken: pending rows not saved | set | **8 failed** | **8 failed** | **8 failed** | 28 passed each | 142 passed, 8 failed |
| broken: pending count saved as 0 | unset | 16 passed | 16 passed | 16 passed | 28 passed each | 150 passed |
| broken: pending count saved as 0 | set | **8 failed** | **8 failed** | **8 failed** | 28 passed each | 142 passed, 8 failed |

The 8 failing models are the 8 replay architectures, in both broken builds ([ctx_failed.tsv](ctx_failed.tsv)). The
existing `rollback` case catches both breaks through its host checkpoint; the existing store cases catch neither. The broken builds are this branch with [mut-rows.diff](run/mut-rows.diff) or
[mut-count.diff](run/mut-count.diff) applied to `src/llama-memory-recurrent.cpp`.

The card run takes the recurrent cases only (`--test`) and runs without `GGML_SCHED_DEBUG_REALLOC=1`: with it, the card
build aborts on an unexpected graph reallocation with the switch unset and set alike, at one of the first attention-only
models, before any recurrent case. ctest runs the test on the processor, where it passes with that check on.

### The first pass

The first build (`6cda9a97b`) compared the restored continuation with the live one only within the threshold (an NMSE
of 1e-5). The build that saves the pending count as 0 then failed on 5 of the 8 replay architectures: on the other
three, replaying two tokens fewer moved the logits by an NMSE of 4.539e-12, 4.578e-12 and 5.620e-12 on these small
random models.
`5a1238905` adds the comparison with a context that never restored, bit for bit, as the existing `rollback` case does;
the table above is that build. The first pass's rows are in [ctx_cases.tsv](ctx_cases.tsv) as `cpu pass 1`.

## The state read in place

`test_gated_delta_net_state_rows_replay` builds the graph of `build_recurrent_attn_replay`: the state and the pending
k, v, gates and betas gathered from their cache rows, the gated delta net with the replay inputs, the copy of its state
into the cache row and the four copies of the new tokens' inputs into the pending rows, in the model's order. It runs at
1, 2, 3, 4, 5, 8 and 33 tokens (four pending tokens kept, as Flash-Next's MTP draft of three), with 0, 2 and 4 tokens
replayed, the state read from the row the step writes and from another cell's row, at three head shapes and at
Flash-Next's (16 key heads, 48 value heads of 128).

| Build | Fusions | `test-backend-ops -o GATED_DELTA_NET,GATED_DELTA_NET_CACHE_FUSION,GATED_DELTA_NET_STATE_ROWS` |
|---|---|---|
| this branch | on | 322/322 passed (the 129 replay cases among them) |
| this branch | `GGML_CUDA_GDN_FUSE=0` | 322/322 passed |
| the candidate `caf27fdae` | on | 193/193 passed (it has no replay case) |

Every replay case's verdict per arm is in [ops_replay_cases.tsv](ops_replay_cases.tsv). The kernels one case launches
(4 heads of 32, four tokens, two replayed, the row it writes; [ncu.tsv](ncu.tsv)): with the fusions on, three gathers
(the pending k, v, gates and betas) and one gated delta net that reads its state from the cache and writes the state and
the inputs there itself; with `GGML_CUDA_GDN_FUSE=0`, four gathers (the state too). No copy kernel runs in either:
upstream's copy fusion is not behind that switch.

## Flash-Next's replies and card memory

Flash-Next's v5 release file (UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next, its n-gram table cut into a third
shard) with its MTP draft, on its v5 preset ([settings.env](../../../release/flash-next-v5/settings.env)), the layer split
changed to the three cards (`-ts 1,1,1`) and the fork's compute-6.1-only paths forced as on a P106
([scripts/pascal_forced.sh](../../../scripts/pascal_forced.sh)). Two greedy requests each (`/completion`, temperature 0,
top-k 1, 256 tokens, no prompt cache): C947's coding request and C912's prose one.

| Load | Coding request | Prose request | Card 0 / 1 / 2 after the load (MiB) | after the requests (MiB) |
|---|---|---|---|---|
| this branch | 256 tokens, 236 drafted, 176 accepted | 256 tokens, 270 drafted, 164 accepted | 14,466 / 13,712 / 16,868 | 14,568 / 13,798 / 16,964 |
| this branch, `LLAMA_RS_REPLAY=1` | the same token ids, 236 / 176 | the same token ids, 270 / 164 | 14,348 / 13,604 / 16,768 | 14,456 / 13,692 / 16,866 |
| the candidate `caf27fdae` | the same token ids, 236 / 176 | the same token ids, 270 / 164 | 14,466 / 13,712 / 16,868 | 14,568 / 13,798 / 16,964 |
| the candidate, `LLAMA_RS_REPLAY=1` | the same token ids, 236 / 176 | the same token ids, 270 / 164 | 14,348 / 13,604 / 16,768 | 14,458 / 13,694 / 16,864 |

With the switch set, the cards hold 118, 108 and 100 MiB less after the load: each recurrent layer keeps one group of
its state rows a cell instead of four (the snapshot form's `n_rs_seq + 1`), plus the pending rows. The candidate with the switch set reads its state through the gather and this branch
reads it in place; their replies are the same token ids. [replies.tsv](replies.tsv), [memory.tsv](memory.tsv).

## Files

| File | What |
|---|---|
| [ctx_cases.tsv](ctx_cases.tsv) | every `test-llama-context` case per run: passed, skipped and failed models (both passes, both broken builds, the card) |
| [ctx_failed.tsv](ctx_failed.tsv) | the models each run failed, case by case |
| [ops.tsv](ops.tsv) | each `test-backend-ops` arm's summary |
| [ops_replay_cases.tsv](ops_replay_cases.tsv) | each replay `GATED_DELTA_NET_STATE_ROWS` case's verdict per arm |
| [ncu.tsv](ncu.tsv) | the kernels one replay case launches, fusions on and off |
| [replies.tsv](replies.tsv) | each Flash-Next load's two replies: tokens, drafted, accepted, against the branch with the switch unset |
| [memory.tsv](memory.tsv) | MiB per card after each load and after its requests |
| [run/run.sh](run/run.sh) | the run: sources, the rig tarball, the processor tests, the broken builds, the card steps |
| [run/mut-rows.diff](run/mut-rows.diff), [run/mut-count.diff](run/mut-count.diff) | the two deliberate breaks |
| [run/tables.py](run/tables.py) | the tables from the run's logs |

## Commands

On the build machine, from a folder holding `build_llamacpp_docker.sh`, `pascal_forced.sh`, the two patches and
`release/flash-next-v5/settings.env` (`REPO`); every container is labelled and runs at a low CPU share:

```bash
W=<work dir> CLONE=<llama.cpp clone holding caf27fdae> REPO=<that folder> HEAD_SHA=5a1238905f0172b5e9b8c609eeb8565f9de06f9c \
  BASE_DIR=<the candidate's unpacked TESTS=1 tarball> FN=<Flash-Next's first shard> DRAFT=<its MTP draft> \
  GPUS=0,1,2 STEPS="src rig cpu mut" GPU_STEPS="ops ctx load" bash run.sh
CTX_REALLOC=0 STEPS=none GPU_STEPS=ctx W=... bash run.sh     # the card's context run without the reallocation abort
python3 -I tables.py <work dir> <this folder>
```

The rig tarball: `scripts/build_llamacpp_docker.sh fork/pascal-p106-v5-rs-replay` with `TESTS=1`,
`EXTRA_TARGETS=test-llama-context` and `HF_UI_VERSION=b12722`; `llama.cpp-20261215-5a1238905-pascal-p106-v5-rs-replay.tar.gz`,
1,702,482,851 bytes, md5 `77c90f813ff91cf4bda2047207ece817` (`llama-server` `d15b5a480a863e0249e35cc35b03b3dd`,
`test-backend-ops` `00de0672aa324c842161692a620c3a99`); 0 AVX instructions; the same 32 build warnings as the
candidate's final build.

## Provenance and licence

The code is Miner Llama (MIT, as llama.cpp). The models of the context tests are `test-llama-archs`' random models.
Flash-Next's file is UkisAI's Swift-1.5 GSQ-RCO Q2_0 under the Swift Open License; only token counts and memory are
published here, not its replies.
