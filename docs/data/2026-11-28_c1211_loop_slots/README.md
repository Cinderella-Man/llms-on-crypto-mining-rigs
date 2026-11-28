# C1211 (Q1953): a looped model's caches on the cards of their weights

Inkling 2 Mini (llama.cpp architecture `inkling2_loop`) has 24 layers of weights, and its middle 12 layers (6 to 17)
run three times for every token. The engine gives every layer visit a cache of its own, so the model keeps 48 cache
slots, and the slots of the second and third passes (24 to 47) run the weights of layers 6 to 17. In a layer split the
engine spread all 48 slots over the cards by their number, so those 24 caches landed on later cards than the weights
they work with. This folder holds the fix (each slot on the card of the layer it runs), a check that counts what the
scheduler copies between cards for one decoded token before and after, and the checks that nothing else moves.
Registry: [Q1953](../../../quants/experiments.md); the model study: [inkling2_mini.md](../../research/notes/inkling2_mini.md).
Run on 2026-11-28 on a build machine's three RTX 3090 cards (compute 8.6), which run the rig build's compute 6.1 code
through the driver's JIT. Random weights only, no model download; nothing here is timed.

## Result in plain words

- **The fix works.** On three cards, with a random model shaped like Inkling 2 Mini, one decoded token went from 446
  graph pieces, 866 copies and 444 changes of card to 26, 228 and 24. The logits equal a single card's bit for bit,
  before and after.
- **Nothing else moves.** `test-llama-archs` over all 180 architectures gives the base's results row for row, on one
  card and on three, and the plain `inkling2` model splits and copies exactly as before.
- **On the rig's nine cards** the old placement would leave four cards without any weights; now every card holds some.
  Two ways to balance them are in: `LLAMA_LOOP_SLOTS=1` (the default) gives every card the same number of layer runs,
  `=2` the same number of layers and fewer card changes. Which is faster is a rig measurement for when the model is on a
  rig ([Q1963](../../../quants/experiments.md)).
- **Not landed in `pascal-p106-v5` and not offered upstream yet.** The check also found two more savings in the Inkling
  graph itself (each card boundary crossed three times, and the same tensors copied over and over); both are new
  registry rows ([Q1966, Q1967](../../../quants/experiments.md)).

## The change

Fork branch [`pascal-p106-v5-loop-slots`](https://github.com/Cinderella-Man/miner-llama/tree/pascal-p106-v5-loop-slots),
two commits on `pascal-p106-v5` (`2d839da1d`):

| Commit | What |
|---|---|
| `817337f9c` | `test-llama-archs --loop-slots` (the check below) and `LLAMA_TEST_ARCHS_LOOP`, which shapes the random `inkling2` fixtures like the real model; no engine change |
| `4e7fed6db` | the fix: `llama_model::layer_phys(il)`, the layer whose weights slot `il` runs (`src/llama-model.h`; `inkling2_loop` overrides it, every other model answers `il`), and the placement in `llama_model_base::load_tensors` (`src/llama-model.cpp`), behind `LLAMA_LOOP_SLOTS` |

**Why the old placement crossed cards.** `load_tensors` gives each slot a card (`dev_layer`) by walking the split
points in slot order. The weights of layer `p` are made on `dev_layer(p)`, while the cache of a slot (its keys and
values, `llama-kv-cache.cpp`, and its short-convolution state, `llama-memory-recurrent.cpp`) is made on
`dev_layer(slot)`. For slots 24 to 47 the two differ. The scheduler then runs a visit's projections and experts where
the weights are and its attention and convolution where the cache is, so each of those visits leaves its weights'
card for the cache's card and comes back. Upstream llama.cpp places the slots the same way (checked at b12839).

**`LLAMA_LOOP_SLOTS`** (read when a model loads):

| Value | Placement |
|---|---|
| `1` (default) | every slot on the card of the layer it runs; the split is taken over the 24 layers of weights, each counting one unit per slot it serves (a repeated layer three), so `-ts`, the default split and `-ngl` count the same 49 units as before (48 slots and the output) and every card gets the same share of layer runs |
| `2` | the same slot placement, every layer of weights counting the same: every card gets the same number of layers |
| `0` | by slot number, as upstream |

A model without repeated slots is placed by number whatever the value (the new code runs only when `layer_phys`
differs from the slot number somewhere). When it acts, the loader logs one line with the layers and slots on each
card, for example `load_tensors: 48 cache slots on the devices of the 24 layers they run (LLAMA_LOOP_SLOTS=1): CUDA0:
layers 0-9 (18 slots), CUDA1: layers 10-14 (15 slots), CUDA2: layers 15-23 (15 slots)`.

## Copies and card changes for one decoded token

`test-llama-archs --loop-slots -s 42` loads the model on the three cards in a layer split with equal shares (as
`-ts 1,1,1`) and on the first card alone, reads a 16-token prompt, then decodes 4 tokens one at a time. For the
one-token decode it reads the scheduler's assignment from `GGML_SCHED_DEBUG=1` (one line per graph split: its card
and the tensors copied into it). **Splits** are those graph pieces, **copies** the tensors copied into them (from the
host or another card), **card changes** two splits in a row on different cards. The random model has Inkling 2 Mini's
shape (`LLAMA_TEST_ARCHS_LOOP=24,6,18,3,6`: 24 layers, layers 6 to 17 run three times, blocks of 6 layers whose last
has global attention) at small widths (128 wide, 4 experts). `inkling2` is the same model without the loop, the
control. "Test only" is the base's engine with the check (`817337f9c`, so its placement is upstream's whatever the
switch says); "branch" adds the fix ([loop_slots.tsv](loop_slots.tsv); every split and copy by name in
[loop_slots_splits.txt](loop_slots_splits.txt)):

| Build | Model | `LLAMA_LOOP_SLOTS` | Splits | Copies | Card changes | Logits of the prompt and the 4 tokens |
|---|---|---|---:|---:|---:|---|
| either, first card alone | `inkling2_loop` | unset | 2 | 12 | 0 | the reference |
| test only | `inkling2_loop` | `0`, `1` and `2` | 446 | 866 | 444 | the reference's, bit for bit |
| branch | `inkling2_loop` | `0` | 446 | 866 | 444 | the reference's, bit for bit |
| branch | `inkling2_loop` | `1` (default) | **26** | **228** | **24** | the reference's, bit for bit |
| branch | `inkling2_loop` | `2` | **26** | **236** | **24** | the reference's, bit for bit |
| either, first card alone | `inkling2` | unset | 2 | 12 | 0 | the reference |
| test only and branch | `inkling2` | `0`, `1` and `2` | 8 | 112 | 6 | the reference's, bit for bit |

The cards the loader chose, from its log: by index layers 0 to 16 sit on the first card, 17 to 23 on the second, and
the third holds only caches (slots 32 to 47) and the output head; with `1` the first card holds layers 0 to 9 (18
slots), the second 10 to 14 (15), the third 15 to 23 (15); with `2` layers 0 to 7 (12 slots), 8 to 16 (27) and 17 to 23
(9). With the small fixture (3 layers, the middle one run twice) the same check gives 24 splits, 64 copies and 22 card
changes by index against 6, 27 and 4 with the fix (the control 6, 24 and 4), again with the single card's logits bit
for bit.

**What is left after the fix** is in the Inkling graph itself, the same in the plain model:

- **Each card boundary is crossed three times** (A → B → A → B): the next card's first layer reads its convolution
  state, an input-only gather, before the previous card has finished, and the weightless ops that follow go back to
  the card that holds the earlier blocks. The 8 boundaries of a token on three cards (prelude and first pass over all
  three, the jumps back for the second and third passes, the coda) give the 24 changes; the plain model's 2
  boundaries give its 6. Registry [Q1966](../../../quants/experiments.md).
- **Every layer copies the earlier blocks' outputs again.** Each layer mixes the outputs of the earlier 6-layer blocks
  into its input through reshapes of its own, and the scheduler copies each reshaped view on its own: the fix's 228
  copies are 76 distinct tensors per split (the plain model's 112 are 36). Registry [Q1967](../../../quants/experiments.md).

## What it means on the rig's nine cards

[run/placement.py](run/placement.py) repeats the loader's placement for Inkling 2 Mini's shape on equal shares, with
no card ([placement.tsv](placement.tsv)); on three cards it gives the layers and slots the loader logged above, card for
card. Memory is est. for Unsloth's UD-Q4_K_XL at 131,072 tokens with an F16 cache, from the
[research note](../../research/notes/inkling2_mini.md)'s figures: its 16.42 GiB of weights spread evenly over the 24
layers, 512 MiB for each global-attention slot (layers 5, 11, 17 and 23), 5 MiB for each local one, no compute
buffers. Per card, first to ninth:

| `LLAMA_LOOP_SLOTS` | Layers of weights | Cache slots | est. GiB |
|---|---|---|---|
| `0` (by index) | 6, 5, 6, 5, 2, 0, 0, 0, 0 | 6, 5, 6, 5, 6, 5, 6, 5, 4 | 4.63, 3.45, 4.63, 3.94, 1.89, 0.52, 0.52, 0.52, 0.51 |
| `1` | 6, 2, 2, 1, 2, 2, 2, 3, 4 | 6, 6, 6, 3, 6, 6, 6, 5, 4 | 4.63, 1.40, 1.40, 0.70, 2.88, 1.40, 1.40, 3.56, 3.25 |
| `2` | 3, 3, 2, 3, 3, 3, 2, 3, 2 | 3, 3, 6, 9, 9, 9, 4, 3, 2 | 2.07, 2.56, 1.40, 2.10, 3.58, 2.10, 2.87, 2.07, 1.87 |

- **By index, four of the nine cards hold no weights** and the first five hold them all, so a larger file packs badly
  and the cards that do the work change on almost every repeated visit.
- **`1` gives every card the same number of layer runs** (the prompt pipeline's balance), at the cost of uneven
  memory: a card with one repeated layer (the fourth: layer 10) holds 0.70 GiB, the first 4.63.
- **`2` packs the weights evenly** and puts the 12 repeated layers on fewer cards: in the script's simple count (each
  visit runs on its weights' card, then its cache's, then its weights' again) a token changes cards 18 times with `2`,
  22 with `1` and 59 by index. The real graph changes more often than this count (on three cards the check above
  measured 444, 24 and 24 where the script counts 54, 8 and 8): its card-boundary bounce triples each boundary
  (Q1966). Which of `1` and `2` is faster on the rig is registry [Q1963](../../../quants/experiments.md), an
  agent check once the model runs there.

## Nothing else moves

`test-llama-archs -s 42` over every model the tree knows (180 architectures), each model in its own process, on the
first card alone and on all three. Its configurations: each card alone, the CPU, llama.cpp's tensor split over the
cards ("Meta"), and for the models that have them the host-expert and MoE-cache layer splits. Each row is one model,
configuration and kind (dense or MoE), with its NMSE against the CPU, the save-and-reload check and the mixed-batch
check ([archs_compare.tsv](archs_compare.tsv), [archs_diff.txt](archs_diff.txt), each run's table in
`archs-<run>-<cards>.txt`):

| Cards | Base `2d839da1d` | Branch | Rows the same | Rows that differ |
|---|---|---|---:|---:|
| one | 737 rows; 179 of 180 models exit 0 | 737 rows; 179 of 180 | 737 | 0 |
| three | 1,108 rows; 179 of 180 | 1,108 rows; 179 of 180 | 1,108 | 0 |
| three, the branch with `LLAMA_LOOP_SLOTS=0` | 1,108 rows; 179 of 180 | 1,108 rows; 179 of 180 | 1,108 | 0 |

- **The one model that does not exit 0 is `qwen4exp`, in both builds alike:** its tensor-split row stops at
  `GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN)` in `ggml-backend-meta.cpp`, as registry
  [Q877](../../../quants/experiments.md) found (the fork's fused GDN operation has no tensor-split rule; the rigs split
  by layer). Run as one process over every model, the test stops there for all the models after it, which is why each
  model runs on its own here. Earlier landings ran it on the CPU (`-b CPU`), which has no tensor-split row.
- **This test has no layer split over several cards for `inkling2_loop`** (its rows are single cards and the tensor
  split); that is what `--loop-slots` adds.
- **The build:** the branch's rig tarball (`TESTS=1`, every check tool) has the base's 4 compiler warning lines and no
  new one, 0 AVX instructions and GLIBC_2.38 as its newest glibc symbol; `llama.cpp-20261128-4e7fed6db-pascal-p106-v5-loop-slots.tar.gz`,
  1,627,002,333 bytes, md5 `45c8513cafc187d05116c7a439fe3296`.

## Commands

The check alone, on any machine with two or more NVIDIA cards, from a build of the branch with `TESTS=1`:

```bash
LLAMA_TEST_ARCHS_LOOP=24,6,18,3,6 test-llama-archs --loop-slots -s 42
```

Everything here, on a machine with three NVIDIA cards and Docker (the `nvidia/cuda:12.9.2-devel-ubuntu24.04` image),
with the base's `TESTS=1` rig build and a llama.cpp clone that holds the base (with the fork's refs) readable at the
same paths inside containers:

```bash
export W=<work folder on a bulk disk> SEED=<llama.cpp clone> BASE=<2d839da1d rig build> REPO=<a copy of this repository>
bash run/run.sh
```

[run/run.sh](run/run.sh) builds the branch's rig tarball and the test-only build (`scripts/build_llamacpp_docker.sh`,
`TESTS=1`), runs both checks and writes the tables with [run/tables.py](run/tables.py); `STEPS=` and `GPU_STEPS=`
pick steps (an empty value runs none of that kind). The placement table: `python3 -I run/placement.py 3 9 >
placement.tsv`.

## Files

| File | What |
|---|---|
| [loop_slots.tsv](loop_slots.tsv) | `--loop-slots`: every load's splits, copies, card changes and logits verdict, both builds, both fixtures |
| [loop_slots_splits.txt](loop_slots_splits.txt) | each load's placement line and its one-token decode's splits: card, copies and the copied tensors' names |
| [placement.tsv](placement.tsv) | the placement worked out for 3 and 9 cards: layers, slots, layer runs and est. memory per card, card changes per token in the simple count |
| [archs_compare.tsv](archs_compare.tsv) | `test-llama-archs` over every model: rows the same and rows that differ, base against branch |
| [archs_diff.txt](archs_diff.txt) | the rows that differ, both versions |
| `archs-<run>-<cards>.txt` | each run's table (base, branch, and the branch with `LLAMA_LOOP_SLOTS=0`; one card or three) |
| [run/run.sh](run/run.sh), [run/tables.py](run/tables.py), [run/placement.py](run/placement.py) | the scripts above |

## Provenance and licence

All weights are random (`test-llama-archs`' fixtures, seed 42); no model file was read. The fork is llama.cpp's code
under its MIT licence. The tables are this project's own output.
