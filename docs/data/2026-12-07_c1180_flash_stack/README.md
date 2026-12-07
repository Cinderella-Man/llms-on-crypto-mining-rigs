# Do Flash-Next's v5 lines that change the numbers add up? (C1180, Q1916, the Flash-Next half; 2026-12-07)

**Result: they add up as their single checks said, with no measurable cost.** With all of them on, the preset's 2-bit
file is no further from Swift-1.5's Q8_0 than with all of them off, in each of three ways of reading agent text (long
prompt calls, short calls under the taper, four-token verify calls). Together they move the next-token numbers by
about what one change of summation order does, and repeated loads give the same bits.

- **Against the Q8_0, over 12 stretches of 8,192 tokens** (49,140 scored tokens), the full preset's KL divergence
  minus the plain engine's, stretch by stretch: **−0.000280 ± 0.002003** (long calls, t −0.14), **+0.002130 ±
  0.001974** (short calls, t 1.08) and **+0.000210 ± 0.001674** (four-token calls, t 0.13). The file's own distance is
  0.285048 (plain engine, long calls). The repeats of both arms gave the same figures to every printed digit (spread 0),
  so the rule turned on the stretches' error, which no difference passed. The check would have seen a cost from KLD
  est. 0.0060, 0.0059 and 0.0050 (three standard errors), about 2 % of the file's distance.
- **The top token and perplexity agree:** the full preset agrees with the Q8_0's top token on 90.584 %, 90.682 % and
  90.661 % of tokens against the plain engine's 90.641 %, 90.641 % and 90.639 %; per stretch its ln PPL ratio differs
  by +0.000670 ± 0.001378, −0.000910 ± 0.001216 and +0.000080 ± 0.000954. Each sign changes between readings.
- **The stack's own movement**, the full preset against the plain engine's own logits on the same stretches: KLD
  **0.005160** (long calls, same top token 98.698 %), **0.004584** (short calls, 98.742 %) and **0.006228** (four-token
  calls, 98.466 %). For scale, the taper alone moved Flash-Next by 0.012663 in its own check
  ([FN95](../2026-11-16_fn95_flashnext_taper_kld/README.md), on a P106 and 512-token stretches) and `cuts=1` alone by
  0.004828 ([C981](../2026-11-25_c981_cuts1_flash_kld/README.md)): other cards and calls, so a size, not a pairing.
- **Over a window of 65,536 tokens** (positions 32,768–65,535, long calls) the movement is larger: KLD **0.021679**,
  same top token 98.172 %, perplexity +0.18 % against the plain engine's repeat. No Q8_0 reference exists at this
  length (the Q8_0 needs 188 GB of card and host memory), so the window says how far the stack moves the numbers at
  depth, not whether it moves them away from the reference; its median token KLD is 0.000029 and its 99.9th
  percentile 3.95, so a few tokens carry it. A reference that fits at that length is [Q1981](../../../quants/experiments.md)'s question.

## What was asked

Flash-Next's v5 preset ([release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env)) carries one
line that rounds numbers on purpose (`[lossy]`: the residual crosses each card boundary in 8 bits, `LLAMA_HOP_CAST=q8_0`)
and eleven that sum the same arithmetic in another order (`[order]`: kernel choices, sparse attention settings, the
micro-batch size, the prompt taper), tagged in [docs/reply_effects.md](../../reply_effects.md). Each passed its own
check alone; they had never been measured together. This check loads the preset's file, UkisAI's Swift-1.5 GSQ-RCO
Q2_0, with the whole preset (arm **a**) and with every `[lossy]` and `[order]` line set back to what the engine does
without it (arm **b**), and scores both against Swift-1.5's Q8_0 on the same agent text. If the stack cost quality,
arm a would sit further from the Q8_0 than arm b. Registry row Q1916 in
[quants/experiments.md](../../../quants/experiments.md); the Ornith-1.5-122B half of Q1916 is not part of this folder.
It is a correctness and quality check on three RTX 3090s through the rig build's compute 6.1 PTX; no time here means
anything for a P106.

## What ran

| | |
|---|---|
| Build | Miner Llama `pascal-p106-v5` at `2d839da1d` (rig tarball `llama.cpp-20261125-2d839da1d-pascal-p106-v5-land-batch3.tar.gz`, md5 `7d774f05c29460a6993b19d38796047c`; its `llama-perplexity` md5 `8ebeab4e6ab839cfff0454625fb6db0b`), the build every switch of the preset is in: the hop chunks and the mailbox (`GGML_CUDA_HOP_CHUNKS`, `GGML_CUDA_HOP_MAILBOX`) are settings of the card-to-card copy that this build already has, and move no number. Its GPU code is sm_61 machine code and compute 6.1 PTX only, so a newer card runs the PTX |
| Model | Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next, all three shards (10,998,979,680, 26,750,834,816 and 28,800,138,432 bytes; shard 3, the n-gram table, md5 `98ce140e641bc5d68af9f31df0f1c048`, as in [FN2](../2026-11-03_flash_next_quality/README.md)), read from an NVMe disk |
| Reference | Swift-1.5's Q8_0 (UkisAI's), its logits on the 12 stretches below, written by the quality chain's FN1b ([2026-11-03_flash_next_quality](../2026-11-03_flash_next_quality/README.md); 24,405,675,956 bytes, reference perplexity 1.679403 as read here). FN2 measured this file against the same reference: KLD 0.285104 |
| Text | the held-out agent sessions of [2026-10-27_ornith_kld](../2026-10-27_ornith_kld/README.md) (`agent-heldout.txt`, 4,157,046 B, md5 `f25e8e0ba6688053522b8f1b486aedf5`); the reference holds its first 98,304 tokens, and every arm reads those tokens |
| Stretches | 12 of 8,192 tokens (`-c 8192`), each its own context, scored on positions 4,096–8,191: 49,140 scored tokens. One window of 65,536 tokens (`-c 65536 --chunks 1`, the text's first 65,536 tokens), scored on positions 32,768–65,535 (32,767 tokens) |
| As a P106 runs it | each arm's variables plus `$(pascal_force_preset "<its variables>")` from [scripts/pascal_forced.sh](../../../scripts/pascal_forced.sh), as in [C1103](../2026-11-26_c1103_kdp_quality/README.md): the fork's compute 6.1 paths at `2` with a P106-090's launch shapes, `LLAMA_NO_MOE_DOWN_RESCALE=tg`, cuBLAS in F32 without TF32. Each arm's forced set is made from its own list, so arm b's sparse attention stays off. Every arm logs at `-lv 4` (log level only) |
| Cards | three RTX 3090 (compute 8.6), one container per load that sees only those cards, `-ngl 99 -fit off --no-host -ts 1,1,1`; the CUDA preflight before each pass |
| Time | 2026-12-07 20:00–21:14, 26 loads, every one exit 0; each load's start and end in [runs.tsv](runs.tsv) |

### The lines, and what `llama-perplexity` reaches

`llama-perplexity` reads the text in calls of `-b` tokens. A preset line acts only on calls of a certain kind, so the
text is read three ways. The call size is the workload's, the same in both arms; the micro-batches are each arm's.

| Reading | Calls | What it stands for | Arm a | Arm b |
|---|---|---|---|---|
| **L** | 4,096 (a) and 2,048 (b) tokens | a long prompt, over the taper's 1,400 | `-b 4096 -ub 256` (the preset) | `-b 2048 -ub 512` (llama.cpp's defaults) |
| **S** | 1,024 tokens | an agent turn's new text, under the taper's 1,400 | the taper: micro-batches of 64 | `-ub 512`: two micro-batches |
| **V** | 4 tokens | a verify pass (three drafted tokens and one) | `-b 4 -ub 4` | `-b 4 -ub 4` |

| Preset line | Tag | Arm b | Reached in |
|---|---|---|---|
| `LLAMA_HOP_CAST=q8_0` | `[lossy]` | unset (F32 hops) | L, S, V and the window. On three cards the cast is put before layers 6, 12, 18, 24, 29, 35, 40 and 46 (`LLAMA_HOP_CAST_AT`): the rig's eight card boundaries at the preset's `-ts 6,6,6,6,5,6,5,6,3`, as the rig logs them. So arm a crosses eight 8-bit casts, as on nine P106s |
| `-b 4096 -ub 256` | `[order]` | `-b 2048 -ub 512` | L and the window; in S the calls the taper leaves (below) |
| `--ubatch-taper short=1400:64,cuts=1` | `[order]` | off | S (as `LLAMA_UBATCH_TAPER`; it changes only calls of up to 1,400 tokens that start on idle cards). `cuts=1` acts only where the server cuts a call at a checkpoint: not reached |
| `GGML_CUDA_FATTN_SPARSE_PASCAL=1`, `_PROMPT=1` | `[order]` | unset (off) | S: prompt micro-batches of up to 128 tokens on the sparse attention kernel; V: the sparse decode kernel |
| `GGML_CUDA_FATTN_SPARSE_PASCAL_MIN_RATIO=0.45`, `_NSM=10` | `[order]` | unset | V: a four-token pass takes the sparse kernel from a cache of 3,840 cells, split as the preset says |
| `GGML_CUDA_MMVQ_PASCAL_KCOL_SMEM=32768`, `_KCOL_TABLE=0`, `_KCOL_EXACT=1` | `[order]` | unset | V: the products of 2 to 8 tokens |
| the run line's `-fa on` and `-bs` | `[order]` | `-fa auto`, which resolves to flash attention on (logged), so the same | `-bs` (sampling on the cards) does not act in `llama-perplexity` |
| `--ctx-checkpoints-incall` | `[order]` | — | the server's checkpoints only: not reached |
| `LLAMA_SERVER_TEXT_REUSE=1` | `[input]` | kept in both | the server's multi-turn use only: named, not run |

Every `[same]` and `[draft]` line stays in both arms. Arm b's list is the preset's `PRESET_ENV` without every name
whose line is tagged `[lossy]` or `[order]`, read from the tags by [run/run.sh](run/run.sh): 8 names.

**Two ways the readings differ from a server's, both in arm a and both logged:**
- **In S the taper read 48 of the 96 calls in micro-batches of 64.** Its `short` rule takes a call that starts on idle
  cards, and `llama-perplexity` does not wait after a call whose logits it does not read, so the calls after one
  without outputs started while it ran and stayed at the preset's 256. In every stretch, calls 1, 6, 7 and 8
  (positions 0–1,023 and 5,120–8,191) were read in 64s and calls 2 to 5 (1,024–5,119) in 256s
  ([checks.tsv](checks.tsv)): three quarters of the scored tokens went through the taper. A server waits between
  turns, so it tapers every short call.
- **The sparse kernel's gate.** `pascal_force_preset` raises the preset's `GGML_CUDA_FATTN_SPARSE_PASCAL=1` to `2`.
  Mode 1 already runs on these cards with the rig build (it has no Turing code), and mode 2 drops the kernel's
  `_MIN_RATIO` and `_PROMPT_MIN_RATIO` gates, so it takes every call at any cache size. In L, S and the window arm a ran
  with that 2: in S the sparse kernel took every 64-token micro-batch, also those a P106 leaves to the dense kernel
  while the cache is smaller than the cells a layer keeps, a larger change than the rig makes. V, whose
  `_MIN_RATIO=0.45` is the line under test, ran with the preset's own 1 (the last of three settings `docker run`
  passes; Docker keeps the last, checked). The forced set's raise is [Q1980](../../../quants/experiments.md).

### The passes

| Pass | Reference | Arms | What it gives |
|---|---|---|---|
| L, S, V | the Q8_0 | b, a, b2, a2 (b2 and a2: b and a loaded again) | how far each arm is from the Q8_0, stretch by stretch, and the repeats' spread |
| Ld, Sd, Vd | arm b's own logits (b writes them) | a | the stack's own movement at 8,192 tokens |
| W | arm b's own logits (long calls) | a, b2, a2 | the stack's own movement at 65,536 tokens and the floor |

V and Vd were added after the first five passes, once those had shown a load takes minutes, not the half hour the first
attempt suggested (below); V is read by the rule fixed for L and S.

## The rule (fixed before the run)

In L and S (and V), for each stretch i, D_i = KLD(a)_i − KLD(b)_i against the Q8_0; the mean over the 12 stretches,
SE = sd/√12, t = mean/SE; the repeats' spread s = the larger of |mean KLD(a2) − mean KLD(a)| and
|mean KLD(b2) − mean KLD(b)|. **The stack costs quality in that reading when the mean of D is above s and t ≥ 3**;
otherwise the lines add up as their single checks said, with no measurable cost. The repeats alone cannot be the
yardstick for a difference between two settings: a repeat of one setting can give the same bits while any change of
order moves every stretch by rounding, which has no direction, so the stretches' own error is the second condition.
Top-token disagreement and the ln PPL ratio are reported in the same form and do not decide. Ld, Sd, Vd and W are
sizes, reported without a rule. Validity: every arm of a pass reads one reference perplexity; arm a's logs name the
cast before the eight layers and the taper, arm b's neither; the self-written references read the same tokens as the
Q8_0 reference ([run/tokens_check.py](run/tokens_check.py)).

**How it came out** ([verdict.tsv](verdict.tsv)): no reading shows a cost (t −0.14, 1.08 and 0.13, the spread 0);
every pass read one reference perplexity (1.679403); every arm a named the cast before layers
6,12,18,24,29,35,40,46 and the taper, no arm b either; the references written in Ld, Sd, Vd and W read the Q8_0
reference's tokens ([tokens_check.txt](tokens_check.txt)).

## The result

### Against the Q8_0, over the 12 stretches

Each arm against Swift-1.5's Q8_0, 49,140 scored tokens ([kld.tsv](kld.tsv)). The ± in this table treats neighbouring
tokens as independent; the paired table below has the errors that hold.

| Reading | Arm | Mean KLD | Same top token | ln PPL ratio | 99th percentile KLD | Median KLD | Perplexity (reference 1.679403) |
|---|---|---|---|---|---|---|---|
| L | b: plain | 0.285048 ± 0.005542 | 90.641 ± 0.131 % | −0.054299 ± 0.004625 | 6.373785 | 0.001900 | 1.590645 |
| L | a: the preset | **0.284769 ± 0.005501** | 90.584 ± 0.132 % | −0.053626 ± 0.004625 | 6.328769 | 0.001944 | 1.591716 |
| S | b | 0.285048 ± 0.005542 | 90.641 ± 0.131 % | −0.054299 ± 0.004625 | 6.373785 | 0.001900 | 1.590645 |
| S | a | **0.287180 ± 0.005581** | 90.682 ± 0.131 % | −0.055209 ± 0.004653 | 6.500765 | 0.001907 | 1.589198 |
| V | b | 0.285016 ± 0.005528 | 90.639 ± 0.131 % | −0.053230 ± 0.004628 | 6.386730 | 0.001922 | 1.592346 |
| V | a | **0.285228 ± 0.005535** | 90.661 ± 0.131 % | −0.053152 ± 0.004618 | 6.318996 | 0.001941 | 1.592471 |

The repeats b2 and a2 gave every figure of b and a again, in every reading and every stretch. Arm b reads the same
numbers in L and S: with micro-batches of 512, calls of 2,048 and 1,024 tokens cut the text into the same pieces.
The Q2_0 file reads a lower perplexity than its Q8_0 on this agent text, as FN2 found (5.25 % lower).

### The stack's cost, per stretch

Mean over the 12 stretches ± the standard error across stretches, and t ([paired.tsv](paired.tsv)):

| Reading | a − b: KLD | t | Top token differs (points) | t | ln PPL ratio | t | Repeats' spread | Verdict |
|---|---|---:|---|---:|---|---:|---|---|
| L | **−0.000280 ± 0.002003** | −0.14 | +0.057 ± 0.052 | 1.09 | +0.00067 ± 0.00138 | 0.49 | 0 | no measurable cost |
| S | **+0.002130 ± 0.001974** | 1.08 | −0.041 ± 0.040 | −1.02 | −0.00091 ± 0.00122 | −0.75 | 0 | no measurable cost |
| V | **+0.000210 ± 0.001674** | 0.13 | −0.022 ± 0.039 | −0.56 | +0.00008 ± 0.00095 | 0.08 | 0 | no measurable cost |

### Stretch by stretch

Each stretch's KLD against the Q8_0 ([chunks.tsv](chunks.tsv)); D = a − b:

| Stretch | L: b | L: D | S: D | V: b | V: D |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.29545 | +0.00954 | +0.01065 | 0.29887 | +0.00634 |
| 2 | 0.58623 | +0.00204 | +0.01885 | 0.59667 | −0.00918 |
| 3 | 0.30863 | −0.01524 | −0.00289 | 0.30536 | −0.00688 |
| 4 | 0.69057 | −0.01038 | +0.00059 | 0.68218 | +0.01344 |
| 5 | 0.08292 | −0.00091 | +0.00035 | 0.08302 | −0.00057 |
| 6 | 0.12708 | −0.00053 | −0.00103 | 0.12598 | +0.00249 |
| 7 | 0.26833 | +0.00925 | +0.00575 | 0.27777 | −0.00256 |
| 8 | 0.13751 | +0.00103 | +0.00117 | 0.13743 | +0.00084 |
| 9 | 0.12912 | −0.00020 | +0.00022 | 0.12891 | +0.00112 |
| 10 | 0.14856 | −0.00020 | −0.00066 | 0.14871 | −0.00134 |
| 11 | 0.08648 | −0.00045 | +0.00000 | 0.08544 | −0.00007 |
| 12 | 0.55972 | +0.00269 | −0.00744 | 0.54990 | −0.00111 |

The stretches' own distances from the Q8_0 go from 0.08292 (stretch 5) to 0.69057 (stretch 4), and the larger they are,
the larger D is either way: rounding moves a token most where the file is already far from the reference. D changes sign between readings
on 7 of the 12 stretches.

### The stack's own movement

Arm a against arm b's own logits ([kld.tsv](kld.tsv)):

| Pass | Scored tokens | Mean KLD | Same top token | 99th percentile | Median | ln PPL ratio |
|---|---:|---|---|---|---|---|
| Ld: long calls, 12 × 8,192 | 49,140 | **0.005160 ± 0.000263** | 98.698 ± 0.051 % | 0.073020 | 0.000044 | +0.001131 ± 0.000623 |
| Sd: short calls, 12 × 8,192 | 49,140 | **0.004584 ± 0.000214** | 98.742 ± 0.050 % | 0.068567 | 0.000041 | −0.000452 ± 0.000613 |
| Vd: four-token calls, 12 × 8,192 | 49,140 | **0.006228 ± 0.000344** | 98.466 ± 0.055 % | 0.086641 | 0.000059 | +0.000531 ± 0.000726 |
| W: long calls, 65,536 | 32,767 | **0.021679 ± 0.001483** | 98.172 ± 0.074 % | 0.328055 | 0.000029 | +0.002067 ± 0.001730 |
| W: b2, the floor | 32,767 | 0.000000 | 100.000 % | 0.000034 | 0.000000 | +0.000241 ± 0.000124 |

A reference written by `llama-perplexity` stores each log-probability in 16 bits, so the repeat reads perplexity
+0.000241 above it while giving every top token and KLD 0; arm a against that repeat is +0.001826 in ln PPL ratio at
the window. Per stretch, Ld's KLD is 0.005160 ± 0.001353, Sd's 0.004580 ± 0.001083 and Vd's 0.006230 ± 0.001470: the same size
in all three readings.

### What the tables say

- **The lines add up as their single checks said.** In none of the three readings is the full preset further from the
  Q8_0 than the plain engine beyond the stretches' error, and the top token and perplexity lean either way. The one
  lossy line, eight 8-bit casts of the residual, is in all three readings, and the nine order lines reached here add
  no direction to it.
- **Together they move the numbers about as much as one reordering does.** At 8,192 tokens the stack's movement is
  0.005160, 0.004584 and 0.006228 in the three readings, below the taper's own 0.012663 in FN95 (measured on a P106 on
  512-token stretches, so the comparison is of sizes only). Several reorderings give another rounding, not a sum of
  errors, as [docs/reply_effects.md](../../reply_effects.md) estimated.
- **At 65,536 tokens the movement is four times larger, with no reference to give it a direction.** It is carried by
  a few tokens (the median token moves by 0.000029). Whether the stack drifts from the reference over a long context,
  or only rounds differently there, needs a reference that fits at that length: Q1981.
- **Repeats on these cards are the same bits for Flash-Next.** Every repeat gave every figure again, the window's
  b2 included; Q1902 asked whether a prompt pass varies from run to run on the 3090s, and for Flash-Next under this
  forced set it does not.

**Limits.** These cards run the fork's kernels through the compute 6.1 PTX with a P106-090's launch shapes, and cuBLAS
as on a P106; one choice is still not a P106's: a dense quantized product of 64 or more tokens goes to cuBLAS on F16
copies of the weights here and to MMQ on a P106 ([Q1901](../../../quants/experiments.md)); both arms share it. Three
cards carry the eight casts at the rig's layers, but not the rig's card-to-card copies, which change no number. The
taper's reading and the sparse kernel's mode in arm a differ from a server's as described above. `cuts=1`,
`--ctx-checkpoints-incall`, `-bs` and text reuse act only in the server and were not run. One window at 65,536, with
the plain engine as its reference. Each verdict rests on 12 stretches of one agent text.

## The first attempt

The first load, at 19:34, read its first stretch in 171.09 s and kept the cards at 0 % (34 minutes a load). The
model's folder had moved to a hard disk, and the n-gram table (shard 3, 27.5 GB, read lazily as tokens need its rows)
was read in 4 KB pieces from it: 337 reads a second, the disk 99.5 % busy, 1.4 MB/s. The run was stopped, the three
shards and the Q8_0 reference were copied to an NVMe disk (rate-limited), and the passes above ran from there at
10.86 s a stretch. The first stretch's figures were the same in both attempts (KLD 0.29545, same top token 90.501 %).
On a machine where the model sits on a hard disk, put it on a fast disk first.

## Files

| File | What |
|---|---|
| [verdict.tsv](verdict.tsv) | the rule per reading (the value, the spread, the result) and every validity check |
| [paired.tsv](paired.tsv) | every form per pass: each arm alone, a − b, a2 − a, b2 − b and a2 − b2 in KLD, top-token disagreement and ln PPL ratio, with the standard error across stretches and t |
| [kld.tsv](kld.tsv) | per pass and arm: scored tokens, mean KLD ± SE, same top token ± SE, the KLD's maximum, 99.9th, 99th and 90th percentiles and median, RMS of the probability change, both perplexities and their mean log-ratio ± SE |
| [chunks.tsv](chunks.tsv) | each stretch's own ln PPL ratio, KLD and same top token, per pass and arm |
| [checks.tsv](checks.tsv) | per load: the hop cast and taper lines, flash attention as set and as resolved, `-b`, `-ub`, and the taper's plan for each call |
| [runs.tsv](runs.tsv) | every load: pass, arm, context, `-ub`, exit status, start and end |
| [tokens_check.txt](tokens_check.txt) | the self-written references against the Q8_0 reference's tokens |
| [run/run.sh](run/run.sh) | the passes, each arm's settings built from the preset file and its tags |
| [run/kld_depth.sh](run/kld_depth.sh) | C976's driver, unchanged (md5 `68dceb3dd6f1a7e8e55696cabe0a0a49`) |
| [run/c1180_table.py](run/c1180_table.py) | the tables and the rule from the logs |
| [run/tokens_check.py](run/tokens_check.py) | the token check of the references |

## Commands

On a build machine with Docker and three free cards (`W` a work folder on a fast disk with ~110 GB free: the
self-written references are 24 GB at 8,192 and 16 GB at 65,536; the bin folder unpacked from the rig tarball; the
model's three shards and the Q8_0 reference on a fast disk), from this folder, with
[scripts/pascal_forced.sh](../../../scripts/pascal_forced.sh) and the preset file copied beside `run.sh` when `run/` is
copied elsewhere:

```bash
export WORK=$W BIN=<2d839da1d tarball>/bin GPUS=0,1,2 \
  MODEL=<Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf> TEXT=<agent-heldout.txt> \
  Q8_BASE=<FN1b's base.agent.kld> PRESET_FILE=<release/flash-next-v5/settings.env> \
  MOUNTS="<the folders of the build, model, reference and text>" \
  DOCKER_ARGS="--label <job>=1 --cpu-shares=256" PREFLIGHT=<a CUDA check of the cards, optional>
PASSES= bash run/run.sh                                                  # prints each arm's settings, runs nothing
setsid -f nohup bash run/run.sh > $W/driver.log 2>&1 < /dev/null         # L S W Ld Sd; $W/DONE at the end
PASSES="V Vd" setsid -f nohup bash run/run.sh > $W/driver.V.log 2>&1 < /dev/null   # once $W/DONE exists again
# once both have ended:
python3 -I run/tokens_check.py <base.agent.kld> $W/Ld/base.8192.kld $W/Sd/base.8192.kld $W/Vd/base.8192.kld \
  $W/W/base.65536.kld > tokens_check.txt
python3 -I run/c1180_table.py $W .
```

The default passes ran from 20:00 to 20:32 and V and Vd from 20:33 to 21:14 ([runs.tsv](runs.tsv)). The references
were removed after the tables were written. `run/run.sh` is the script as it stands after V and Vd were added; the
lines those added change nothing in the first five passes.

## Provenance and licence

- **Model:** Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next by UkisAI
  ([ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF));
  the reference is UkisAI's Q8_0 of Swift-1.5 ([FN2](../2026-11-03_flash_next_quality/README.md) has the revision and
  checks).
- **Text:** the held-out agent sessions' text of [2026-10-27_ornith_kld](../2026-10-27_ornith_kld/README.md); used for
  measurement only, not republished here.
- **This folder:** the tables hold only scores and statistics; tables and scripts are under this repository's licence.
