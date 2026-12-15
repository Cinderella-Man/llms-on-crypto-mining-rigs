# What do 8-bit hyper-connections cost Flash-Next's v5 file? (C1237, Q1986; 2026-12-15)

**Result: no measurable cost.** With v5's engine and preset as a P106 runs them, the file whose hyper-connection
projections are in 8 bits (Q8_0) and whose router is in F16 is no further from Swift-1.5's Q8_0 than the file the
preset serves (BF16 projections, F32 router), beyond the stretches' error, whether the agent text is read as long
prompts, short turns or four-token verify passes. The 8-bit file was made again by FN17's method and came out byte for
byte as FN17's. Whether it speeds an agent up on nine P106s is the rig's question (R263).

- **Against the Q8_0, over 12 stretches of 8,192 tokens** (49,140 scored tokens), the 8-bit file's KL divergence
  minus the unmodified file's, stretch by stretch: **+0.003820 ± 0.002091** (long calls, t 1.83), **+0.004150 ±
  0.003541** (short calls, t 1.17) and **+0.002410 ± 0.004277** (four-token calls, t 0.56). That is +1.34 %, +1.45 %
  and +0.85 % of the unmodified file's own distance (0.284769, 0.287180 and 0.285228). Repeated loads gave every
  figure again (spread 0), so the rule turned on the stretches' error, which no difference passed. The check would
  have seen a cost from KLD est. 0.0063, 0.0106 and 0.0128 (three standard errors), 2.2 %, 3.7 % and 4.5 % of the
  file's distance. All three means lean the same way, by about 1 % of the distance.
- **The top token and perplexity lean either way:** the 8-bit file agrees with the Q8_0's top token on 90.617 %,
  90.551 % and 90.580 % of tokens against 90.584 %, 90.682 % and 90.661 %; its perplexity is 1.590257, 1.591715 and
  1.587701 against 1.591716, 1.589198 and 1.592471 (the Q8_0's 1.679403).
- **The 8-bit file's own movement**, against the unmodified file's own logits on the same stretches: KLD **0.006647**
  (long calls, same top token 98.519 %), **0.008390** (short calls, 98.282 %) and **0.015606** (four-token calls,
  97.674 %). The four-token reading is the one where these cards run the 8-bit products as a P106 does, with the
  activations rounded to 8 bits too; its movement is the size FN17 measured (0.0166 on this text, other cards and
  settings) and 2.5 times the whole v5 stack's in the same reading ([C1180](../2026-12-07_c1180_flash_stack/README.md):
  0.006228). So the retype moves the numbers clearly, but the stretches cannot tell its distance from the reference from
  zero.

## What was asked

Flash-Next's v5 preset ([release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env)) serves
UkisAI's Swift-1.5 GSQ-RCO Q2_0, which keeps the hyper-connection projections (`hc_*`, 290 tensors) in BF16 and the
router (`ffn_gate_inp`, `ffn_gate_inp_shexp`, 96 tensors) in F32. A P106 has no fast BF16 path: the projections take
12.83 ms of a four-token verify pass on nine P106s, against a floor of est. 7.4 ms at their bytes
([Q1393](../../../quants/experiments.md)). Strata, the engine whose designs Miner Llama is porting, reads them in
8 bits. [FN17](../2026-11-03_retype/README.md) (Q218) made that file once, in November: the projections in Q8_0 and the
router in F16, every other tensor byte for byte. It cost a KL divergence of 1.8-2.1× a change of summation order
against the unmodified file and ran 1.10× faster at equal work on the agent check in v3 (R28). This check measures
what the same 8-bit file costs against the reference with v5's engine and preset, as a P106 runs them: both files
scored against Swift-1.5's Q8_0 on the same agent text, in the three readings of
[C1180](../2026-12-07_c1180_flash_stack/README.md). If the 8-bit file is further from the Q8_0 than the unmodified
file beyond the stretches' error, that distance is its cost. The speed is measured on a rig (R263); registry row Q1986
in [quants/experiments.md](../../../quants/experiments.md). It is a quality check on three RTX 3090s through the rig
build's compute 6.1 PTX; no time here means anything for a P106.

## The 8-bit file

FN17's retype made again ([run/retype.sh](run/retype.sh): FN17's script with one option added, below) from the
unmodified file's own tensors with [scripts/gguf_retype.py](../../../scripts/gguf_retype.py) and two rules,
`hc_=Q8_0@BF16` and `ffn_gate_inp=F16@F32`:

| Tensors | Count | From | To |
|---|---:|---|---|
| `blk.*.hc_{attn,ffn}_{up,down}` (320 × 10,240 and 10,240 × 320) | 192 | BF16 | Q8_0 |
| `blk.*.hc_{attn,ffn}_inject` (10,240 × 4) | 96 | BF16 | Q8_0 |
| `output_hc_up`, `output_hc_down` | 2 | BF16 | Q8_0 |
| `blk.*.ffn_gate_inp`, `blk.*.ffn_gate_inp_shexp` (the router and the shared expert's gate) | 96 | F32 | F16 |

Q8_0 follows ggml's `quantize_row_q8_0_ref` bit for bit and F16 rounds to nearest even, as in FN17. The tool has grown
since FN17 (Q6_K, Q5_0, Q4_0 and BF16 targets, C74 and C320); its Q8_0 and F16 output is meant to be the same bytes,
and the md5 check below is the test. The one change to FN17's script: `LINK=1` (its default here) passes the tool's
`--link-unchanged`, so shard 3, the n-gram table, which has nothing to convert, becomes a link to the unmodified
file's shard 3 instead of a 28.8 GB copy. The same checks as FN17 ran on the new shards: `verify` (the same key/value
pairs, tensor names, shapes and order, every other tensor byte for byte), the md5 of each shard, and every converted
tensor against llama.cpp's own quantizer (`llama-quantize` and `ggml_quantize_chunk` from FN17's CPU build of
`37e717ff6`, [scripts/gguf_retype_test.py](../../../scripts/gguf_retype_test.py)).

**The file came out byte for byte as FN17's** ([checksums.md5](checksums.md5), against FN17's
[checksums.md5](../2026-11-03_retype/checksums.md5)): shard 1 `d8118668cbb7f8e24e7ae28281c6ccb7` (10,797,948,000
bytes), shard 2 `9157bcfa939a7a1a52c7762b381f90ae` (26,226,137,216 bytes) and shard 3, the linked table,
`98ce140e641bc5d68af9f31df0f1c048`. `verify` found 237 and 600 tensors identical to the unmodified shards and 106 and
280 converted; the 290 Q8_0 tensors equal both `llama-quantize`'s and `ggml_quantize_chunk`'s bytes, the 96 F16 tensors
`ggml_quantize_chunk`'s, and each negative control (one tensor's bytes against another's of the same shape) differed.
The cards hold 725,729,280 bytes less: 599,654,400 from the hyper-connections (1,279,262,720 bytes of BF16 become
679,608,320 of Q8_0) and 126,074,880 from the router, as FN17 found. On an NVMe disk the rewrite took 2 min 40 s
(eight processes at the lowest priority), `verify` 1 min 50 s, the md5 2 min 33 s and the comparison with llama.cpp
16 s ([run/chain.sh](run/chain.sh)'s log times).

## What ran

| | |
|---|---|
| Build | Miner Llama `pascal-p106-v5` at `2d839da1d`, the build of [C1180](../2026-12-07_c1180_flash_stack/README.md) (rig tarball `llama.cpp-20261125-2d839da1d-pascal-p106-v5-land-batch3.tar.gz`, md5 `7d774f05c29460a6993b19d38796047c`; its `llama-perplexity` md5 `8ebeab4e6ab839cfff0454625fb6db0b`). Its GPU code is sm_61 machine code and compute 6.1 PTX only, so a newer card runs the PTX |
| Files | **u**: Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next, all three shards (10,998,979,680, 26,750,834,816 and 28,800,138,432 bytes; md5 `ac0f5aaf04db9e16263f2a9760133ec8`, `0df1578ca02412deb263f11c057e52c0`, `98ce140e641bc5d68af9f31df0f1c048`). **h**: the 8-bit file above. Both read from an NVMe disk |
| Reference | Swift-1.5's Q8_0 (UkisAI's), its logits on the 12 stretches below, written by the quality chain's FN1b ([2026-11-03_flash_next_quality](../2026-11-03_flash_next_quality/README.md); 24,405,675,956 bytes, reference perplexity 1.679403), copied to the NVMe disk for the run |
| Text | the held-out agent sessions of [2026-10-27_ornith_kld](../2026-10-27_ornith_kld/README.md) (`agent-heldout.txt`, 4,157,046 B, md5 `f25e8e0ba6688053522b8f1b486aedf5`); the reference holds its first 98,304 tokens, and every load reads those tokens |
| Stretches | 12 of 8,192 tokens (`-c 8192`), each its own context, scored on positions 4,096-8,191: 49,140 scored tokens |
| Settings | both files with C1180's arm a: the whole v5 preset (`PRESET_ENV`), the hop cast put before the rig's eight card boundaries (`LLAMA_HOP_CAST_AT=6,12,18,24,29,35,40,46`, the boundaries of the preset's `-ts 6,6,6,6,5,6,5,6,3`), the taper (`LLAMA_UBATCH_TAPER=short=1400:64,cuts=1`), `-fa on`, plus `$(pascal_force_preset ...)` from [scripts/pascal_forced.sh](../../../scripts/pascal_forced.sh): the fork's compute 6.1 paths at `2` with a P106-090's launch shapes, `LLAMA_NO_MOE_DOWN_RESCALE=tg`, cuBLAS in F32 without TF32. The file is the only difference between the arms. Every load logs at `-lv 4` |
| Cards | three RTX 3090 (compute 8.6), one container per load that sees only those cards, `-ngl 99 -fit off --no-host -ts 1,1,1`; the CUDA preflight before each pass |
| Time | 2026-12-15: the reference copied 09:20–09:26, the retype and its checks 09:26–09:33, the scores 09:33–10:50 (18 loads, every one exit 0); each load's start and end in [runs.tsv](runs.tsv) |

### The readings

As in C1180, `llama-perplexity` reads the text in calls of `-b` tokens, and the text is read three ways so that each
kind of product the agent's work uses is reached:

| Reading | Calls | Micro-batches | What it stands for | How the hyper-connection products run on these cards |
|---|---|---|---|---|
| **L** | 4,096 tokens | 256 (the preset) | a long prompt | u: BF16 through cuBLAS in F32; h: Q8_0 dequantized to F16 copies through cuBLAS (64 tokens or more, below) |
| **S** | 1,024 tokens | the taper's 64 | an agent turn's new text | as L |
| **V** | 4 tokens | 4 | a verify pass (three drafted tokens and one) | u: the BF16 vector kernel; h: the fork's k-column kernels on Q8_0 with the activations in Q8_1, as on a P106 |

Two ways the readings differ from a server's, both as in C1180's arm a and the same for both files: in S the taper
read 48 of the 96 calls in micro-batches of 64 and the other 48 in 256s (`llama-perplexity` starts a call without
outputs while the cards are busy, and the taper's rule takes only calls that start on idle cards;
[checks.tsv](checks.tsv)), and in L and S the sparse attention ran with `pascal_force_preset`'s mode 2 instead of the
preset's 1 (V ran with the preset's 1; [Q1980](../../../quants/experiments.md)).

| Pass | Reference | Arms | What it gives |
|---|---|---|---|
| L, S, V | the Q8_0 | u, h, u2, h2 (u2 and h2: u and h loaded again) | how far each file is from the Q8_0, stretch by stretch, and the repeats' spread |
| Ld, Sd, Vd | u's own logits (u writes them) | h | the retype's own movement in each reading, the size to set beside FN17's |

## The rule (fixed before the run)

In L, S and V, for each stretch i, D_i = KLD(h)_i − KLD(u)_i against the Q8_0; the mean over the 12 stretches,
SE = sd/√12, t = mean/SE; the repeats' spread s = the larger of |mean KLD(h2) − mean KLD(h)| and
|mean KLD(u2) − mean KLD(u)|. **The 8-bit file costs quality in that reading when the mean of D is above s and
t ≥ 3**; otherwise no measurable cost. The cost is also given as a share of u's own distance from the Q8_0 (the whole
text's mean KLD, and per stretch). Top-token disagreement and the ln PPL ratio are reported in the same form and do not
decide. Ld, Sd and Vd are sizes, reported without a rule. Validity: every arm of a pass reads one reference perplexity;
every arm's log names the cast before the eight layers and the taper; h's log lists u's tensor types with 290 moved
from BF16 to Q8_0 and 96 from F32 to F16, and nothing else; the references u writes in Ld, Sd and Vd read the Q8_0
reference's tokens ([run/tokens_check.py](run/tokens_check.py)).

**How it came out** ([verdict.tsv](verdict.tsv)): no reading shows a cost (t 1.83, 1.17 and 0.56, the spread 0);
every pass read one reference perplexity (1.679403); every load's log named the cast before layers
6,12,18,24,29,35,40,46 and the taper; every h log listed u's tensor types with 290 moved from BF16 to Q8_0 and 96 from
F32 to F16 (BF16 387 → 97, Q8_0 2 → 292, F32 388 → 292, F16 1 → 97: the file keeps 97 BF16 tensors outside the
hyper-connections); the references u wrote in Ld, Sd and Vd read the Q8_0 reference's tokens
([tokens_check.txt](tokens_check.txt)). The unmodified file read, to the last digit, what C1180's arm a read for the
same file and settings (0.284769, 0.287180 and 0.285228): the same engine and settings give the same bits nine days
apart.

## The result

### Against the Q8_0, over the 12 stretches

Each file against Swift-1.5's Q8_0, 49,140 scored tokens ([kld.tsv](kld.tsv)). The ± in this table treats neighbouring
tokens as independent; the paired table below has the errors that hold.

| Reading | File | Mean KLD | Same top token | ln PPL ratio | 99th percentile KLD | Median KLD | Perplexity (reference 1.679403) |
|---|---|---|---|---|---|---|---|
| L | u: unmodified | 0.284769 ± 0.005501 | 90.584 ± 0.132 % | −0.053626 ± 0.004625 | 6.328769 | 0.001944 | 1.591716 |
| L | h: 8-bit | **0.288588 ± 0.005593** | 90.617 ± 0.132 % | −0.054543 ± 0.004641 | 6.613944 | 0.001952 | 1.590257 |
| S | u | 0.287180 ± 0.005581 | 90.682 ± 0.131 % | −0.055209 ± 0.004653 | 6.500765 | 0.001907 | 1.589198 |
| S | h | **0.291333 ± 0.005639** | 90.551 ± 0.132 % | −0.053626 ± 0.004665 | 6.620200 | 0.001921 | 1.591715 |
| V | u | 0.285228 ± 0.005535 | 90.661 ± 0.131 % | −0.053152 ± 0.004618 | 6.318996 | 0.001941 | 1.592471 |
| V | h | **0.287644 ± 0.005573** | 90.580 ± 0.132 % | −0.056152 ± 0.004688 | 6.699984 | 0.001994 | 1.587701 |

The repeats u2 and h2 gave every figure of u and h again, in every reading and every stretch.

### The 8-bit file's cost, per stretch

Mean over the 12 stretches ± the standard error across stretches, and t ([paired.tsv](paired.tsv)):

| Reading | h − u: KLD | t | Share of u's distance (whole text; per stretch) | Top token differs (points) | t | ln PPL ratio | t | Repeats' spread | Verdict |
|---|---|---:|---|---|---:|---|---:|---|---|
| L | **+0.003820 ± 0.002091** | 1.83 | +1.34 %; +1.11 ± 0.52 % | −0.033 ± 0.035 | −0.94 | −0.00091 ± 0.00174 | −0.52 | 0 | no measurable cost |
| S | **+0.004150 ± 0.003541** | 1.17 | +1.45 %; +1.35 ± 0.89 % | +0.131 ± 0.094 | 1.39 | +0.00158 ± 0.00317 | 0.50 | 0 | no measurable cost |
| V | **+0.002410 ± 0.004277** | 0.56 | +0.85 %; −0.02 ± 0.90 % | +0.081 ± 0.051 | 1.60 | −0.00300 ± 0.00328 | −0.91 | 0 | no measurable cost |

### Stretch by stretch

Each stretch's KLD against the Q8_0 ([chunks.tsv](chunks.tsv)); D = h − u; the last column is the 8-bit file against
the unmodified file's own logits in the four-token reading (Vd):

| Stretch | L: u | L: D | S: u | S: D | V: u | V: D | Vd |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.30499 | −0.00407 | 0.30610 | −0.00022 | 0.30521 | −0.00511 | 0.00792 |
| 2 | 0.58827 | +0.02167 | 0.60508 | −0.00896 | 0.58749 | +0.01603 | 0.02920 |
| 3 | 0.29339 | +0.01474 | 0.30574 | +0.00591 | 0.29848 | +0.00027 | 0.02585 |
| 4 | 0.68019 | +0.00314 | 0.69116 | −0.00677 | 0.69562 | −0.01391 | 0.01471 |
| 5 | 0.08201 | +0.00132 | 0.08327 | +0.00029 | 0.08245 | −0.00258 | 0.00722 |
| 6 | 0.12655 | +0.00070 | 0.12605 | +0.00045 | 0.12847 | −0.00292 | 0.00774 |
| 7 | 0.27758 | +0.00541 | 0.27408 | +0.02519 | 0.27521 | −0.00697 | 0.02034 |
| 8 | 0.13854 | −0.00003 | 0.13868 | +0.00059 | 0.13827 | +0.00135 | 0.00462 |
| 9 | 0.12892 | −0.00076 | 0.12934 | −0.00010 | 0.13003 | −0.00236 | 0.00579 |
| 10 | 0.14836 | +0.00018 | 0.14790 | +0.00062 | 0.14737 | −0.00010 | 0.00771 |
| 11 | 0.08603 | +0.00126 | 0.08648 | +0.00016 | 0.08537 | +0.00123 | 0.00343 |
| 12 | 0.56241 | +0.00228 | 0.55228 | +0.03264 | 0.54879 | +0.04399 | 0.05279 |

D is positive on 9, 8 and 5 of the 12 stretches, and has the same sign in all three readings on 5. The largest
differences sit on the stretches that are already far from the reference (2, 4, 7, 12), and the movement (Vd) is
largest there too: rounding moves a token most where the file is already unsure. V's mean rests mostly on stretch 12.

### The 8-bit file's own movement

The 8-bit file against the unmodified file's own logits ([kld.tsv](kld.tsv)):

| Pass | Mean KLD | Same top token | 99th percentile | Median | ln PPL ratio | v5 stack's movement in the same reading (C1180) |
|---|---|---|---|---|---|---|
| Ld: long calls | **0.006647 ± 0.000329** | 98.519 ± 0.054 % | 0.095895 | 0.000065 | −0.000504 ± 0.000743 | 0.005160 |
| Sd: short calls | **0.008390 ± 0.000412** | 98.282 ± 0.059 % | 0.111711 | 0.000064 | +0.002015 ± 0.000820 | 0.004584 |
| Vd: four-token calls | **0.015606 ± 0.000651** | 97.674 ± 0.068 % | 0.217945 | 0.000151 | −0.002494 ± 0.001100 | 0.006228 |

Per stretch, the movement is 0.006650 ± 0.001481, 0.008390 ± 0.002416 and 0.015610 ± 0.004187. In L and S these
cards run the 8-bit products on F16 copies of the weights in cuBLAS, so the activations are not rounded to 8 bits; in
V they run them on the k-column kernels against activations rounded to 8 bits (Q8_1), as a P106 does at every step of
an agent's generation, and the movement roughly doubles.

### What the tables say

- **The 8-bit hyper-connections move the numbers, but not measurably away from the reference.** Their own movement
  (0.006647 to 0.015606) is larger than the whole v5 preset's lines together (C1180), yet against the Q8_0 the 8-bit
  file is further by about half of that movement in the prompt readings and a sixth of it in the four-token reading, inside the stretches' error in every reading. FN17's figure
  of 1.8-2.1× the floor of a change of summation order measured this movement, against the unmodified file's logits.
- **All three readings lean the same way, by about 1 % of the file's distance**, the two prompt readings at t 1.83
  and 1.17. If the cost is real, it is below what twelve stretches can resolve: below est. 0.0063 (2.2 % of the
  distance) in long calls, 0.0106 (3.7 %) in short calls and 0.0128 (4.5 %) in four-token calls.
- **The agent check decides.** A cost this small, if any, would show in the agent check's tasks passed and the
  replies' length, which the rig pair (R263) reads together with the speed.

**Limits.** These cards run the fork's kernels through the compute 6.1 PTX with a P106-090's launch shapes, and cuBLAS
as on a P106, but a dense quantized product of 64 or more tokens goes to cuBLAS on F16 copies of the weights here and
to MMQ (activations in Q8_1) on a P106 ([Q1901](../../../quants/experiments.md)): in L and S the 8-bit file's prompt
products are rounded less here than on a P106. V runs them as a P106 does. Three cards carry the eight 8-bit hops at
the rig's layers, but not the rig's card-to-card copies, which change no number. `cuts=1`, `--ctx-checkpoints-incall`,
`-bs` and text reuse act only in the server and were not run. Each verdict rests on 12 stretches of one agent text.

## Files

| File | What |
|---|---|
| [verdict.tsv](verdict.tsv) | the rule per reading (the value, the spread, the result), the share of u's distance, and every validity check |
| [paired.tsv](paired.tsv) | every form per pass: each file alone, h − u, h2 − h, u2 − u and h2 − u2 in KLD, top-token disagreement and ln PPL ratio, with the standard error across stretches and t; (h − u) / u per stretch |
| [kld.tsv](kld.tsv) | per pass and file: scored tokens, mean KLD ± SE, same top token ± SE, the KLD's maximum, 99.9th, 99th and 90th percentiles and median, RMS of the probability change, both perplexities and their mean log-ratio ± SE |
| [chunks.tsv](chunks.tsv) | each stretch's own ln PPL ratio, KLD and same top token, per pass and file |
| [checks.tsv](checks.tsv) | per load: the hop cast and taper lines, flash attention, `-b`, `-ub`, the tensor types the loader listed, and the taper's plan for each call |
| [runs.tsv](runs.tsv) | every load: pass, arm, context, `-ub`, exit status, start and end |
| [tokens_check.txt](tokens_check.txt) | the references u wrote in Ld, Sd and Vd against the Q8_0 reference's tokens |
| [checksums.md5](checksums.md5) | md5 of the 8-bit file's three shards (shard 3 is the unmodified file's table) |
| [run/chain.sh](run/chain.sh) | the whole job: the reference to a fast disk, the retype, the md5 gate, the scores under a lock of the cards |
| [run/retype.sh](run/retype.sh) | FN17's retype script with `--link-unchanged` for the table shard |
| [run/run.sh](run/run.sh) | the passes, both files under the whole preset (C1180's run.sh with its arm a's settings for both) |
| [run/kld_depth.sh](run/kld_depth.sh) | C976's driver, unchanged (md5 `68dceb3dd6f1a7e8e55696cabe0a0a49`) |
| [run/c1237_table.py](run/c1237_table.py) | the tables and the rule from the logs (C1180's c1180_table.py with the two files as arms and the tensor-type check) |
| [run/tokens_check.py](run/tokens_check.py) | the token check of the references (C1180's, unchanged) |

## Commands

On a build machine with Docker and three free cards, from this folder, with
[scripts/pascal_forced.sh](../../../scripts/pascal_forced.sh), the preset file and the three `gguf_retype*.py` and
`gguf_reshard.py` scripts copied beside it when `run/` is copied elsewhere (`W` a work folder on a fast disk with
~30 GB free: each self-written reference is 24 GB and is removed after its token check; `O` a folder on a fast disk
for the 8-bit shards, 37 GB):

```bash
export WORK=$W BIN=<2d839da1d tarball>/bin GPUS=0,1,2 TEXT=<agent-heldout.txt> \
  MODEL_U=<Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf, on a fast disk> \
  Q8_BASE=<a fast disk>/base.agent.kld REF_SRC=<FN1b's base.agent.kld> \
  PRESET_FILE=<release/flash-next-v5/settings.env> \
  OUTDIR=$O PREFIX=Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-hcq8 SCRIPTS=<this repository's scripts/> \
  QUANTIZE=<FN17's build.sh>/build/bin/llama-quantize GGML=<FN17's build.sh>/build/bin/libggml-base.so \
  TEST=<a scratch folder> EXPECT_MD5=<FN17's three md5 lines for the Q2_0 hcq8 file> \
  MOUNTS="<the folders of the build, models, reference and text>" \
  DOCKER_ARGS="--label <job>=1 --cpu-shares=256" PREFLIGHT=<a CUDA check of the cards, optional> \
  LOCK=<a lock folder, optional> WRAP="systemd-run --scope -q -p MemoryHigh=3G -p MemoryMax=8G"
MODEL_H=$O/$PREFIX-00001-of-00003.gguf PASSES= bash run/run.sh   # prints the arms' settings, runs nothing
setsid -f nohup bash run/chain.sh > $W/chain.log 2>&1 < /dev/null  # copy, retype, gate, L S V Ld Sd Vd; $W/DONE at the end
# once it has ended:
python3 -I run/c1237_table.py $W .
cp $W/tokens_check.txt .; cp $O/$PREFIX.md5 checksums.md5
```

FN17's three md5 lines are in [2026-11-03_retype/checksums.md5](../2026-11-03_retype/checksums.md5) (its Q2_0 `hcq8`
rows). The chain ran from 09:20 to 10:50; the reference copy and the work folder's references were removed after the
tables were written, and the 8-bit shards kept for the rig.

## Provenance and licence

- **Model:** Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next by UkisAI
  ([ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
  revision `99bb8f7f95c7aa7b24a36a7786a4f657b30f5d3d`), in the three-shard layout of
  [Q435](../2026-11-03_ssd_room/README.md); the 8-bit file is derived from it by the rewrite above. The reference is
  UkisAI's Q8_0 of Swift-1.5 ([FN2](../2026-11-03_flash_next_quality/README.md) has the revision and checks). The
  weights are under the Swift Open License 1.0 and qwen-community-1.0; this folder holds checksums and scores, no
  weights.
- **Text:** the held-out agent sessions' text of [2026-10-27_ornith_kld](../2026-10-27_ornith_kld/README.md); used for
  measurement only, not republished here.
- **This folder:** the tables hold only scores and statistics; tables and scripts are under this repository's licence.
