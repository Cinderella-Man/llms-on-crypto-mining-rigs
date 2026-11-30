# IQ1_M on the fast prompt kernel closes `gmix-q2`'s prompt gap (R242, Q1914, 2026-11-30)

What this measured: whether Qwen3.8-Flash-Next's better-quality file `gmix-q2` reads prompts as fast as
`pmix-q2-fast` (Swift Qwen3.8-Flash-Next Pascal Q2 GGUF), the file it was built from, once IQ1_M's prompt products run
on MMQ, the fork's fast batched kernel. Measured on nine P106-090 cards.
[C1139](../2026-11-26_c1139_gmix_prompt_rig1/README.md) found that `gmix-q2` read prompts about a third slower
because IQ1_M, its weight type in two layers, had no MMQ path. Its products fell back to a generic path that makes
the host wait for cards 1 and 2. [C1179](../2026-11-26_c1179_iq1m_mmq/README.md) put IQ1_M on MMQ behind the switch
`GGML_CUDA_MMQ_IQ1_M`. This run repeats C1139's lanes on a build with that switch, with `GGML_CUDA_MMQ_IQ1_M=1` on
`gmix-q2`'s arms. Registry row [Q1914](../../../quants/experiments.md).

## Result

**The gap is gone: `gmix-q2` now reads prompts at about `pmix-q2-fast`'s speed.** Its four primes took −0.7 %,
+2.7 %, +2.3 % and +2.4 % longer than `pmix-q2-fast`'s. In C1139 they took +52.3 %, +49.2 %, +54.0 % and +63.8 %
longer. Both parts of the pass rule hold:

- **The host no longer waits:** cards 1 and 2 spend 1,163.1 and 1,530.0 ms of host time inside their evaluations of
  the 8,128-token prompt. `pmix-q2-fast`'s figures are 1,108.6 and 1,459.9 ms, so the differences are +54.5 and +70.1
  ms; the largest difference of any other card is 61.4 ms. In C1139 they were 18,348.4 and 13,800.1 ms.
- **The gap closed by all of the estimate:**
  - On 8,128 tokens from an empty cache (micro-batches of 512) the gap is −268.5 and +840.7 ms (two loads), against
    +19,246.7 and +19,717.1 in C1139. That wins back 19,515.2 and 18,876.4 ms, 106.0 % and 99.1 % of C1139's
    estimate of 18,408 and 19,057 ms.
  - On 1,028 tokens on top of 7,612 cached (micro-batches of 64, the size that lost the most on the agent check) the
    gap is +156.6 ms (+2.4 %), against +4,243.8. That wins back 4,087.2 ms, 101.3 % of the estimated 4,033.
- **The switch alone, on one build:** a plain load of `gmix-q2` with the switch off (`ou1`) read the 8,128 tokens in
  56,268.9 ms and the switch-on load in 37,104.4 ms, 19,164.5 ms less (104.1 % of the estimate). On 1,540 tokens it
  read 14,139.4 ms against 9,146.6 ms, 4,992.8 ms less.
- **IQ1_M's launch** (one layer's gate or up for one micro-batch) takes 17.540 and 17.569 ms at 512 tokens, 1.11 ×
  Q2_0's in the same file (lane 2: 17.363 and 17.339, 1.10 ×). At 64 tokens it takes 5.838 and 5.830 ms (1.10 ×).
  In C1139 the same launches took 103.499 and 100.221 ms (6.53 and 6.33 ×) and 13.101 and 13.077 ms (2.47 ×).
- **What is left** of the 8,128-token gap is GPU time, not waiting: `gmix-q2`'s GPU-time difference priced at
  `pmix-q2-fast`'s overlap factor is est. +745 and +850 ms. The parts are the IQ2 types' slower MMQ tiles (est. 371
  and 365 ms, registry row Q1927) and the larger dense types it took from `pmix-iq3-fast` (attention and recurrent
  projections +690.0 and +781.7 ms of GPU time). For scale: `pmix-q2-fast`'s own two plain loads here read the
  8,128 tokens in 37,372.9 and 36,916.3 ms, 456.6 ms apart.
- **On the agent check** ([C1173](../2026-11-26_c1173_gmix_agent_rig1/README.md): +8.7 % a task, two-thirds of it
  prompts) the prompt part should now match `pmix-q2-fast`'s. That leaves est. +2.9 % a task, C1173's figure for
  prompts at `pmix-q2-fast`'s speed: the decode gap. C1173's agent pair on this build measures it (QUEUES row R255).

**Replies:** every load of a file wrote the same replies. `pmix-q2-fast`'s are C1139's, request for request. The
switch changes `gmix-q2`'s replies at every request, as C1179 expected. MMQ reads a product's activations as 8-bit
Q8_1, the way every other weight type's prompt product here reads them, while IQ1_M's fallback read them in F32. So
the logits move by rounding, and near-ties can go the other way. The switch-off load on this build gives C1139's
replies exactly, so the switch alone moves them. The greedy replies part at the second token (depths 0 and 9,216) or
the twelfth (8,192). The first tokens of these cut-off agent prompts are near-ties: switch on starts "The user wants
me to…", switch off "The tests pass for…". All replies read as coherent text ([diverge_on_off.md](diverge_on_off.md)).
By [the reply-effects rule](../../reply_effects.md) a kernel change like this is `[order]`.

### The primes' gap (plain loads, ms)

| lane | prime | tokens read (micro-batch) | `pmix-q2-fast` | `gmix-q2`, switch on | gap | `gmix-q2`, switch off | C1139's gap | won back | C1139's estimate | share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | d8192 | 8,128 (512) | 37,372.9 (217.5 tok/s) | 37,104.4 (219.1) | −268.5 (−0.7 %) | 56,268.9 (144.4) | +19,246.7 | +19,515.2 | +18,408 | 106.0 % |
| 1 | d9216 | 1,540 (512) | 8,903.8 (173.0) | 9,146.6 (168.4) | +242.8 (+2.7 %) | 14,139.4 (108.9) | +4,424.8 | +4,182.0 | +4,050 | 103.3 % |
| 2 | d8192 | 8,128 (512) | 36,916.3 (220.2) | 37,756.9 (215.3) | +840.7 (+2.3 %) | | +19,717.1 | +18,876.4 | +19,057 | 99.1 % |
| 2 | d8704 | 1,028 (64) | 6,648.9 (154.6) | 6,805.4 (151.1) | +156.6 (+2.4 %) | | +4,243.8 | +4,087.2 | +4,033 | 101.3 % |

"Won back" is C1139's gap less this run's, from loads of two days and two builds. `pmix-q2-fast`'s own times moved
by +586.4, −92.8, +382.7 and −2.9 ms between the two runs (the four rows in order). The switch-off load gives the
one-build figure for lane 1: 19,164.5 and 4,992.8 ms. All of it: [verdict.md](verdict.md).

### The host's wait, 8,128 tokens (host profile, lane 1, ms)

| Card | `pmix-q2-fast` host | `gmix-q2` host (switch on) | difference | C1139 `pmix-q2-fast` | C1139 `gmix-q2` (no switch) | C1139 difference |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 420.2 | 434.4 | +14.2 | 421.0 | 440.6 | +19.6 |
| **1** | 1,108.6 | **1,163.1** | **+54.5** | 1,125.5 | 18,348.3 | +17,222.8 |
| **2** | 1,459.9 | **1,530.0** | **+70.1** | 1,474.2 | 13,800.1 | +12,325.8 |
| 3 | 1,389.0 | 1,441.0 | +51.9 | 1,379.8 | 1,036.9 | −342.9 |
| 4 | 1,444.7 | 1,477.4 | +32.7 | 1,435.4 | 1,457.4 | +22.0 |
| 5 | 1,189.2 | 1,250.6 | +61.4 | 1,202.0 | 1,254.7 | +52.6 |
| 6 | 1,405.3 | 1,418.0 | +12.7 | 1,397.6 | 1,409.0 | +11.4 |
| 7 | 1,263.4 | 1,261.4 | −1.9 | 1,270.3 | 1,258.7 | −11.6 |
| 8 (with the draft) | 713.5 | 718.5 | +5.0 | 729.8 | 731.7 | +2.0 |

On the 1,540-token prime cards 1 and 2 differ by +0.5 and −0.7 ms (any other card at most 2.6 ms), against +4,053.8
and +2,930.3 in C1139. The host profile's own timing slows both files' reads, so its prompt times are not the plain
ones.

### GPU time (group profile, ms for the request, all cards)

| prime | `pmix-q2-fast` | `gmix-q2` (switch on) | difference | C1139's difference |
|---|---:|---:|---:|---:|
| d8192, lane 1 | 88,453.0 | 90,216.2 | +1,763.2 | +7,503.5 |
| d8192, lane 2 | 87,507.1 | 89,523.0 | +2,016.0 | +7,083.3 |
| d9216, lane 1 | 19,078.8 | 19,648.9 | +570.1 | |
| d8704, lane 2 | 22,982.5 | 24,087.6 | +1,105.1 | +1,229.7 |

Every product, card and type: [prompt_parts.md](prompt_parts.md) (lane 1), [prompt_parts2.md](prompt_parts2.md)
(lane 2).

## What ran

- **Rig and build:** rig 1, nine P106-090 cards at stock clocks (no offsets this boot). The build is the fork's
  `b6e99bd11` (`pascal-p106-v5-iq1m-mmq-mtok`: C1179's `GGML_CUDA_MMQ_IQ1_M` merged with C1138's IQ fast kernels,
  `GGML_CUDA_MTOK_IQ_FAST`). It was built natively on a V100 machine by
  [C1190](../2026-11-26_c1190_native_tarball/README.md); `llama-server` md5 `89c752b7b16b2e3beb1fe00f46476bfe`.
- **Preset and lane:** C1139's: Flash-Next's v5 preset as at public commit `26e6575a` (64k context, micro-batches of
  512, the taper `short=1400:64`), the MTP draft on, run by the deep lane ([bench/deep_lane](../../../bench/deep_lane/README.md))
  with R125's recorded agent text (`TAG='^t1swift/'`), 256 tokens a request, a sampler pass and four idle seconds
  before each request. The same deep lane and preset as C1139 (from a copy of the repository at C1139's commit), so the
  two runs compare. Before the start, `pu`'s server line was checked to be C1139's (the binary aside).
- **Arms:** `p*` are `pmix-q2-fast`. `g*` are `gmix-q2` with `GGML_CUDA_MTOK_IQ_FAST=2 GGML_CUDA_MMQ_IQ1_M=1`. `ou`
  is `gmix-q2` with `GGML_CUDA_MTOK_IQ_FAST=2` only (the switch off). The dry run checked that each `g` arm's line is
  its `p` arm's plus the two switches and `-m <gmix-q2>`, and `ou`'s is `pu`'s plus `GGML_CUDA_MTOK_IQ_FAST=2` and
  `-m`. Each server's list of the switches it read, and the model file it loaded: [switch_log.md](switch_log.md).
- **Lane 1** (16:39:56–17:52:12): depths 0, 8,192, 9,216; loads `warm` (untimed), `pg` `gg` (group profile), `ph`
  `gh` (host profile), `pu1` `gu1` `ou1` (no profiler).
- **Lane 2** (17:52:26–18:30:54): depths 0, 8,192, 8,704 (the last prime reads 1,028 tokens from the 7,612-token
  checkpoint in micro-batches of 64); loads `gg2` `pg2` (group profile), `gu2` `pu2` (none).
- C1139's third lane (the host profile at 64 tokens) was not repeated. The 64-token prime's plain gap answers the
  question there.
- Not this row's question: the decode figures in [table.md](table.md) and [table2.md](table2.md) compare different
  replies of the two files and of the switch, so their speeds are not like for like.

## Files

| File | What it is |
|---|---|
| [verdict.md](verdict.md), [verdict.tsv](verdict.tsv) | the pass rule: every prime's gap now, in C1139 and with the switch off; what came back against C1139's estimate; the host table per card, now and in C1139 |
| [summary.md](summary.md) | C1139's summary of every prime over this run's loads; its last column, C1139's estimate of what an IQ1_M kernel would win, no longer applies: the kernel is in |
| [prompt_parts.md](prompt_parts.md), [prompt_parts.tsv](prompt_parts.tsv) | lane 1's primes: plain, group and host profile; by part, card, routed type and product; pricing; the host table |
| [prompt_parts2.md](prompt_parts2.md), [prompt_parts2.tsv](prompt_parts2.tsv) | the same for lane 2 (group profile and plain) |
| `replies_*.md` | the replies side by side: every load of a file (`replies_pmix.md`, `replies_gmix.md`, `replies_pmix2.md`, `replies_gmix2.md`, each `pmix-q2-fast` table with C1139's load, each lane-2 `gmix-q2` table with C1139's switch-off load), and switch on against off ([replies_gmix_on_off.md](replies_gmix_on_off.md)) |
| [diverge_on_off.md](diverge_on_off.md), [diverge_pmix_gmix.md](diverge_pmix_gmix.md) | where two loads' replies part, token by token: `gmix-q2` switch on against off; `pmix-q2-fast` against `gmix-q2` |
| [switch_log.md](switch_log.md) | per load, the switches the server read and the model file it loaded |
| [table.md](table.md), [table2.md](table2.md), `lane_classes*.tsv` | the deep lane's own tables of lanes 1 and 2 (decode speed by depth; not this row's question) |
| `requests1.csv`, `requests2.csv` | every request of each lane (deep lane format: kind, depth, tokens read, prompt and generation times, reply md5) |
| `loads1.tsv`, `loads2.tsv` | each load's server line (rig paths as `<BIN>`, `<MODELS>`, `<OUT>`) |
| [run/r242.sh](run/r242.sh) | the driver: C1139's `c1139.sh` with the switch on the `g` arms and the `ou` arm |
| [run/tables.sh](run/tables.sh) | the tables: C1139's `prompt_parts.py` and `summary.py`, then `verdict.py`, `replies.py`, `diverge.py`, the switch list, the deep lane's tables |
| [run/verdict.py](run/verdict.py), [run/replies.py](run/replies.py), [run/diverge.py](run/diverge.py) | the pass rule against C1139's files; the replies side by side (C1139's script, plus a load picked out of a lane's merged requests file); where two loads' replies part |

The profiler traces are not published; the tables above summarize them. They are group profiles of 126, 121, 129 and
122 MB for `gg`, `pg`, `gg2`, `pg2`, and host profiles of about 0.4 MB each.

## Commands

From the root of a copy of this repository at C1139's commit (the deep lane and preset C1139 ran) with this folder's
`run/` added, on the operator's machine. `RIG` is the rig's ssh alias; `BIN`, `MODEL`, `GMIX` and `MODEL_DRAFT` are
paths on the rig. `TEXT_LOCAL` is the release check's `proxy.jsonl.bodies.gz` (md5
`820be205246dd1113f4dff327c4b27d1`), with its `proxy.jsonl` beside it:

```bash
export RIG=rig BIN=<llama-server of b6e99bd11> MODEL=<pmix-q2-fast shard 1> GMIX=<gmix-q2 shard 1> \
  MODEL_DRAFT=<mtp-Qwen3.8-Flash-Next-draft.gguf> TEXT_LOCAL=<proxy.jsonl.bodies.gz>
D=docs/data/2026-11-30_r242_gmix_iq1m_rig1/run
# lane 1
WORK=/var/tmp/r242 STEP=dry bash $D/r242.sh && WORK=/var/tmp/r242 STEP=start bash $D/r242.sh
WORK=/var/tmp/r242 STEP=wait bash $D/r242.sh && WORK=/var/tmp/r242 OUT=<out1> STEP=collect bash $D/r242.sh
# lane 2
export DEPTHS="0 8192 8704" LOADS="gg2:gg pg2:pg gu2:gu pu2:pu"
WORK=/var/tmp/r242b STEP=start bash $D/r242.sh  # then STEP=wait, and STEP=collect with OUT=<out2>
# tables (any machine, CPU only), from a checkout of this repository
S=$PWD OUT=<out1> OUT2=<out2> RES=<tables> BIN=<as above> MODELS=<model folder> WORK=/var/tmp/r242 WORK2=/var/tmp/r242b \
  bash $D/tables.sh
```

## Provenance and licence

Measured on one rig on 2026-11-30 with the fork's build `b6e99bd11` and the files `pmix-q2-fast` and `gmix-q2`. Both
files are built from UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next; `gmix-q2` is registry row Q1382's file.
The prompts are cut from the release check's recorded agent sessions (this repository's `bench/agent_check` tasks).
Tables and scripts: this repository's licence.
