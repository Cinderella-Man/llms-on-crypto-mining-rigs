# R260: Flint's speed on upstream b12723 against b12674, on the deep lane (2026-12-15)

Part of the merge of upstream llama.cpp's tag b12723 into the v5 engine
([Q1851](../../../quants/experiments.md)), as its last backward check. Every engine move is checked on Ornith and Flint for
the same replies, the same memory and no speed loss beyond the spread. On the b12723 candidate, the P106 check
([2026-11-26_c1118_b12723_p106](../2026-11-26_c1118_b12723_p106/README.md)) found Flint's replies and memory per card
unchanged, and Ornith's agent run found no loss. Flash-Next's decode step was checked on the deep lane
([2026-11-30_r257_b12723_step](../2026-11-30_r257_b12723_step/README.md)). Flint's speed was not checked until this
run. This run puts the two builds side by side on the deep lane ([bench/deep_lane](../../../bench/deep_lane/README.md)),
alternated on one boot of one rig, with Flint Pascal Q8 GGUF (`p065`) on its v5 preset.

**Over the whole decode, b12723 is as fast as b12674 on Flint (negligible), and the prompt read is negligible at every
point. One pattern stays: the repeated request, the cleanest steady decode in the run, is slower on b12723 at both
depths, by 0.15 ms a token at depth 0 (+0.80 %) and 0.10 ms at 8,192 (+0.49 %). Both are losses by the rule, though
small. R257 found the same pattern on Flash-Next (Q1976).** Each value below is one load. The loads ran in the order
`ref1` (b12674), `new1` (b12723), `ref2` (b12674), `new2` (b12723), after an untimed warm-up load of b12674
([r260.md](r260.md), [table.md](table.md)). Flint's preset has no draft file, so a step is one generated token.

- **The step over every greedy decode request** (4 requests a load, both depths pooled): 21.16 and 20.64 ms on b12723
  against 20.75 and 20.13 on b12674 (+0.46 ms, +2.27 %; spread 0.62): **negligible**. With the sampler pass too: 20.93
  and 20.41 against 20.45 and 20.06 (+0.42 ms, +2.06 %; spread 0.52): negligible. Most of that spread is the first
  request after each load, at depth 0: 25.07 and 23.12 ms against 23.73 and 21.28 (spread 2.45).
- **Per depth and request** ([classes_step.tsv](classes_step.tsv)):

  | Request | b12674: `ref1`, `ref2` | b12723: `new1`, `new2` | new − ref | spread | class |
  |---|---|---|---:|---:|---|
  | depth 0, pass 1 | 23.73, 21.28 | 25.07, 23.12 | +1.59 ms (+7.06 %) | 2.45 | negligible |
  | depth 0, pass 2 (repeated) | 18.17, 18.13 | 18.30, 18.30 | +0.15 ms (+0.80 %) | 0.03 | **loss** |
  | depth 0, sampler | 16.60, 16.66 | 17.73, 16.67 | +0.57 ms (+3.43 %) | 1.06 | negligible |
  | depth 8,192, pass 1 | 21.59, 21.59 | 21.69, 21.54 | +0.02 ms (+0.10 %) | 0.15 | negligible |
  | depth 8,192, pass 2 (repeated) | 19.50, 19.51 | 19.59, 19.60 | +0.10 ms (+0.49 %) | 0.02 | **loss** |
  | depth 8,192, sampler | 23.11, 23.22 | 23.23, 23.26 | +0.08 ms (+0.36 %) | 0.11 | negligible |

  Both b12723 loads were slower than both b12674 loads on the repeated request at each depth, and on the sampler
  request at 8,192 (inside its spread). On R257's Flash-Next run both b12723 loads were also slower on the repeated
  request at 4,096 tokens (+0.53 ms, +0.49 %, a loss) and at 8,192 (+0.18 ms, inside the spread).
- **Generation** (the lane's own table, [classes.tsv](classes.tsv)): 47.26 and 48.45 tok/s over all depths on b12723
  against 48.20 and 49.68 (−2.2 %; spread 1.48), negligible; at depth 0 46.12 and 48.29 against 47.74 and 50.74
  (−4.1 %; spread 3.01), negligible; at 8,192 48.45 and 48.61 against 48.68 and 48.66 (−0.3 %; spread 0.16),
  negligible.
- **The prompt read** ([prompts.tsv](prompts.tsv)): the 8,128-token prime at 8,192 took 1.69 and 1.68 ms a token on
  b12723 against 1.68 and 1.68 (592.9 and 596.6 tok/s against 596.9 and 595.3), and the 64-token tail 11.43 and 11.25
  ms a token at depth 0 against 11.30 and 11.21, and 10.44 and 10.60 at 8,192 against 10.57 and 10.44: negligible at
  every point.
- **The same work:** both builds wrote the same greedy reply on every pass and load at both depths, and the same
  sampler reply in all four loads. No graph reallocation in any load. Every card held the same MiB with the server up in
  all four loads (5,504 6,050 5,198 5,710 6,050 5,198 5,664 5,420 4,952 at most, cards 0 to 8).
- **The host** ([memory.tsv](memory.tsv), [steps.tsv](steps.tsv)): the loads started with 3,178, 3,153,
  3,168, 3,141 and 3,154 MiB available and 0, 53, 59, 59 and 60 MiB in swap (`warm`, `ref1`, `new1`, `ref2`, `new2`).
  Each load moved about 250 MiB to swap while the server loaded (304, 310, 304 and
  311 MiB in swap with the server up in `ref1`, `new1`, `ref2`, `new2`). Nothing went to swap during any decode
  request (0 MiB within 10 s in every load), so swap does not explain the repeated request.
- **Clocks** ([clocks.tsv](clocks.tsv)): the nine cards' busy SM clock, median per card, averaged 1,882.7 and 1,882.7
  MHz on b12674 and 1,880.4 and 1,878.3 on b12723. The difference is one clock step on cards 3 and 7 in both b12723
  loads (1,885 against 1,898 on card 3; 1,904 and 1,898 against 1,911 on card 7) and on card 0 in `new2`. Busy samples
  with the power cap as a clock reason: 46 and 48 on b12674, 52 and 45 on b12723.

**For the merge:** Flint's decode over all requests, generation and prompt read are negligible on b12723. The repeated
request is a small loss at both depths, by the same rule that named R257's single loss on Flash-Next. The same
pattern on both models makes it more likely an engine change than the loads. Q1976 (the per-kernel timing of the
repeated request) is where it gets a cause.

## How it ran

- **Rig:** nine P106-090 cards at stock clocks (1,911 MHz core and 4,004 MHz memory at most), booted at 10:22 that
  morning. Before the run the rig had no llama process, 0 MiB on every card and no Xid line in the kernel log; 0 MiB of
  swap were in use and 3,191 MiB available. After it the same (34 MiB in swap, 3,183 available), with the run's folder
  removed.
- **Builds:** `ref` is the b12674 candidate `pascal-p106-v5-cand-b12674` `eee615cdb` (`llama-server` md5
  `2727faf28b5b34dfe42399a9d431da67`, build 13218); `new` is the b12723 candidate `pascal-p106-v5-cand-b12723`
  `caf27fdae` (`llama-server` md5 `664f7fecc154b80a90f830ba5e76f378`, build 13286), the builds R257 ran. One driver
  ran both, each arm with its own binary (`ARM_BIN_ref`, `ARM_BIN_new`).
- **The line:** Flint's v5 preset as it is ([release/flint-v5/settings.env](../../../release/flint-v5/settings.env):
  262,144 tokens, `-ub 128`, the pipelined guesses `--pipe-depth 4`, no draft file) with Flint Pascal Q8 GGUF
  (`p065`). The dry run printed the two arms' lines, the same but for the binary.
- **The lane:** depths 0 and 8,192 tokens of the project's recorded agent text (sessions tagged `t1swift`, rendered by
  Flint's chat template). At 8,192 the prime read the prompt on an empty cache. At each depth 256 tokens at temperature
  0 twice: pass 1, the first request at the depth; pass 2, the same request again. Then once with the preset's sampler
  and a fixed seed. Every load started on a quiet rig (no llama process, every card under 100 MiB). The RAM watchdog
  ([scripts/ram_watchdog.sh](../../../scripts/ram_watchdog.sh), its default limits) guarded each server and logged the
  host's swap and MemAvailable every second; it stopped no load. The card log sampled every card every 0.5 s.
- **Times:** started 10:29:10; the servers loaded in 580 (warm-up), 582, 582, 580 and 582 s; `DEEP_DONE` at 11:22:04.

The run, from the repository's root on a machine that runs only ssh (`B` is the builds' folder on the rig, `MODEL`
the model file there; the recorded agent text here in `TEXT_LOCAL`):

```bash
RIG=rig WORK=<a folder on the rig> OUT=<out> SSH="timeout 900 ssh" \
  REF_BIN=$B/llama.cpp-20261124-eee615cdb-pascal-p106-v5-cand-b12674/bin/llama-server \
  NEW_BIN=$B/llama.cpp-20261125-caf27fdae-pascal-p106-v5-cand-b12723/bin/llama-server \
  MODEL=<flint-pascal-Q8.gguf> TEXT_LOCAL=<proxy.jsonl.bodies.gz> \
  STEP=start bash docs/data/2026-12-15_r260_flint_b12723/run/r260.sh
# then STEP=wait (SSH="timeout 10800 ssh"), and STEP=collect with the same RIG, WORK and OUT
```

The tables (Python 3's standard library only; `T` a scratch folder for the card summaries):

```bash
python3 -I docs/data/2026-12-15_r260_flint_b12723/run/r260_tables.py <out> --out-dir docs/data/2026-12-15_r260_flint_b12723
# clocks.tsv: scripts/card_table.py on each timed load's requests (from the server up to the load's end)
python3 -I scripts/card_table.py <out>/cards.csv --since <server up> --until <load done> --tsv $T/cards_<load>.tsv
```

`table.md`, `classes.tsv` and `requests.csv` are the lane's own output (`bench/deep_lane/deep_table.py`).

## Files

| File | What |
|---|---|
| [r260.md](r260.md) | the step per depth and request, each load by value, over every greedy request and with the sampler, with the class; the prompt read; the host's memory per load; swap during each load's decode requests |
| [classes_step.tsv](classes_step.tsv) | the classed rows of `r260.md` (step and prompt read) as a table |
| [steps.tsv](steps.tsv) | every timed decode and sampler request: steps, generation time, step time, reply ids' md5, and the host's swap while it ran (the watchdog's samples inside the request) |
| [prompts.tsv](prompts.tsv) | every timed request that read prompt tokens: tokens read, time, ms a token, tok/s |
| [memory.tsv](memory.tsv) | per load: MemAvailable and swap before the load, at the watchdog's first sample, with the server up, and the load's worst |
| [clocks.tsv](clocks.tsv) | per timed load: each card's busy SM clock median, busy samples below 1,800 MHz, busy samples with the power cap as a clock reason, peak power, each card's most memory used |
| [table.md](table.md), [classes.tsv](classes.tsv) | the deep lane's tables and classes: generation, prompt reading, the step, the sampler pass, the checks |
| [requests.csv](requests.csv) | one line per request of every load (no recorded text: token counts, times, md5s) |
| [run/r260.sh](run/r260.sh) | the run: the lane's two arms, one build each, with the dry-run check |
| [run/r260_tables.py](run/r260_tables.py) | the step, prompt, memory and swap tables (committed before the run's results were read) |

## Provenance and licence

Measured by this project on its own rig; the tables and scripts are this repository's. The prompts are cut from this
project's own recorded agent sessions (the v3.0 release check), sent as token ids; their text is not reproduced here.
The model is this project's Flint Pascal Q8 GGUF, made from Unsloth's Q8_0 of Flint (Apache-2.0). Raw server logs,
the card log and the replies are not published.
