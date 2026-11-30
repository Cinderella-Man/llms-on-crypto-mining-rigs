# R257: Flash-Next's decode step on upstream b12723 against b12674, on the deep lane (2026-11-30)

Registry row [Q1975](../../../quants/experiments.md), part of the merge of upstream llama.cpp's tag b12723 into the v5
engine ([Q1851](../../../quants/experiments.md)). Flash-Next's coding-agent check on the b12723 candidate
([2026-11-30_c1118_flash_agent_b12723](../2026-11-30_c1118_flash_agent_b12723/README.md)) passed 12 of 12 tasks at
the same time a task, but its decode step was 1.1 % slower than in two runs on the b12674 candidate (114.27 ms against
113.14 and 112.81), a loss by the class rule. That run also moved much more of the 4 GB host's memory to swap (1,109
MiB against 442 and 9), and on that boot the runs that swapped most had the slowest steps, so one agent run could not
tell the engine from the host. This run puts the two builds side by side on the deep lane
([bench/deep_lane](../../../bench/deep_lane/README.md)), alternated on one boot, with every load's swap logged.

**The 1.1 % does not come back. Over every greedy decode request b12723's step is as fast as b12674's (negligible), and
b12723 did not swap more. The only load that swapped, one of b12674's, had the run's two slowest requests, so the gate's
loss was most likely the host's swap.** Each value below is one load; the loads ran in the order `ref1` (b12674),
`new1` (b12723), `ref2` (b12674), `new2` (b12723), after an untimed warm-up load of b12674
([r257.md](r257.md), [table.md](table.md)):

- **The step over every greedy decode request** (6 requests a load, the steps of all three depths pooled): 107.42 and
  107.01 ms on b12723 against 107.19 and 107.76 on b12674 (−0.26 ms, −0.24 %; spread 0.57): **negligible**. With the
  sampler pass too: 107.10 and 106.78 against 107.04 and 108.50: negligible.
- **Per depth and request** (the lane's own class, [classes.tsv](classes.tsv)): five of the six points are negligible
  and one is a loss. The loss is the repeated request at 4,096 tokens: 108.53 and 108.11 ms against 107.93 and 107.64
  (+0.53 ms, +0.49 %; spread 0.42). On the repeated request at 8,192 tokens both b12723 loads were also above both b12674
  loads, by less than the spread (108.74 and 108.55 against 108.44 and 108.48, +0.18 ms; spread 0.19). At depth 0 the
  repeated request took 99.59 and 98.34 against 98.35 and 98.45. On the first request at each depth the means differ
  by −0.45 ms at 4,096 and −3.29 ms at 8,192 (that one is `ref2`'s slow request, under "Swap") and +0.13 ms at
  depth 0, all negligible. One loss among points that
  are otherwise negligible classes the arm as negligible with that loss named, as the hop lanes class their arms
  ([the mailbox's settings](../2026-11-28_hop_speedup/README.md#the-mailboxs-settings-rig-2-2026-11-30-13571526)).
  The repeated-request pattern is registered to look into on its own (Q1976).
- **Generation:** 26.48 and 26.58 tok/s over all depths against 26.54 and 26.40 (+0.2 %), negligible at every depth.
  **Prompt reading:** negligible at every depth (4,032 tokens at 194.1 and 199.7 tok/s against 195.8 and 192.9; 4,356
  tokens on a cached 3,772 at 213.4 and 206.3 against 216.6 and 213.5).
- **The same tokens:** both builds wrote the same greedy reply on every pass and load at every depth, and the draft
  accepted the same tokens in every load (for example 166 of 264 on both requests at 4,096), so every step above
  compares the same work. No graph reallocation in any load; the sampler pass wrote the same reply in all four loads.
- **Swap** ([memory.tsv](memory.tsv), [steps.tsv](steps.tsv)): the most swap in use during a load was 51 and 52 MiB on
  b12723 against 38 and 340 on b12674. The timed loads started with 28, 38, 50 and 51 MiB in swap and 3,093, 3,089,
  3,112 and 3,161 MiB available (`ref1`, `new1`, `ref2`, `new2`). In `ref2` swap grew from 51 to 340 MiB from the
  4,096-token prompt on: 102 MiB after that prompt, 181 after the requests at 4,096, 293 after the 8,192-token prompt,
  340 during the sampler request at 8,192. Its first request at 8,192 tokens, right after that prompt moved 112 MiB to
  swap, took 119.74 ms a step (the other three loads 112.89, 112.92 and 113.12). Its sampler request at 8,192, while
  47 MiB more went to swap, took 122.50 ms (the others 110.40, 110.41 and 110.17). Swap does not slow every request:
  `ref2`'s three requests at 4,096 ran while swap grew from 102 to 181 MiB and took 115.06, 107.64 and 109.75 ms, at
  most 0.11 ms slower than the other three loads. During b12723's requests at most 5 MiB went to swap within 10 s.
  The server's memory was the same on both builds: every card held the same MiB with the server up in all four loads,
  each server log shows the same one fallback at 131,072 tokens (the MTP draft's
  hidden-row buffer keeps one half, `LLAMA_MTP_HROW_LAZY`), and MemAvailable with the server up was 803 and 874 MiB on
  b12674 and 836 and 833 on b12723.
- **Clocks** ([clocks.tsv](clocks.tsv)): the nine cards' busy SM clock, median per card, averaged 1,884.0, 1,884.0,
  1,885.4 and 1,886.8 MHz in `ref1`, `new1`, `ref2` and `new2`, with the same per-card medians within one clock step.

**For the merge:** the decode step is negligible on the deep lane, so the step no longer holds gate 12d (Q1851). The
agent check's other measures were already negligible.

## How it ran

- **Rig:** nine P106-090 cards at stock clocks (1,911 MHz core and 4,004 MHz memory at most), on the boot that ran gate
  12d, about six hours into it. Before the run the rig had no llama process, 0 MiB on every card and no Xid line
  in the kernel log; 20 MiB of swap were in use and 3,155 MiB available. After it the same (26 MiB in swap), with the
  run's folder removed.
- **Builds:** `ref` is the b12674 candidate `pascal-p106-v5-cand-b12674` `eee615cdb` (`llama-server` md5
  `2727faf28b5b34dfe42399a9d431da67`, build 13218); `new` is the b12723 candidate `pascal-p106-v5-cand-b12723`
  `caf27fdae`, its final build (`llama-server` md5 `664f7fecc154b80a90f830ba5e76f378`, build 13286), the one the P106
  check and the agent check ran. One driver ran both, each arm with its own binary (`ARM_BIN_ref`, `ARM_BIN_new`).
- **The line:** the v5 preset as it is
  ([release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env) at `4c0b16fc`: nine changes on
  v4.0's, the mailbox for hops up to 64 KiB the ninth), Swift Qwen3.8-Flash-Next Pascal Q2 GGUF's maker file (UkisAI's
  Swift-1.5 GSQ-RCO Q2_0, its n-gram table in a third shard) with the MTP draft, 131,072 tokens, `-ub 256`. The dry run
  printed the two arms' lines, the same but for the binary.
- **The lane:** depths 0, 4,096 and 8,192 tokens of the project's recorded agent text (sessions tagged `t1swift`),
  each depth read on top of the previous one's cache; at each depth 256 tokens at temperature 0 twice (pass 1, the
  first request at the depth; pass 2, the same request again), then once with the preset's sampler and a fixed seed.
  Every load started on a quiet rig (no llama process, every card under 100 MiB). The RAM watchdog
  ([scripts/ram_watchdog.sh](../../../scripts/ram_watchdog.sh), its default limits) guarded each server and logged the
  host's swap and MemAvailable every second; it stopped no load. The card log sampled every card every 0.5 s.
- **Times:** started 19:20:17; the servers loaded in 309 (warm-up), 306, 309, 309 and 307 s; `DEEP_DONE` at 19:56:22.

The run, from the repository's root on a machine that runs only ssh (paths on the rig in `B` and `M`; the recorded
agent text here in `TEXT_LOCAL`):

```bash
RIG=rig WORK=<a folder on the rig> OUT=<out> \
  REF_BIN=$B/llama.cpp-20261124-eee615cdb-pascal-p106-v5-cand-b12674/bin/llama-server \
  NEW_BIN=$B/llama.cpp-20261125-caf27fdae-pascal-p106-v5-cand-b12723/bin/llama-server \
  MODEL=$M/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  MODEL_DRAFT=$M/mtp-Qwen3.8-Flash-Next-draft.gguf TEXT_LOCAL=<proxy.jsonl.bodies.gz> \
  STEP=start bash docs/data/2026-11-30_r257_b12723_step/run/r257.sh
# then STEP=wait, and STEP=collect with the same RIG, WORK and OUT
```

The tables (Python 3's standard library only; `T` a scratch folder for the card summaries):

```bash
python3 -I docs/data/2026-11-30_r257_b12723_step/run/r257_tables.py <out> --out-dir docs/data/2026-11-30_r257_b12723_step
# clocks.tsv: scripts/card_table.py on each timed load's requests (from the server up to the load's end)
python3 -I scripts/card_table.py <out>/cards.csv --since <server up> --until <load done> --tsv $T/cards_<load>.tsv
```

`table.md`, `classes.tsv` and `requests.csv` are the lane's own output (`bench/deep_lane/deep_table.py`).

## Files

| File | What |
|---|---|
| [r257.md](r257.md) | the step per depth and request, each load by value, over every greedy request and with the sampler, with the class; the host's memory per load; swap during each load's decode requests |
| [classes_step.tsv](classes_step.tsv) | the step's rows of `r257.md` as a table |
| [steps.tsv](steps.tsv) | every timed decode and sampler request: steps, generation time, step time, draft counters, reply ids' md5, and the host's swap while it ran (the watchdog's samples inside the request) |
| [memory.tsv](memory.tsv) | per load: MemAvailable and swap before the load, at the watchdog's first sample, with the server up, and the load's worst |
| [clocks.tsv](clocks.tsv) | per timed load: each card's busy SM clock median, busy samples below 1,800 MHz, busy samples with the power cap as a clock reason, peak power |
| [table.md](table.md), [classes.tsv](classes.tsv) | the deep lane's tables and classes: generation, the step on pass 1 and pass 2, prompt reading, the draft, the sampler pass, the checks |
| [requests.csv](requests.csv) | one line per request of every load (no recorded text: token counts, times, md5s) |
| [run/r257.sh](run/r257.sh) | the run: the lane's two arms, one build each, with the dry-run check |
| [run/r257_tables.py](run/r257_tables.py) | the step, memory and swap tables (committed before the run's results were read) |

## Provenance and licence

Measured by this project on its own rig; the tables and scripts are this repository's. The prompts are cut from this
project's own recorded agent sessions (the v3.0 release check), sent as token ids; their text is not reproduced here.
The model is UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, under the makers' licences.
Raw server logs, the card log and the replies are not published.
