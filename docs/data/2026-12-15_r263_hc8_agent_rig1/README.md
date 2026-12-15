# Flash-Next's hyper-connections in 8 bits on nine P106s (R263, Q1986, 2026-12-15)

What this measured: Qwen3.8-Flash-Next's v5 preset on two files, on nine P106-090 cards, with the coding-agent check.
- **The unmodified file:** UkisAI's Swift-1.5 GSQ-RCO Q2_0, the file the v5 preset serves. Its hyper-connection
  projections are BF16.
- **The 8-bit file:** the same file with the hyper-connection projections retyped BF16 → Q8_0 and the router
  F32 → F16, every other tensor byte for byte (Q218's retype, `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-hcq8`;
  [2026-11-03_retype](../2026-11-03_retype/README.md)). It puts 725,729,280 B (692.1 MiB) less on the cards.

C1237 made the 8-bit file again, byte for byte, and found no measurable quality cost against the Swift-1.5 Q8_0
([2026-12-15_c1237_hc8_kld](../2026-12-15_c1237_hc8_kld/README.md)). On v3's engine the same file gave 1.10× at
equal work ([2026-11-03_retype_agent](../2026-11-03_retype_agent/README.md)). This is its speed on v5's engine.
Registry row [Q1986](../../../quants/experiments.md).

**Result: a loss on the P106, so the v5 preset keeps the maker's file.** With the 8-bit file, a decode step takes
9.71 ms longer and generation is 6.4 % slower. Prompts read faster, and the cards hold 692 MiB less, but the slower
step outweighs that.
- **The decode step:** 124.07 and 124.52 ms with the 8-bit file against 113.84 and 115.34 with the unmodified one
  (+9.71 ms, +8.5 %). It is a loss in every context bucket, by 10.12 to 11.45 ms.
- **A task at equal work:** 1.73 and 1.71 minutes against 1.62 and 1.69 (+3.9 %). That alone is negligible by the
  rule, because the unmodified runs' spread is 0.07 minutes and the difference is 0.065.
- **Generation:** 26.41 and 26.74 tok/s against 29.08 and 27.72 (−6.4 %, a loss).
- **Prompts are faster.** On the 11 turns that all four runs read alike (9,971 new tokens), prompts took 62.80 and
  61.90 s against 67.61 and 66.00 (−6.7 %, a gain). Prompt tok/s was 159.9 and 162.6 against 155.4 and 149.6 (+5.7 %,
  a gain). The first-token median was 2.62 and 2.26 s against 3.24 and 3.30 (a gain).
- **Memory:** the nine cards hold 45,620 and 45,614 MiB after the load against 46,308 and 46,308 (688 and 694 MiB
  less). That is 70 to 86 MiB less on each of cards 0 to 7 and 37 MiB less on card 8.
- **Replies:** all 12 tasks passed in all four runs. The 8-bit file's sums differ, so its replies part from the
  unmodified file's.

**Why the step is slower is not measured here.** On v3's engine, the BF16 projections went through llama.cpp's own
BF16 kernel (`mul_mat_vec_f`) at about 20 GB/s on these rows, and that is what the 8-bit file beat; its retyped
320-wide Q8_0 up projections ran at about 18 GB/s there (Q604). v5's engine reads the BF16 rows with the Pascal BF16
kernel (Q546, `GGML_CUDA_MMVF_PASCAL=1` by default), which reached 157 to 159 GB/s on them on one P106. Q2006 (R270)
profiles both files' decode and verify passes on the cards to find where the 9.71 ms go.

## The coding-agent check

- **Engine:** `eee615cdb` (`pascal-p106-v5-cand-b12674`, the build the v5 preset runs on), `llama-server` md5
  `2727faf28b5b34dfe42399a9d431da67`. All four runs used this one build.
- **Model:** UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, in two forms:
  - unmodified: shards 1 and 2 of 10,998,979,680 and 26,750,834,816 B;
  - 8-bit: shards 1 and 2 of 10,797,948,000 and 26,226,137,216 B, md5 `d8118668cbb7f8e24e7ae28281c6ccb7` and
    `9157bcfa939a7a1a52c7762b381f90ae` (checked on the rig before the runs; the same as Q218's and C1237's).

  Both files share the same shard 3, the n-gram table (28,800,138,432 B), through a link. One rig at stock clocks
  (power limit 75 W, 1,911 MHz maximum), one boot.
- **The preset:** [release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env) at commit
  `58925112` (unchanged since `38591d18`): 43 switches, `-c 131072`, `-ts 6,6,6,6,5,6,5,6,3`, the MTP draft of up to
  3 tokens.
- **Runs:** through [bench/agent_check/preset_agent.sh](../../../bench/agent_check/preset_agent.sh), alternated:
  `pre` 16:21–16:46, `hc8` 16:46–17:09, `pre2` 17:09–17:41, `hc82` 17:41–18:09.
  - The script takes one model a call, so [run/launch_agent.sh](run/launch_agent.sh) makes each run its own call into
    the same output folders, then one call for the report over the four runs.
  - The dry run wrote the same server line for all four runs (md5 `ac4536bb4c6863494a156ec328fca79f`,
    [run/dry_lines.txt](run/dry_lines.txt)). Only `-m` differs, which the harness adds.
  - Each server's log names the file it loaded: the unmodified first shard for `pre` and `pre2`, the 8-bit one for
    `hc8` and `hc82`. Each start-up list shows the preset's 43 switches.
  - The servers answered 310, 297, 312 and 302 s after their start.
- **Client:** the laptop, with its own client folders and ports. Each run had 12 tasks (the release check's task set),
  with a 12-minute cap and a turn cap a task.

### Results

Each run by value: the 8-bit file (`hc8`, `hc82`) | the unmodified file (`pre`, `pre2`). The class is
[bench/agent_check/class_arms.py](../../../bench/agent_check/class_arms.py)'s: a gain or a loss only where the
difference of the means is beyond the larger of the two arms' spreads (the difference between an arm's two runs).

| Measure | 8-bit file | Unmodified | Difference | Class |
|---|---|---|---:|---|
| tasks passed | 12/12, 12/12 | 12/12, 12/12 | | |
| minutes a task at equal work (`pre`'s work) | 1.73, 1.71 | 1.62, 1.69 | +3.9 % | negligible |
| generation tok/s | 26.41, 26.74 | 29.08, 27.72 | −6.4 % | **loss** |
| prompt tok/s | 159.9, 162.6 | 155.4, 149.6 | +5.7 % | gain |
| first token median s | 2.62, 2.26 | 3.24, 3.30 | −25.4 % | gain |
| first token p90 s | 8.28, 8.33 | 8.77, 9.32 | −8.2 % | gain |
| first token on a task's first turn, median s | 4.59, 4.57 | 4.99, 5.11 | −9.3 % | gain |
| prompt tokens read a task | 3,092, 3,385 | 3,367, 4,660 | −19.3 % | negligible |
| longest first-token wait s | 19.71, 19.66 | 20.45, 20.04 | −2.8 % | gain |
| card joules a task at equal work | 35,868, 35,644 | 33,593, 35,431 | +3.6 % | negligible |
| card joules a generated token | 17.63, 16.54 | 16.82, 17.48 | −0.4 % | negligible |
| draft acceptance | 0.756, 0.775 | 0.768, 0.730 | | |
| tokens a step | 3.27, 3.33 | 3.31, 3.19 | | |
| minutes, all tasks | 17.4, 22.6 | 19.4, 26.0 | | |

([agent.tsv](agent.tsv), [classes.tsv](classes.tsv))

- **The loss is in the decode step, not in the work.** Draft acceptance and tokens a step are alike in all four runs,
  but each step takes longer (below). With the 8-bit file's own work held fixed instead of `pre`'s
  ([agent_ref_hc8.tsv](agent_ref_hc8.tsv), [classes_ref_hc8.tsv](classes_ref_hc8.tsv)), a task takes 1.45 and 1.43
  minutes against 1.36 and 1.42 (+3.6 %, negligible by the rule).
- **Prompts gain on the same inputs.** 11 turns read the same new tokens on the same cached prefix in all four runs:
  each task's first turn except one, 9,971 new tokens in all. They took 62.80 and 61.90 s with the 8-bit file
  against 67.61 and 66.00 s without, 6.298 and 6.208 ms a token against 6.781 and 6.619 (−6.7 %, a gain;
  [same_prompts.tsv](same_prompts.tsv)). The hyper-connection products run in every prompt micro-batch too; which
  kernels make them faster there is not profiled.
- **The minutes for all tasks follow what each run generated.** `bugfix-javascript-complex-numbers` took 9.2 minutes
  and 30 turns in `pre2`, against 0.7 to 0.8 minutes and 5 or 6 turns in the other three runs ([compare.md](compare.md),
  per task prompt tokens in [prompt_by_task.tsv](prompt_by_task.tsv)). No task ran to a cap
  ([capped.tsv](capped.tsv)).

### The decode step by context

Each request falls in the bucket of its middle context (its start plus half the tokens it generated). The ms a decode
step come from the draft's accepted tokens and mean length ([steps.md](steps.md), [classes_steps.tsv](classes_steps.tsv),
R267's [steps_replay.py](../2026-12-15_r267_rs_replay_agent/run/steps_replay.py)):

| Middle context (cells) | 8-bit file | Unmodified | Requests | Difference, class |
|---|---|---|---|---|
| 0 to 3,999 | 125.06, 124.65 | 113.59, 113.31 | 17, 17 / 17, 19 | +11.41, loss |
| 4,000 to 7,999 | 123.84, 124.30 | 114.08, 113.82 | 43, 42 / 43, 40 | +10.12, loss |
| 8,000 to 15,999 | 127.25, 125.76 | 113.54, 116.56 | 4, 11 / 7, 10 | +11.45, loss |
| all | 124.07, 124.52 | 113.84, 115.34 | 64, 70 / 67, 88 | +9.71, loss |

Only `pre2` had requests of 16,000 cells and more (19 requests, 119.14 ms a step), which is why its overall figure is
the higher of the two. The step is longer by about the same in every bucket, as a fixed cost a pass would be.

### Each card's memory

The card log gives the used MiB at the first sample after the server answered, and the highest until the run's end
([mem_cards.tsv](mem_cards.tsv), [mem_cards_diff.tsv](mem_cards_diff.tsv), [mem_cards_sum.tsv](mem_cards_sum.tsv),
R267's [mem_cards.py](../2026-12-15_r267_rs_replay_agent/run/mem_cards.py)).

| Card | After the load, 8-bit file | Unmodified | Peak, 8-bit file | Unmodified |
|---|---|---|---|---|
| 0 | 5,072, 5,072 | 5,158, 5,158 | 5,164, 5,180 | 5,266, 5,266 |
| 1 | 5,300, 5,300 | 5,386, 5,386 | 5,374, 5,388 | 5,474, 5,474 |
| 2 | 5,008, 5,008 | 5,094, 5,094 | 5,086, 5,102 | 5,188, 5,188 |
| 3 | 5,316, 5,316 | 5,402, 5,402 | 5,390, 5,404 | 5,490, 5,490 |
| 4 | 4,288, 4,288 | 4,358, 4,358 | 4,360, 4,374 | 4,444, 4,444 |
| 5 | 5,026, 5,026 | 5,110, 5,110 | 5,104, 5,120 | 5,204, 5,204 |
| 6 | 4,602, 4,602 | 4,672, 4,672 | 4,662, 4,672 | 4,742, 4,742 |
| 7 | 5,036, 5,036 | 5,122, 5,122 | 5,114, 5,130 | 5,216, 5,216 |
| 8 | 5,972, 5,966 | 6,006, 6,006 | 6,034, 6,038 | 6,072, 6,072 |
| all nine | 45,620, 45,614 | 46,308, 46,308 | 46,288, 46,408 | 47,096, 47,096 |

Every card holds less with the 8-bit file, a gain on each, about 14 MiB a layer: 84 to 86 MiB on the cards with six
layers, 70 on the two with five, 37 on the last card with three (`-ts 6,6,6,6,5,6,5,6,3`).

### Health

- All four loads were valid, with 0 graph reallocations, 0 malformed of 276 tool calls and no NaN.
- The RAM watchdog stopped nothing. Its lowest MemAvailable was 293 and 299 MiB with the 8-bit file, 373 and 319
  without.
- Every run swapped from its first prompt on: up to 856 and 942 MiB with the 8-bit file, 480 and 523 MiB without. Each
  run freed it when its server stopped, and the next began at 29 to 32 MiB. On R264's runs of the same preset, a run
  that swapped up to 982 MiB took the same step as one that swapped nothing
  ([2026-12-15_r264_hc_fused_rig1](../2026-12-15_r264_hc_fused_rig1/README.md)).
- The report's go/no-go ([gonogo.md](gonogo.md)) is GO on everything except memory. That NO-GO comes from the host's
  lowest sample, 294 MB, and every Flash-Next run of this preset gets it.

## Files

| File | What it holds |
|---|---|
| [agent.tsv](agent.tsv), [classes.tsv](classes.tsv) | the four runs side by side (`bench/agent_check/agent_tables.py`, `pre`'s work held fixed) and the 8-bit file's class against the unmodified file |
| [agent_ref_hc8.tsv](agent_ref_hc8.tsv), [classes_ref_hc8.tsv](classes_ref_hc8.tsv) | the same with `hc8`'s work held fixed |
| [steps.md](steps.md), [classes_steps.tsv](classes_steps.tsv) | ms a decode step by context bucket per run, and its class |
| [mem_cards.tsv](mem_cards.tsv), [mem_cards_diff.tsv](mem_cards_diff.tsv), [mem_cards_sum.tsv](mem_cards_sum.tsv) | each card's memory after the load and at its peak per run, the 8-bit file's difference per card, and the nine cards summed |
| [same_prompts.tsv](same_prompts.tsv), [prompt_by_task.tsv](prompt_by_task.tsv) | prompt seconds on the turns every run read alike, and the prompt tokens each run read per task |
| [capped.tsv](capped.tsv) | the tasks that ran to a cap (none) |
| [compare.md](compare.md), [report_table.md](report_table.md), [gonogo.md](gonogo.md) | the release check's report: per task and per run, its summary table, its go/no-go |
| [run/launch_agent.sh](run/launch_agent.sh) | the launcher: one call a run with its file, then the report; client ports and folders; the rig's start and end state |
| [run/dry_lines.txt](run/dry_lines.txt) | the server line the dry run wrote for each run, with its md5 and the file each run loads |
| [run/tables.sh](run/tables.sh) | the tables, from the collected output |

## Commands

The engine is the rig tarball of `pascal-p106-v5-cand-b12674` at `eee615cdb`
(`llama.cpp-20261124-eee615cdb-pascal-p106-v5-cand-b12674.tar.gz`, md5 `575ef3c702f69f14d7d3022c1287c38f`), unpacked
in the rig's `/opt/llama-builds/`. The 8-bit file is made from the unmodified one with
[scripts/gguf_retype.py](../../../scripts/gguf_retype.py) as in [2026-11-03_retype](../2026-11-03_retype/README.md)
(its `run/retype.sh`), and checked by its md5s above. The commands below run from a snapshot of this repository at
`58925112` plus this folder.

The agent check (about 1 hour 50 minutes for the four runs), with `WORK` a local folder holding the snapshot as
`repo/` and `MODELS` the rig's folder holding `swift_q2_0/`, `swift_q2_0_hcq8/` and the MTP draft:

```bash
WORK=... RIG=rig MODELS=... DRY=1 bash run/launch_agent.sh
setsid -f nohup env WORK=... RIG=rig MODELS=... bash run/launch_agent.sh >> run.log 2>&1 < /dev/null
```

The tables, from the repository's root, with `OUT` the check's collected `agent/` folder (`WORK/agent-hc8/out/agent`):

```bash
bash docs/data/2026-12-15_r263_hc8_agent_rig1/run/tables.sh $OUT tables
```

## Provenance and licence

Measured by this project on its own rig; the tables and scripts are this repository's. The agent check's tasks are
the bench's own ([bench/agent_check](../../../bench/agent_check/README.md)), from Exercism's tracks under the MIT
licence. The model is UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, under the makers'
licences; the 8-bit file is this project's retype of it.
