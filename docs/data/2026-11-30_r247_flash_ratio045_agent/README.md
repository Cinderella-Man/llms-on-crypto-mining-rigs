# Flash-Next's agent check of `_MIN_RATIO=0.45` (R247, Q1935, 2026-11-30)

What this measured: the coding-agent check (`bench/agent_check`) of Qwen3.8-Flash-Next's v5 preset as it stands,
whose sparse attention takes a four-token verify pass from a cache view of 3,840 cells
(`GGML_CUDA_FATTN_SPARSE_PASCAL_MIN_RATIO=0.45`), against the same preset with the ratio at 0.5, which takes it from
4,352 cells. The preset took 0.45 on 2026-11-26 after R245's deep lane
([2026-11-26_r245_flash_ratio2](../2026-11-26_r245_flash_ratio2/README.md): a step 1.30 ms shorter at 3,584 tokens and
0.82 at 3,840, slower on no step figure); this run is its agent check. Registry row
[Q1935](../../../quants/experiments.md).

**Result: negligible. The preset's 0.45 is neither faster nor slower than 0.5 on the coding agent beyond the spread of
the runs.** A task at equal work took 1.91 and 1.93 minutes with 0.45 against 1.86 and 1.91 with 0.5 (+1.9 %, within
the spread of 0.05). Generation is negligible too. Two measures class as a loss by the rule, prompt reading and the
cards' joules a task at equal work, but both come from the mix of turns, not the ratio:
- the ratio acts only on attention calls of 8 query tokens or fewer, and no turn in these runs read fewer than 19 new
  tokens;
- the 12 prompts that every run read on the same cache took 73.95 and 74.22 s with 0.45 against 74.05 and 74.18
  with 0.5;
- with the task that ran to its turn cap in `pre2` left out of every run, both measures are negligible.

In the band of context where only 0.45 runs the sparse kernel (3,585 to 4,352 cells), a decode step took 112.28 and
112.54 ms against 113.83 and 112.71: 0.86 ms shorter, the direction R245 measured, but within the spread.

## The runs

- **Engine:** `eee615cdb` (`pascal-p106-v5-cand-b12674`), the build of the 2026-11-28 hop lanes, `llama-server` md5
  `2727faf28b5b34dfe42399a9d431da67`.
- **Model:** UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, on nine P106-090 cards (one
  rig, stock clocks, power limit 75 W), one boot.
- **The preset:** [release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env) at commit `ec0311ea`
  (unchanged since `38591d18`): 43 switches, among them the hop ring in 4 chunks (`GGML_CUDA_HOP_CHUNKS=4`) and the
  mailbox for hops up to 64 KiB (`GGML_CUDA_HOP_MAILBOX=1`, `GGML_CUDA_HOP_MAILBOX_MAX_KB=64`), `-c 131072`.
- **Arms**, through [bench/agent_check/preset_agent.sh](../../../bench/agent_check/preset_agent.sh), alternated:
  `pre` 16:37–17:04, `c05` 17:04–17:31, `pre2` 17:31–18:07, `c052` 18:07–18:41. `pre` and `pre2` start the preset's
  line; `c05` and `c052` the same line with `GGML_CUDA_FATTN_SPARSE_PASCAL_MIN_RATIO=0.5`. The dry run wrote the lines
  first ([run/dry_lines.txt](run/dry_lines.txt)); they differ in that one word, and each server's start-up list of
  switches shows 43 set with its ratio.
- **Client:** the laptop, with its own container prefix, client folders and ports, 12 tasks a run (the release
  check's task set), a 12-minute and a turn cap a task.

## Results

Each run by value: the preset (`pre`, `pre2`) | 0.5 (`c05`, `c052`). The class is
[bench/agent_check/class_arms.py](../../../bench/agent_check/class_arms.py)'s: a gain or a loss only where the
difference of the means is beyond the larger of the two arms' spreads (the difference between an arm's two runs).

| Measure | 0.45 (the preset) | 0.5 | Difference | Class |
|---|---|---|---:|---|
| tasks passed | 12/12, 11/12 | 12/12, 12/12 | | |
| minutes a task at equal work (`pre`'s work) | 1.91, 1.93 | 1.86, 1.91 | +1.9 % | negligible |
| generation tok/s | 28.51, 28.10 | 29.04, 28.26 | −1.2 % | negligible |
| prompt tok/s | 147.7, 148.5 | 155.5, 152.8 | −3.9 % | loss (the turn mix, below) |
| first token median s | 2.47, 2.38 | 3.18, 2.82 | −19.2 % | gain (the turn mix, below) |
| first token p90 s | 8.30, 8.42 | 8.39, 8.38 | −0.3 % | negligible |
| first token on a task's first turn, median s | 4.93, 5.13 | 4.97, 5.03 | +0.6 % | negligible |
| longest first-token wait s | 19.67, 19.75 | 19.90, 19.80 | −0.7 % | gain (−0.14 s) |
| card joules a task at equal work | 39,244, 39,702 | 38,430, 39,027 | +1.9 % | loss (the turn mix, below) |
| minutes, all tasks | 22.9, 31.6 | 23.1, 29.3 | | |

- **The task that ran to its cap:** in `pre2`, `bugfix-javascript-complex-numbers` ran to the turn cap (41 turns,
  708 s, failed); it passed in 5 to 7 turns elsewhere (0.6, 1.7 and 1.5 minutes). The same task ran to its time limit
  in one of the preset's runs on 2026-11-30's agent check of the mailbox and on C1175's: it is a task that sometimes
  loops, whatever the setting. Its 41 turns of small prompts (75 of `pre2`'s 105 turns read under 600 new tokens) pull
  `pre2`'s prompt reading down and its turn count up. Other long tasks follow what each run generated:
  `bugfix-python-scale-generator` 8.7 minutes in `pre` (2.2, 2.0, 2.9 elsewhere),
  `bugfix-javascript-variable-length-quantity` 8.3 and 11.0 in `c05` and `c052` (2.8 and 4.6 in the preset's runs)
  ([compare.md](compare.md)).
- **Prompt reading is the turn mix, not the ratio.** The engine's sparse attention
  ([fattn-sparse-pascal.cu](https://github.com/Cinderella-Man/miner-llama/blob/eee615cdb/ggml/src/ggml-cuda/fattn-sparse-pascal.cu))
  applies `_MIN_RATIO` only to decode and verify calls (8 query tokens or fewer); prompt micro-batches follow
  `_PROMPT_MIN_RATIO`, which neither arm changes, and the fewest new tokens a turn read was 19. The turns that read
  the same new tokens on the same cached length in all four runs (12 turns, 11 of them a task's first, 11,676 tokens)
  took 73.95 and 74.22 s against 74.05 and 74.18 (−0.0 %, negligible; [same_prompts.tsv](same_prompts.tsv)). The
  prompt reading per new token by size ([prompt_buckets.tsv](prompt_buckets.tsv)) differs with each bucket's own
  sizes and depths, in both directions.
- **The first-token median is the turn mix too:** the median over all turns mixes a task's first turns (median 4.93
  and 5.13 s against 4.97 and 5.03, negligible) with the later turns (2.13 and 2.23 s against 2.20 and 2.28,
  negligible against spreads of 0.10 and 0.08), so it moves with how many turns of each kind a run had.
- **Left out of every run, the task that ran to its cap changes the two losses to negligible**
  ([agent_skip_runaway.tsv](agent_skip_runaway.tsv), [classes_skip_runaway.tsv](classes_skip_runaway.tsv)): a task
  at equal work 2.02 and 1.96 minutes against 1.97 and 2.03 (−0.5 %), generation 28.47 and 29.60 tok/s against 29.24
  and 28.28 (+1.0 %), prompts 148.3 and 150.5 against 152.3 and 149.3 (−0.9 %), first token median 2.39 and 2.47 s
  against 3.10 and 2.40 (negligible), card joules a task at equal work 41,599 and 40,230 against 40,616 and 41,486
  (−0.3 %), all negligible. The longest wait stays a gain (−0.14 s), and the card joules a generated token (15.01
  against 14.46 mean) class as a loss there: a session measure that spreads each run's prompt and idle energy over
  the tokens it generated, not the work held fixed.
- **0.5's work held fixed** (`c05`'s instead of `pre`'s; [agent_ref_c05.tsv](agent_ref_c05.tsv),
  [classes_ref_c05.tsv](classes_ref_c05.tsv)): a task at equal work 1.97 and 1.99 minutes against 1.92 and 1.97
  (+1.8 %, negligible); the other classes as with `pre`'s work.

### The decode step where the ratios differ

A four-token verify call reads a cache view that grows in steps of 256 cells; 0.45 puts it on the per-token sparse
kernel from a view of 3,840 cells, 0.5 from 4,352. Each request in the bucket of its middle context (its start plus
half the tokens it generated), ms a decode step ([steps_ratio.md](steps_ratio.md), [classes_steps.tsv](classes_steps.tsv),
[run/steps_ratio.py](run/steps_ratio.py)):

| Middle context (cells) | 0.45 (the preset) | 0.5 | Requests | Difference, class |
|---|---|---|---|---|
| 0 to 3,584 (both dense) | 112.55, 112.32 | 112.13, 112.02 | 15, 12 / 14, 16 | +0.36, loss |
| 3,585 to 4,352 (only 0.45 sparse) | 112.28, 112.54 | 113.83, 112.71 | 13, 8 / 11, 10 | −0.86, negligible |
| 4,353 to 7,999 (both sparse) | 112.25, 112.60 | 112.74, 112.17 | 26, 39 / 32, 29 | −0.03, negligible |
| 8,000 to 15,999 | 114.16, 114.88 | 113.99, 113.87 | 7, 21 / 3, 12 | +0.59, negligible |
| 16,000 and up | 117.13, 118.76 | 117.24, 116.17 | 5, 25 / 3, 3 | +1.24, negligible |
| all | 113.43, 114.49 | 113.47, 113.46 | 66, 105 / 63, 70 | +0.49, negligible |

- In the band where only 0.45 runs the sparse kernel the step is 0.86 ms shorter (R245's deep lane: 1.30 and 0.82),
  within 0.5's spread of 1.12 ms; with 8 to 13 requests a run the band is a small share of a task.
- Under 3,585 cells both ratios run the same kernels, so the 0.36 ms there, a loss by the rule because both spreads
  happen to be small (0.23 and 0.11), is the variation between runs, not the ratio; a request is placed by its middle,
  and those that end in the band run fewer steps there than the band's own requests.

### Health

All four loads valid; the RAM watchdog stopped nothing (lowest MemAvailable 230 and 234 MiB with 0.45, 262 and 279
with 0.5; swap 26 MiB throughout); 0 graph reallocations; 0 malformed of 283 tool calls; no NaN. The report's
go/no-go ([gonogo.md](gonogo.md)) is NO-GO on memory, as in every Flash-Next run of this preset, and on the proxy
rows, because the task that ran to its cap has one request without a reply.

## Files

| File | What it holds |
|---|---|
| [agent.tsv](agent.tsv), [classes.tsv](classes.tsv) | the four runs side by side (`bench/agent_check/agent_tables.py`, `pre`'s work held fixed) and the preset's class against 0.5 |
| [agent_skip_runaway.tsv](agent_skip_runaway.tsv), [classes_skip_runaway.tsv](classes_skip_runaway.tsv) | the same without `bugfix-javascript-complex-numbers` in any run |
| [agent_ref_c05.tsv](agent_ref_c05.tsv), [classes_ref_c05.tsv](classes_ref_c05.tsv) | the same with `c05`'s work held fixed |
| [steps_ratio.md](steps_ratio.md), [classes_steps.tsv](classes_steps.tsv) | ms a decode step by context bucket per run, and its class |
| [same_prompts.tsv](same_prompts.tsv), [prompt_buckets.tsv](prompt_buckets.tsv) | prompt seconds on the turns every run read alike, and prompt reading by the turn's new tokens |
| [capped.tsv](capped.tsv) | the tasks that ran to a cap |
| [compare.md](compare.md), [report_table.md](report_table.md), [gonogo.md](gonogo.md) | the release check's report: per task and per arm, its summary table, its go/no-go |
| [run/launch_agent.sh](run/launch_agent.sh) | the launcher (arms, client ports and folders, the 4-hour timeout, the rig's start and end state) |
| [run/dry_lines.txt](run/dry_lines.txt) | the two server lines the dry run wrote, with their md5 |
| [run/tables.sh](run/tables.sh), [run/steps_ratio.py](run/steps_ratio.py) | the tables from the collected output |

## Commands

From a snapshot of this repository at `ec0311ea` in `WORK/repo`:

```bash
WORK=... TAG=c05 CAND_ENV="GGML_CUDA_FATTN_SPARSE_PASCAL_MIN_RATIO=0.5" RIG=rig PORTS=2 DRY=1 bash run/launch_agent.sh
setsid -f nohup env WORK=... TAG=c05 CAND_ENV="GGML_CUDA_FATTN_SPARSE_PASCAL_MIN_RATIO=0.5" RIG=rig PORTS=2 \
  bash run/launch_agent.sh >> run.log 2>&1 < /dev/null
```

The tables, from the repository's root, with `OUT` the check's collected `agent/` folder (`WORK/agent-c05/out/agent`):

```bash
bash docs/data/2026-11-30_r247_flash_ratio045_agent/run/tables.sh $OUT tables
```

## Provenance and licence

Measured by this project on its own rig; the tables and scripts are this repository's. The agent check's tasks are
the bench's own ([bench/agent_check](../../../bench/agent_check/README.md)), from Exercism's tracks under the MIT
licence. The model is UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, under the makers'
licences.
