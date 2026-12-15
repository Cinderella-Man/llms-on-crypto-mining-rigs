# Flash-Next's agent check of upstream's replay rollback (R267, Q1852, 2026-12-15)

What this measured: the coding-agent check (`bench/agent_check`) of Qwen3.8-Flash-Next's v5 preset as it stands,
whose verify pass keeps a copy of each recurrent layer's state for every drafted token so that a rejected token can be
rolled back, against the same preset with `LLAMA_RS_REPLAY=1`, upstream's replay (llama.cpp
[#31669](https://github.com/ggml-org/llama.cpp/pull/31669)): one state a sequence plus the last pass's inputs, and the
accepted tokens' state updates run again at the start of the next pass. C1119 made the replay safe with the fork's own
checkpoints and its in-place state read and checked it on a build machine: the same greedy tokens and about 100 MiB
less on each of three cards ([2026-12-15_c1119_rs_replay](../2026-12-15_c1119_rs_replay/README.md)). This is its speed
on the nine P106 cards. Registry row [Q1852](../../../quants/experiments.md).

**Result: negligible on the coding agent, with a small gain in the decode step and less memory on every card.** A
task at equal work took 2.09 and 2.09 minutes with the replay against 2.08 and 2.14 without (−0.9 %, within the
spread of 0.06). Generation, prompt reading, first-token times and the cards' energy are all within the spread too.
- **The decode step is 0.59 ms shorter:** 113.37 and 112.88 ms a step with the replay against 113.88 and 113.55 over
  all requests (−0.5 %), a gain by the rule (the spreads are 0.49 and 0.33). Each context bucket alone is within its
  spread. The estimate before the run was 4 to 6 ms a step, from a snapshot's 2.10 ms of a four-token pass in the
  November step map (Q1393); the step moved by a tenth of that.
- **Every card holds less:** after the load 10 to 46 MiB less a card (328 MiB over the nine), at the peak 10 to
  38 MiB less (278 MiB), the same to the MiB in both runs of each arm. C1119's three-card load saved 326 MiB over its
  three cards.
- **One work measure is a loss by the rule, from one task's path:** prompt tokens read a task, 3,282 and 3,182 with
  the replay against 3,041 and 3,155 (+4.3 %). `pre` read 2,120 prompt tokens on
  `bugfix-javascript-complex-numbers`, the other runs 4,688, 4,692 and 5,789. With that task left out of every run the
  measure is 3,154 and 2,945 against 3,125 and 3,015 (−0.7 %, negligible). The prompts that all four runs read alike
  took 72.07 and 71.85 s with the replay against 71.87 and 71.20 (+0.6 %, negligible).

## The runs

- **Engine:** `5a1238905` (`pascal-p106-v5-rs-replay`: C1119's three commits on the b12723 candidate `caf27fdae`),
  `llama-server` md5 `d15b5a480a863e0249e35cc35b03b3dd`, both arms on this one build.
- **Model:** UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next (three shards, the n-gram table in the third)
  with its MTP draft, on nine P106-090 cards (one rig, stock clocks, power limit 75 W, 1,911 MHz maximum), one boot.
- **The preset:** [release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env) at commit
  `5df48ddd` (unchanged since `38591d18`): 43 switches, `-c 131072`, the MTP draft of up to 3 tokens.
- **Arms**, through [bench/agent_check/preset_agent.sh](../../../bench/agent_check/preset_agent.sh), alternated:
  `pre` 10:33–11:02, `rsr` 11:02–11:25, `pre2` 11:25–11:50, `rsr2` 11:50–12:15. `pre` and `pre2` start the
  preset's line; `rsr` and `rsr2` the same line with `LLAMA_RS_REPLAY=1` added. The dry run wrote the lines first
  ([run/dry_lines.txt](run/dry_lines.txt)); they differ in that one word. Each replay server's start-up list shows 44
  switches set with `LLAMA_RS_REPLAY=1` among them, each preset server 43. The servers answered 239, 224, 224 and 224 s after their start.
- **Client:** the laptop, with its own container prefix, client folders and ports, 12 tasks a run (the release
  check's task set), a 12-minute and a turn cap a task.

## Results

Each run by value: the replay (`rsr`, `rsr2`) | the preset (`pre`, `pre2`). The class is
[bench/agent_check/class_arms.py](../../../bench/agent_check/class_arms.py)'s: a gain or a loss only where the
difference of the means is beyond the larger of the two arms' spreads (the difference between an arm's two runs).

| Measure | Replay | Preset | Difference | Class |
|---|---|---|---:|---|
| tasks passed | 12/12, 12/12 | 12/12, 12/12 | | |
| minutes a task at equal work (`pre`'s work) | 2.09, 2.09 | 2.08, 2.14 | −0.9 % | negligible |
| generation tok/s | 29.12, 29.29 | 29.47, 28.28 | +1.1 % | negligible |
| prompt tok/s | 154.4, 150.1 | 148.7, 155.0 | +0.3 % | negligible |
| first token median s | 2.46, 3.10 | 2.46, 2.44 | +13.5 % | negligible |
| first token p90 s | 9.08, 8.54 | 8.37, 8.90 | +2.0 % | negligible |
| first token on a task's first turn, median s | 5.06, 5.05 | 5.22, 5.04 | −1.5 % | negligible |
| prompt tokens read a task | 3,282, 3,182 | 3,041, 3,155 | +4.3 % | loss (one task's path, below) |
| reply tokens re-read a task | 8, 0 | 0, 0 | | negligible |
| longest first-token wait s | 20.49, 20.39 | 20.53, 19.96 | +1.0 % | negligible |
| card joules a task at equal work | 43,085, 43,061 | 42,779, 44,046 | −0.8 % | negligible |
| draft acceptance | 0.765, 0.767 | 0.784, 0.735 | | |
| tokens a step | 3.29, 3.30 | 3.35, 3.21 | | |
| minutes, all tasks | 18.8, 20.6 | 24.9, 20.2 | | |

- **No task ran to a cap** in any run ([capped.tsv](capped.tsv)). The minutes for all tasks follow what each run
  generated: `bugfix-javascript-variable-length-quantity` took 6.7 minutes in `pre` against 1.7, 1.3 and 3.7 in `rsr`,
  `pre2` and `rsr2`; `bugfix-python-scale-generator` 7.2 in `pre2` against 3.8, 2.0 and 2.8 in `pre`, `rsr` and `rsr2` ([compare.md](compare.md)).
- **The prompt tokens a task are one task's path.** Per task ([prompt_by_task.tsv](prompt_by_task.tsv)) the runs
  differ in both directions; the largest gap is `bugfix-javascript-complex-numbers`, where `pre` read 2,120 tokens in
  5 turns and the others 4,688, 4,692 and 5,789. Left out of every run
  ([agent_skip_complex.tsv](agent_skip_complex.tsv), [classes_skip_complex.tsv](classes_skip_complex.tsv)): a task at
  equal work 2.24 and 2.22 minutes against 2.21 and 2.29 (−0.9 %), prompt tokens read a task 3,154 and 2,945 against
  3,125 and 3,015 (−0.7 %), every measure negligible.
- **The same prompts:** the 12 turns that read the same new tokens on the same cached length in all four runs (every
  task's first turn, 10,746 tokens) took 72.07 and 71.85 s with the replay against 71.87 and 71.20 (+0.6 %, negligible;
  [same_prompts.tsv](same_prompts.tsv)). The replay changes how a verify pass keeps the recurrent state, not how a
  prompt is read.
- **The replay's work held fixed** (`rsr`'s instead of `pre`'s; [agent_ref_rsr.tsv](agent_ref_rsr.tsv),
  [classes_ref_rsr.tsv](classes_ref_rsr.tsv)): a task at equal work 1.56 and 1.57 minutes against 1.56 and 1.60
  (−0.9 %, negligible); the other classes as with `pre`'s work.
- **The first-token median** moves with `rsr2` alone (3.10 s against 2.46, 2.46 and 2.44), whose own spread puts it
  inside the rule; the first turns' median is 5.06 and 5.05 against 5.22 and 5.04.

### The decode step by context

Each request in the bucket of its middle context (its start plus half the tokens it generated), ms a decode step from
the draft's accepted tokens and mean length ([steps.md](steps.md), [classes_steps.tsv](classes_steps.tsv),
[run/steps_replay.py](run/steps_replay.py)):

| Middle context (cells) | Replay | Preset | Requests | Difference, class |
|---|---|---|---|---|
| 0 to 3,999 | 113.31, 112.27 | 114.41, 112.39 | 16, 17 / 20, 19 | −0.61, negligible |
| 4,000 to 7,999 | 113.18, 112.72 | 113.58, 112.74 | 44, 35 / 34, 40 | −0.22, negligible |
| 8,000 to 15,999 | 115.22, 113.99 | 114.12, 114.47 | 4, 13 / 10, 4 | +0.31, negligible |
| 16,000 and up | — | 116.73, 120.55 | 0, 0 / 2, 1 | not classed |
| all | 113.37, 112.88 | 113.88, 113.55 | 64, 65 / 66, 64 | −0.59, gain |

### Each card's memory

From the card log, the used MiB at the first sample after the server answered and the highest until the run's end
([mem_cards.tsv](mem_cards.tsv), [mem_cards_diff.tsv](mem_cards_diff.tsv), [run/mem_cards.py](run/mem_cards.py)).
Both runs of each arm read the same on every card.

| Card | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| after the load, preset (MiB) | 5,158 | 5,386 | 5,094 | 5,402 | 4,358 | 5,110 | 4,672 | 5,122 | 6,006 |
| after the load, replay | 5,112 | 5,350 | 5,048 | 5,366 | 4,322 | 5,064 | 4,646 | 5,076 | 5,996 |
| difference | −46 | −36 | −46 | −36 | −36 | −46 | −26 | −46 | −10 |
| peak, preset | 5,266 | 5,474 | 5,188 | 5,490 | 4,444 | 5,204 | 4,742 | 5,216 | 6,072 |
| peak, replay | 5,228 | 5,438 | 5,152 | 5,454 | 4,410 | 5,168 | 4,726 | 5,180 | 6,062 |
| difference | −38 | −36 | −36 | −36 | −34 | −36 | −16 | −36 | −10 |

The last card, which holds the output head and the fewest recurrent layers, gains least; it is the card closest to
full (6,072 MiB at the peak).

### Health

All four loads valid; 0 graph reallocations; 0 malformed of 242 tool calls; no NaN; the RAM watchdog stopped nothing
(lowest MemAvailable 244 and 235 MiB with the replay, 279 and 245 without). In the first run after the boot, `pre`,
the host moved up to 1,019 MiB to swap between 10:47 and 10:54 and freed it when that server stopped; the three later
runs swapped nothing, and `pre` was not slower for it. The report's go/no-go ([gonogo.md](gonogo.md)) is NO-GO on
memory, as in every Flash-Next run of this preset, and GO on everything else.

## Files

| File | What it holds |
|---|---|
| [agent.tsv](agent.tsv), [classes.tsv](classes.tsv) | the four runs side by side (`bench/agent_check/agent_tables.py`, `pre`'s work held fixed) and the replay's class against the preset |
| [agent_skip_complex.tsv](agent_skip_complex.tsv), [classes_skip_complex.tsv](classes_skip_complex.tsv) | the same without `bugfix-javascript-complex-numbers` in any run |
| [agent_ref_rsr.tsv](agent_ref_rsr.tsv), [classes_ref_rsr.tsv](classes_ref_rsr.tsv) | the same with `rsr`'s work held fixed |
| [steps.md](steps.md), [classes_steps.tsv](classes_steps.tsv) | ms a decode step by context bucket per run, and its class |
| [mem_cards.tsv](mem_cards.tsv), [mem_cards_diff.tsv](mem_cards_diff.tsv) | each card's memory after the load and at its peak per run, and the replay's difference |
| [same_prompts.tsv](same_prompts.tsv), [prompt_by_task.tsv](prompt_by_task.tsv) | prompt seconds on the turns every run read alike, and the prompt tokens each run read per task |
| [capped.tsv](capped.tsv) | the tasks that ran to a cap (none) |
| [compare.md](compare.md), [report_table.md](report_table.md), [gonogo.md](gonogo.md) | the release check's report: per task and per arm, its summary table, its go/no-go |
| [run/launch_agent.sh](run/launch_agent.sh) | the launcher (arms, client ports and folders, the 4-hour timeout, the rig's start and end state) |
| [run/dry_lines.txt](run/dry_lines.txt) | the two server lines the dry run wrote, with their md5 |
| [run/tables.sh](run/tables.sh), [run/steps_replay.py](run/steps_replay.py), [run/mem_cards.py](run/mem_cards.py) | the tables from the collected output |

## Commands

The engine is the rig tarball of `pascal-p106-v5-rs-replay` at `5a1238905` (built with
`TESTS=1 scripts/build_llamacpp_docker.sh fork/pascal-p106-v5-rs-replay`), unpacked in the rig's `/opt/llama-builds/`.
From a snapshot of this repository at `5df48ddd` in `WORK/repo`:

```bash
WORK=... TAG=rsr CAND_ENV="LLAMA_RS_REPLAY=1" RIG=rig DRY=1 bash run/launch_agent.sh
setsid -f nohup env WORK=... TAG=rsr CAND_ENV="LLAMA_RS_REPLAY=1" RIG=rig bash run/launch_agent.sh >> run.log 2>&1 < /dev/null
```

The tables, from the repository's root, with `OUT` the check's collected `agent/` folder (`WORK/agent-rsr/out/agent`):

```bash
bash docs/data/2026-12-15_r267_rs_replay_agent/run/tables.sh $OUT tables
```

## Provenance and licence

Measured by this project on its own rig; the tables and scripts are this repository's. The agent check's tasks are
the bench's own ([bench/agent_check](../../../bench/agent_check/README.md)), from Exercism's tracks under the MIT
licence. The model is UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, under the makers'
licences. The replay is upstream llama.cpp's (MIT).
