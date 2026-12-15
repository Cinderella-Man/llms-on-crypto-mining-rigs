# Flash-Next's fused hyper-connection read on nine P106s (R264, Q1988, 2026-12-15)

What this measured: C21's fused hyper-connection read (`GGML_CUDA_HC_FUSED=1`, the fork branch
`pascal-p106-v5-hc-fused` at `d9493e574`; [2026-12-15_c21_hc_fused](../2026-12-15_c21_hc_fused/README.md)) against
the same build with the switch unset, on Qwen3.8-Flash-Next's v5 preset on nine P106-090 cards. Qwen3.8-Flash-Next
keeps four copies of its residual stream (hyper-connections); before each of a layer's two halves it reads them with
eight kernels (a norm, three BF16 products, a scale, a SiLU, the gate-and-mean, and the previous half's write), and
C21 does that in two (kernel 1, `hcf_down`, and kernel 2, `hcf_up`), with a lone write as one launch where no read
follows on the card. The build machine counted 575 fewer kernels a token and measured no time; this is its time on
the cards, in two parts: the decode step at depth 0 with every launch group timed, and the coding-agent check.
Registry row [Q1988](../../../quants/experiments.md).

**Result: a loss on the P106, so the switch stays off.** On the coding agent, a task at equal work took 1.52 and
1.54 minutes with the fused read against 1.48 and 1.48 without (+3.4 %). Generation ran at 27.87 and 27.95 tok/s
against 28.88 and 29.14 (−3.8 %). Both differences are beyond the spreads.
- **The decode step is 3.98 ms longer.** Over all requests a step took 117.42 and 117.60 ms with the switch against
  113.97 and 113.09 without (+3.5 %), a loss in every context bucket. At depth 0, the deep lane's step is longer by
  5.44 ms on pass 1 and 5.38 ms on pass 2.
- **Fewer kernels, more time.** On the nine cards the switch replaces 768 launch groups a token with 96 fused reads
  and 10 lone writes, 566 fewer kernels. In a four-token verify pass, the profile puts the 96 fused reads at about
  4.6 ms a step more than the groups they replace (est., without the profiler's own events). At one token they cost
  about 1.0 ms more (est.). Kernel 1 at 2 rows a warp instead of 4 changes nothing. C21 had estimated about 1.3 ms
  a pass saved from the launches alone (est.); on the P106, the two kernels' own work costs more than that.
- **Memory:** every card holds the same, except the last, which holds 6 MiB more (6,012 against 6,006 after the load).
- **Replies:** the fused read's sums run in another order (C21's `[order]`). Its greedy replies part from the unset
  build's at a near-tie, as C21 found on the build machine. All 12 tasks passed in all four runs.

## The decode step at depth 0

The deep lane ([bench/deep_lane](../../../bench/deep_lane/README.md), [run/r264_lane.sh](run/r264_lane.sh)): one
server a load on the preset's line, a 64-token prompt cut from the release check's recorded agent text, then 256
tokens at temperature 0 twice (pass 2 is the same request again). Ten loads on one boot, in this order: a warm-up,
`pu1`, `fu1`, `pg`, `fg`, `fr`, `p1`, `f1`, `fu2`, `pu2`.

| Arm | `GGML_CUDA_HC_FUSED` | Profiler | Draft | What it gives |
|---|---|---|---|---|
| `pu` (control), `fu` | unset, `1` | none | on | the step and tok/s, two loads each |
| `pg`, `fg` | unset, `1` | `GGML_CUDA_PROFILE`, group mode | on | every launch group of a 4-token verify pass timed |
| `fr` | `1` with `GGML_CUDA_HC_FUSED_RW=2` | group mode | on | kernel 1 at 2 rows a warp (21 blocks) instead of 4 (11) |
| `p1`, `f1` | unset, `1` | group mode | off | every launch group of a one-token pass timed |

### Unprofiled: a longer step on another reply

Each load by value, the fused read (`fu1`, `fu2`) | unset (`pu1`, `pu2`), classed by the lane's rule (a gain or loss
only beyond the larger of the two arms' spreads; [lane_table.md](lane_table.md), [lane_classes.tsv](lane_classes.tsv)):

| Measure | Fused | Unset | Difference | Class |
|---|---|---|---:|---|
| generation tok/s | 24.80, 24.85 | 23.46, 23.31 | +6.2 % | gain, from another reply (below) |
| ms a step, pass 1 | 108.56, 108.23 | 102.34, 103.55 | +5.44 ms | loss |
| ms a step, pass 2 | 104.28, 104.19 | 98.80, 98.90 | +5.38 ms | loss |
| draft accepted, pass 1 | 159 of 288 (0.552), both loads | 147 of 321 (0.458), both loads | | |
| steps for 256 tokens, pass 2 | 97, 97 | 108, 108 | | |
| prompt tok/s (64 tokens) | 53.1, 50.0 | 50.1, 52.5 | +0.5 % | negligible |

The fused read's sums run in another order (C21's `[order]`), and at depth 0 its greedy reply parts from the unset
build's at a near-tie: every fused load (`fu`, `fg`, `fr`) wrote one reply and every unset load (`pu`, `pg`) another
([lane_requests.csv](lane_requests.csv), `ids_md5`). The fused reply happened to suit the draft better (0.552 of its
tokens accepted against 0.458), so it took 97 steps for 256 tokens instead of 108, and its tok/s is higher although
each step took longer (+5.44 ms on pass 1, +5.38 on pass 2). The tok/s comes from the path of one reply. The
step's time comes from the kernels, and the profile below agrees with it.

### Profiled: every launch group of the target's pass

[run/hc_profile.py](run/hc_profile.py) reads each group profile, keeps the target model's passes on each card (not the
draft's, not the prompt's), and sums a step over the nine cards. It keys each launch group by its ops and weight
names, so the groups the switch removes and the ones it adds can be read off directly ([sigs_verify4.tsv](sigs_verify4.tsv),
[sigs_one.tsv](sigs_one.tsv); [graphs_verify4.tsv](graphs_verify4.tsv) and [graphs_one.tsv](graphs_one.tsv) list
each card's kinds of pass). The fused read is one launch group: kernel 1 and kernel 2 run back to back with no event
between them, so the profiler times them together. Each group also carries the profiler's own events. C140 measured
7.6 µs a group on a P106 ([2026-11-04_megakernel_rig](../2026-11-04_megakernel_rig/README.md)), and the "est."
columns take that off. One load each, so these numbers have no spread and no class.

| A step (nine cards) | 4-token verify, unset (`pg`) | fused (`fg`) | one token, unset (`p1`) | fused (`f1`) |
|---|---:|---:|---:|---:|
| launch groups | 2,385 | 1,723 | 2,342 | 1,677 |
| GPU µs, all groups | 101,413.02 | 101,186.38 | 67,317.21 | 63,391.42 |
| groups the switch removes (unset) or adds (fused) | 768 | 106 | 771 | 106 |
| their µs | 19,854.46 | 19,421.04 | 16,127.62 | 12,029.70 |
| their µs, est. without the profiler's events | 14,017.66 | 18,615.44 | 10,268.02 | 11,224.10 |
| a half-layer: unset the removed µs / 96, fused one fused read, µs (est. without events) | 206.82 (146.02) | 200.52 (192.92) | 168.00 (106.96) | 124.25 (116.65) |

- **What is replaced.** With the switch unset, each of the 96 half-layers runs eight launch groups: the previous
  half's write (`SCALE+SIGMOID+SCALE+DSV4_HC_POST`), the norm (`RMS_NORM+MUL`), the down, inject and up products
  (BF16), `SCALE`, `SILU` and `DSV4_HC_PRE`: 768 groups a step. With it on, 96 fused reads (two kernels each) and 10
  lone writes (`SIGMOID+SCALE+DSV4_HC_POST`, one kernel each: the eight card boundaries, layer 1 with its n-gram
  embedding, the last layer) are 106 groups and 202 kernels. That is C21's estimate for nine cards (~202), and 566
  kernels fewer a token. The rest of the pass is the same on both arms.
- **In the 4-token verify the fused read is slower.** Its groups take 19,421.04 µs a step against 19,854.46, only
  433.42 µs less although they carry 662 fewer groups of profiler events. Without those events the estimate is
  18,615.44 µs against 14,017.66: about 4.6 ms a step more with the switch (est. +4,597.78 µs; the whole pass est.
  +4,804.57). A fused read takes 200.52 µs (est. 192.92 without its one event) where the eight groups took 206.82
  (est. 146.02 without their eight). The unprofiled step's +5.38 and +5.44 ms say the same.
- **At one token it is slower by less.** 12,029.70 µs against 16,127.62 with the events, est. 11,224.10 against
  10,268.02 without them (est. +956.08 µs a step; the whole pass est. +1,128.21). At one token the removed groups
  include three more single ones (771), as the graph's order changes. The decode passes of the preset are
  verify passes of four tokens (three drafted), so this case is rare in the agent's sessions.
- **Kernel 1 at 2 rows a warp changes nothing.** `fr` (21 blocks of kernel 1 instead of 11 on the P106's 5 SMs)
  spends 19,460.03 µs a step on the read and write against `fg`'s 19,421.04, 200.92 µs a read against 200.52, and
  writes the same reply. So the second wave of kernel 1's eleventh block is not what makes the pair slower at four
  tokens. Which of the two kernels costs the extra time is not in these traces (registry Q2000).
- **Memory:** after the load each card holds the same MiB with and without the switch, except card 8 with 6 MiB more
  (5,937 against 5,931; [lane_fit.tsv](lane_fit.tsv)). The fused read's scratch comes from the CUDA pool.

## The coding-agent check

- **Engine:** `d9493e574` (`pascal-p106-v5-hc-fused`: C21's commits), `llama-server` md5
  `de146ed97cb9002cefe71c035131f936`. Every arm of the lane and the agent check ran on this one build.
- **Model:** UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next (three shards, the n-gram table in the third) with
  its MTP draft, on nine P106-090 cards. One rig at stock clocks (power limit 75 W, 1,911 MHz maximum), one boot for
  the lane and the check.
- **The preset:** [release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env) at commit
  `cfb0f52f` (unchanged since `38591d18`): 43 switches, `-c 131072`, the MTP draft of up to 3 tokens.
- **Arms:** run through [bench/agent_check/preset_agent.sh](../../../bench/agent_check/preset_agent.sh) and
  alternated: `pre` 13:31–13:54, `hcf` 13:54–14:16, `pre2` 14:16–14:40, `hcf2` 14:40–15:06.
  - `pre` and `pre2` start the preset's line; `hcf` and `hcf2` start the same line with `GGML_CUDA_HC_FUSED=1` added.
  - The dry run wrote the lines first ([run/dry_lines.txt](run/dry_lines.txt)), and they differ only in that word.
  - Each fused server's start-up list shows 44 switches set, `GGML_CUDA_HC_FUSED=1` among them; each preset server
    shows 43.
  - The servers answered 306, 308, 306 and 307 s after their start.
- **Client:** the laptop, with its own client folders and ports. Each run had 12 tasks (the release check's task set),
  with a 12-minute cap and a turn cap a task.

### Results

Each run by value: the fused read (`hcf`, `hcf2`) | the preset (`pre`, `pre2`). The class is
[bench/agent_check/class_arms.py](../../../bench/agent_check/class_arms.py)'s: a gain or a loss only where the
difference of the means is beyond the larger of the two arms' spreads (the difference between an arm's two runs).

| Measure | Fused read | Preset | Difference | Class |
|---|---|---|---:|---|
| tasks passed | 12/12, 12/12 | 12/12, 12/12 | | |
| minutes a task at equal work (`pre`'s work) | 1.52, 1.54 | 1.48, 1.48 | +3.4 % | **loss** |
| generation tok/s | 27.87, 27.95 | 28.88, 29.14 | −3.8 % | **loss** |
| prompt tok/s | 154.0, 146.7 | 156.0, 153.8 | −2.9 % | negligible |
| first token median s | 2.39, 2.40 | 2.49, 2.67 | −7.2 % | gain (another path, below) |
| first token p90 s | 8.34, 8.42 | 8.61, 8.38 | −1.4 % | negligible |
| first token on a task's first turn, median s | 5.05, 4.96 | 5.06, 4.96 | −0.1 % | negligible |
| prompt tokens read a task | 3,041, 3,092 | 3,358, 3,160 | −5.9 % | negligible |
| longest first-token wait s | 20.11, 19.86 | 19.75, 19.67 | +1.4 % | loss (the first turn of the first task) |
| card joules a task at equal work | 31,930, 32,248 | 31,078, 30,976 | +3.4 % | **loss** |
| card joules a generated token | 17.48, 16.47 | 16.75, 16.09 | +3.4 % | negligible |
| draft acceptance | 0.755, 0.760 | 0.761, 0.762 | | |
| tokens a step | 3.27, 3.28 | 3.28, 3.29 | | |
| minutes, all tasks | 16.2, 19.7 | 17.8, 18.3 | | |

([agent.tsv](agent.tsv), [classes.tsv](classes.tsv))

- **The loss is in the decode step, not in the work.** Draft acceptance and tokens a step are the same in all four
  runs, and so is the time of the prompts that all four runs read alike: every task's first turn plus one more, 12,451
  new tokens, 79.09 s with the fused read against 78.98 s without (+0.1 %, negligible;
  [same_prompts.tsv](same_prompts.tsv)). With the fused read's own work held fixed instead of `pre`'s
  ([agent_ref_hcf.tsv](agent_ref_hcf.tsv), [classes_ref_hcf.tsv](classes_ref_hcf.tsv)), a task takes 1.35 and 1.36
  minutes against 1.31 and 1.31 (+3.4 %, a loss).
- **The first-token median follows the path.** The fused runs read 3,041 and 3,092 prompt tokens a task against
  3,358 and 3,160 (negligible by the rule; per task in [prompt_by_task.tsv](prompt_by_task.tsv)), so their median turn
  waited less. The prompts that all four runs read alike took the same time.
- **The minutes for all tasks follow what each run generated.** For example,
  `bugfix-javascript-variable-length-quantity` took 5.6 minutes in `hcf2` against 1.1, 1.4 and 3.8 in `pre`, `hcf`
  and `pre2` ([compare.md](compare.md)). No task ran to a cap ([capped.tsv](capped.tsv)).

### The decode step by context

Each request falls in the bucket of its middle context (its start plus half the tokens it generated). The ms a decode
step come from the draft's accepted tokens and mean length ([steps.md](steps.md), [classes_steps.tsv](classes_steps.tsv),
R267's [steps_replay.py](../2026-12-15_r267_rs_replay_agent/run/steps_replay.py)):

| Middle context (cells) | Fused read | Preset | Requests | Difference, class |
|---|---|---|---|---|
| 0 to 3,999 | 120.65, 118.01 | 117.14, 113.14 | 16, 20 / 17, 16 | +4.19, loss |
| 4,000 to 7,999 | 116.96, 117.33 | 113.39, 112.98 | 42, 43 / 44, 41 | +3.96, loss |
| 8,000 to 15,999 | 118.51, 120.08 | 115.15, 115.18 | 4, 6 / 6, 7 | +4.13, loss |
| all | 117.42, 117.60 | 113.97, 113.09 | 62, 69 / 67, 64 | +3.98, loss |

The step is longer by about the same in every bucket, as a fixed cost a pass would be. The profile's estimate for a
four-token verify pass is +4.60 ms (est.), and the lane's unprofiled depth-0 step +5.38 and +5.44 ms.

### Each card's memory

The card log gives the used MiB at the first sample after the server answered, and the highest until the run's end
([mem_cards.tsv](mem_cards.tsv), [mem_cards_diff.tsv](mem_cards_diff.tsv), R267's
[mem_cards.py](../2026-12-15_r267_rs_replay_agent/run/mem_cards.py)). Cards 0 to 7 hold the same after the load with
and without the switch, and their peaks differ by at most 2 MiB. Card 8 holds 6,012 MiB after the load with the
switch against 6,006 without, and peaks at 6,074 and 6,078 against 6,068 and 6,072. That is 6 MiB more, the same as
in the lane.

### Health

- All four loads were valid, with 0 graph reallocations, 0 malformed of 246 tool calls and no NaN.
- The RAM watchdog stopped nothing. Its lowest MemAvailable was 258 and 229 MiB with the switch, 314 and 243 without.
- The first two runs swapped: `pre` up to 982 MiB from 13:40 to its end, `hcf` up to 455 MiB from 14:01 to its end.
  Both freed it when their servers stopped. `pre2` and `hcf2` swapped nothing beyond the 31 MiB in use at the start.
- The swap did not set the step: `pre` and `pre2` took 113.97 and 113.09 ms a step, `hcf` and `hcf2`
  117.42 and 117.60.
- The report's go/no-go ([gonogo.md](gonogo.md)) is GO on everything except memory. That NO-GO comes from the host's
  lowest sample, 220 MB as `hcf2` ended, and every Flash-Next run of this preset gets it.

## Files

| File | What it holds |
|---|---|
| [lane_table.md](lane_table.md), [lane_classes.tsv](lane_classes.tsv) | the deep lane's tables (`bench/deep_lane/deep_table.py`): generation, the step on each pass, the prompt and the draft per load, and the fused read's class against unset |
| [lane_requests.csv](lane_requests.csv), [lane_loads.tsv](lane_loads.tsv) | the lane's requests (with each reply's `ids_md5`) and loads |
| [lane_fit.tsv](lane_fit.tsv) | each card's used MiB and the host's MemAvailable after each load |
| [hc_verify4.tsv](hc_verify4.tsv), [hc_one.tsv](hc_one.tsv) | the launch groups the switch removes and adds, with and without the profiler's events, and a fused read's µs: 4-token verify passes (`pg`, `fg`, `fr`) and one-token passes (`p1`, `f1`) |
| [steps_verify4.tsv](steps_verify4.tsv), [steps_one.tsv](steps_one.tsv) | per trace: launch groups and GPU µs a step, and the hyper-connection groups' share |
| [sigs_verify4.tsv](sigs_verify4.tsv), [sigs_one.tsv](sigs_one.tsv) | per launch-group signature: groups and µs a step per trace, and each arm's difference to unset |
| [graphs_verify4.tsv](graphs_verify4.tsv), [graphs_one.tsv](graphs_one.tsv) | each card's kinds of pass in each trace, and which one is the target's |
| [hc_verify4.console](hc_verify4.console), [hc_one.console](hc_one.console) | `hc_profile.py`'s printout |
| [agent.tsv](agent.tsv), [classes.tsv](classes.tsv) | the four agent runs side by side (`bench/agent_check/agent_tables.py`, `pre`'s work held fixed) and the fused read's class against the preset |
| [agent_ref_hcf.tsv](agent_ref_hcf.tsv), [classes_ref_hcf.tsv](classes_ref_hcf.tsv) | the same with `hcf`'s work held fixed |
| [steps.md](steps.md), [classes_steps.tsv](classes_steps.tsv) | ms a decode step by context bucket per run, and its class |
| [mem_cards.tsv](mem_cards.tsv), [mem_cards_diff.tsv](mem_cards_diff.tsv) | each card's memory after the load and at its peak per run, and the fused read's difference |
| [same_prompts.tsv](same_prompts.tsv), [prompt_by_task.tsv](prompt_by_task.tsv) | prompt seconds on the turns every run read alike, and the prompt tokens each run read per task |
| [capped.tsv](capped.tsv) | the tasks that ran to a cap (none) |
| [compare.md](compare.md), [report_table.md](report_table.md), [gonogo.md](gonogo.md) | the release check's report: per task and per arm, its summary table, its go/no-go |
| [run/r264_lane.sh](run/r264_lane.sh) | the deep lane's run: arms, loads and the dry run's checks |
| [run/lane_tables.sh](run/lane_tables.sh), [run/hc_profile.py](run/hc_profile.py) | the lane's tables and the launch-group analysis, from the collected output |
| [run/launch_agent.sh](run/launch_agent.sh) | the agent check's launcher (arms, client ports and folders, the rig's start and end state) |
| [run/dry_lines.txt](run/dry_lines.txt) | the two server lines the agent check's dry run wrote, with their md5 |
| [run/tables.sh](run/tables.sh) | the agent check's tables, from the collected output |

## Commands

The engine is the rig tarball of `pascal-p106-v5-hc-fused` at `d9493e574`, built with
`TESTS=1 scripts/build_llamacpp_docker.sh fork/pascal-p106-v5-hc-fused` (C21), copied to the rig with its md5 checked
at both ends (`a7663a6f81877a2e859a54137766b777`), and unpacked in the rig's `/opt/llama-builds/`. The commands below
run from a snapshot of this repository at `cfb0f52f` plus this folder.

The deep lane (about an hour for the ten loads):

```bash
export RIG=rig WORK=<the run folder on the rig> \
  BIN=/opt/llama-builds/llama.cpp-20261215-d9493e574-pascal-p106-v5-hc-fused/bin/llama-server \
  MODEL=<the first shard on the rig> MODEL_DRAFT=<the MTP draft on the rig> \
  TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz here> OUT=<here, for collect>
STEP=dry bash docs/data/2026-12-15_r264_hc_fused_rig1/run/r264_lane.sh
STEP=start bash docs/data/2026-12-15_r264_hc_fused_rig1/run/r264_lane.sh
STEP=wait bash docs/data/2026-12-15_r264_hc_fused_rig1/run/r264_lane.sh
STEP=collect bash docs/data/2026-12-15_r264_hc_fused_rig1/run/r264_lane.sh
WORK=<the run folder on the rig> bash docs/data/2026-12-15_r264_hc_fused_rig1/run/lane_tables.sh $OUT tables
```

The agent check (about 1 hour 35 minutes for the four runs), with `WORK` a local folder holding the snapshot as
`repo/`:

```bash
WORK=... TAG=hcf CAND_ENV="GGML_CUDA_HC_FUSED=1" RIG=rig DRY=1 bash run/launch_agent.sh
setsid -f nohup env WORK=... TAG=hcf CAND_ENV="GGML_CUDA_HC_FUSED=1" RIG=rig bash run/launch_agent.sh >> run.log 2>&1 < /dev/null
```

The tables, from the repository's root, with `OUT` the check's collected `agent/` folder (`WORK/agent-hcf/out/agent`):

```bash
bash docs/data/2026-12-15_r264_hc_fused_rig1/run/tables.sh $OUT tables
```

## Provenance and licence

Measured by this project on its own rig; the tables and scripts are this repository's. The agent check's tasks are
the bench's own ([bench/agent_check](../../../bench/agent_check/README.md)), from Exercism's tracks under the MIT
licence; the deep lane's prompts are cut from the release check's recorded agent text. The model is UkisAI's
Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, under the makers' licences. The fused read's code is
the fork's (MIT), its design after Strata's `fused_gr` (MIT).
