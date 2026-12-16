# Upstream's replay rollback in Flash-Next's v5 preset, nine P106 cards (R280; Q2029; 2026-12-16)

What this measured: whether upstream's replay rollback (`LLAMA_RS_REPLAY=1`, llama.cpp #31669, from b12723) makes
Qwen3.8-Flash-Next's coding agent faster on nine P106-090 cards, now that the v5 preset has the fork's delta-net floor
kernel and gates block (its tenth change). With the MTP draft on, each recurrent layer's delta-net keeps four state
snapshots, one after each token of a four-token verify pass, and a rejected draft restores one of them. With the
replay it keeps one state a sequence plus the last micro-batch's k, v, gates and betas; after a rejection the next
micro-batch's delta-net op runs the kept tokens again before its own. The replay builds the q and k norms as graph
nodes of their own (the fork's fused convolution normalizes them inside its op otherwise), so its graph has more
launches. R267 ([2026-12-15_r267_rs_replay_agent](../2026-12-15_r267_rs_replay_agent/README.md)) found it negligible on
the coding agent before the floor kernel was in the preset; R275's profile
([2026-12-16_r275_gdn_prologue_rig2](../2026-12-16_r275_gdn_prologue_rig2/README.md)) then showed a four-token verify
step 1,974.69 µs shorter in GPU time with it on today's preset, because the floor kernel's update writes one state
instead of four snapshots. Registry row Q2029 in [quants/experiments.md](../../../quants/experiments.md); the switch
is in [docs/switches.md](../../switches.md).

Setup:
- the fork's `pascal-p106-v5` at `9db04e32e` (upstream b13338 merged), `llama-server` md5
  `49ef0138eef84e2695c780626f4f5f52`, every run on this one build;
- Swift GSQ-RCO Q2_0 with its MTP draft, the v5 preset
  ([release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env), its eleven changes) unchanged
  but for the switch in one arm;
- the second rig at stock clocks (75 W, 1,911 MHz), 4 GB of host RAM as sold, one boot for every run.

Two steps, each on the rig alone, run in one chain ([run/chain.sh](run/chain.sh)):

| Step | Tool | Arms, in the order they ran | What |
|---|---|---|---|
| 1. Coding agent | agent check ([bench/agent_check](../../../bench/agent_check/README.md)) | `ref`, `rp`, `ref2`, `rp2` | 12 tasks a run, the release check's task set |
| 2. The step | deep lane ([bench/deep_lane](../../../bench/deep_lane/README.md)) | `warm`, `ref1`, `rp1`, `rp2`, `ref2` | depths 0 and 16,384, two passes each, 256 tokens at temperature 0 |

`ref*` run the preset as it is; `rp*` add `LLAMA_RS_REPLAY=1`. Each `rp` server line is `ref`'s plus that one word
([run/dry_lines.txt](run/dry_lines.txt): 48 switches set against 47). The agent check ran first so that its four runs
could start before the check's 21:00 limit; the lane was started only if it could end by 22:00.

## Result

**Negligible on the coding agent, a gain in the step, the same replies and less memory on every card.** A task at
equal work took 1.81 and 1.83 minutes with the replay against 1.81 and 1.84 without (−0.3 %, within the spread of
0.03). No measure of the agent check is a loss by the rule.
- **The step is about 3 % shorter.** In the agent check a decode step took 108.22 and 109.25 ms over all requests with
  the replay against 112.34 and 112.13 (−3.50 ms, −3.1 %, a gain: the spreads are 1.04 and 0.21), as R275's profile
  estimated (est. −3.33 ms). In the deep lane it was 3.30, 3.13 and 2.18 ms shorter on three of the four requests
  (gains) and 1.02 ms on the fourth (within its spread of 3.88).
- **Generation:** 29.23 and 29.09 tok/s against 29.01 and 28.52 (+1.4 %, negligible). The replay's runs accepted
  fewer drafted tokens (3.15 and 3.17 tokens a step against 3.25 and 3.19), which follows the text each run sampled at
  temperature 1.0; with the same text the replay drafts and accepts exactly what the preset does (step 2). At equal
  acceptance the step's −3.1 % is est. +3.2 % generation tok/s.
- **Prompts:** the 12 turns that every run read alike (each task's first turn, 10,746 tokens) took 69.77 and 70.78 s
  with the replay against 71.08 and 69.42 (+0.0 %, negligible).
- **Replies:** the same greedy token ids and the same drafted and accepted counts at depths 0 and 16,384 in all four
  timed lane loads, on both passes. Reply class `[same]` ([docs/reply_effects.md](../../reply_effects.md)).
- **Memory:** after the load 46, 36, 46, 36, 36, 46, 26, 46 and 10 MiB less on cards 0 to 8, and lower peaks on every
  card, in both steps.

**Verdict: negligible by the agent check (not a loss), a gain in the step, quality-neutral (the same replies), less
card memory.** Under the owner's rule of 2026-11-26 for quality-neutral changes that gain on their diagnostic, the
replay goes into Flash-Next's v5 preset as its twelfth change (`LLAMA_RS_REPLAY=1` in
[release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env)).

### 1. The coding agent

Each run by value: with the replay (`rp`, `rp2`) | the preset (`ref`, `ref2`). The class is
[bench/agent_check/class_arms.py](../../../bench/agent_check/class_arms.py)'s: a gain or a loss only where the
difference of the means is beyond the larger of the two arms' spreads (the difference between an arm's two runs).

| Measure | Replay | Preset | Difference | Class |
|---|---|---|---:|---|
| tasks passed | 12/12, 11/12 | 12/12, 12/12 | | |
| minutes a task at equal work (`ref`'s work) | 1.81, 1.83 | 1.81, 1.84 | −0.3 % | negligible |
| generation tok/s | 29.23, 29.09 | 29.01, 28.52 | +1.4 % | negligible |
| prompt tok/s | 157.9, 149.9 | 160.8, 160.7 | −4.3 % | negligible |
| first token median s | 2.81, 2.82 | 2.35, 2.86 | +8.1 % | negligible |
| first token p90 s | 8.03, 7.97 | 8.65, 8.39 | −6.1 % | gain |
| first token on a task's first turn, median s | 4.94, 5.02 | 4.87, 4.94 | +1.5 % | negligible |
| prompt tokens read a task | 3,234, 2,964 | 3,252, 3,305 | −5.5 % | negligible |
| reply tokens re-read a task | 0, 0 | 11, 0 | | negligible |
| longest first-token wait s | 19.94, 19.79 | 19.73, 19.34 | +1.7 % | negligible |
| card joules a task at equal work | 37,162, 37,475 | 37,198, 37,682 | −0.3 % | negligible |
| draft acceptance | 0.718, 0.724 | 0.751, 0.730 | | |
| tokens a step | 3.15, 3.17 | 3.25, 3.19 | | |
| minutes, all tasks | 14.4, 36.5 | 21.7, 19.1 | | |

([agent/agent.tsv](agent/agent.tsv), [agent/classes_rp.tsv](agent/classes_rp.tsv))

- **One task ran to the 12-minute cap,** in `rp2`: `bugfix-python-scale-generator`
  ([agent/capped.tsv](agent/capped.tsv)). Its second turn generated 18,133 tokens in 677.86 s (reasoning that worked
  through the test cases one by one, then a tool call to run the tests: 447 non-empty lines, 366 of them distinct, so
  no loop), and the cap cut its third turn. The other three runs passed it in 1.6 to 2.1 minutes with 1,172 to 2,142
  tokens in that turn. It is the run's sampled text at temperature 1.0, not the engine: the replies with the same text
  are the same (step 2). It made `rp2` the longest run (36.5 minutes) and gave it the most generated tokens; a task at
  equal work holds that work fixed. The report's proxy-row check is NO-GO only on that cut turn (3 rows for 2 replies).
- **The same prompts:** the 12 turns read alike are every task's first turn; later turns differed between the runs.
  69.77 and 70.78 s with the replay against 71.08 and 69.42 (spreads 1.00 and 1.66;
  [agent/same_prompts.tsv](agent/same_prompts.tsv)).

The decode step by context: each request in the bucket of its middle context (its start plus half the tokens it
generated), ms a decode step from the draft's accepted tokens and mean length
([agent/steps_rp_ref.md](agent/steps_rp_ref.md), [agent/classes_steps_rp_ref.tsv](agent/classes_steps_rp_ref.tsv),
R267's [steps_replay.py](../2026-12-15_r267_rs_replay_agent/run/steps_replay.py)):

| Middle context (cells) | Replay | Preset | Requests | Difference, class |
|---|---|---|---|---|
| 0 to 3,999 | 107.54, 108.48 | 115.58, 112.80 | 16, 22 / 15, 15 | −6.18 (−5.4 %), gain |
| 4,000 to 7,999 | 108.32, 108.14 | 112.29, 111.76 | 48, 32 / 41, 44 | −3.80 (−3.4 %), gain |
| 8,000 to 15,999 | —, 109.43 | 112.04, 114.41 | 0, 6 / 8, 8 | not classed |
| 16,000 and up | —, 115.29 | —, — | 0, 5 / 0, 0 | not classed |
| all | 108.22, 109.25 | 112.34, 112.13 | 64, 65 / 64, 67 | −3.50 (−3.1 %), gain |

Each card's memory, from the card log ([agent/mem_cards.tsv](agent/mem_cards.tsv),
[agent/mem_cards_diff_rp_ref.tsv](agent/mem_cards_diff_rp_ref.tsv), R267's
[mem_cards.py](../2026-12-15_r267_rs_replay_agent/run/mem_cards.py)): after the load 5,112, 5,350, 5,048, 5,366,
4,322, 5,064, 4,646, 5,076 and 5,998 MiB on cards 0 to 8 in both of the replay's runs, against 5,158, 5,386, 5,094,
5,402, 4,358, 5,110, 4,672, 5,122 and 6,008 in both of the preset's. (`ref`'s first sample after the server answered
caught card 8 at 5,116 MiB, half a second before it rose to 6,008 with the first request; the table's +436 MiB for
card 8 is that sample.) The peaks: 5,208 and 5,226, 5,424 and 5,438, 5,132 and 5,150, 5,440 and 5,454, 4,394 and
4,408, 5,148 and 5,166, 4,712 and 4,724, 5,160 and 5,178, 6,058 and 6,062 with the replay against 5,264, 5,472,
5,188, 5,490, 4,444, 5,204, 4,742, 5,216 and 6,072 in both preset runs, although `rp2` went to the deepest context of
the four (past 16,000 tokens).

Health: 0 malformed of 242 tool calls; 0 graph reallocations; no NaN; the RAM watchdog stopped nothing. Lowest host
MemAvailable 319 and 317 MiB with the replay, 339 and 263 without. Swap in use grew to 1,162 MiB in `ref` (the first
run), 561 in `rp`, 628 in `ref2` and 533 in `rp2`, each from 16 to 21 MiB at its start: the first run's swap again (the
pattern Q2030 asks about). The report's go/no-go ([agent/gonogo.md](agent/gonogo.md)) is NO-GO on memory, as in every
Flash-Next run of this preset, NO-GO on the proxy rows of the one capped turn, and GO on everything else.

### 2. The step at depths 0 and 16,384

Five deep-lane loads, alternated ([lane/](lane/)): `warm` (the preset, so that the model's files are read once before
the timed loads; not compared), then `ref1`, `rp1`, `rp2` and `ref2`. Each answered depth 0 (a 64-token prompt) and
depth 16,384 (a prompt of exactly 16,384 tokens) twice, 256 tokens at temperature 0. The second pass reads 4 new
tokens on the cached prompt. The step is the server's generation time over its steps
([lane/steps.md](lane/steps.md), R271's [lane_steps.py](../2026-12-16_r271_kv_rows_rig2/run/lane_steps.py)):

| Depth, pass | Replay (`rp1`, `rp2`), ms | Preset (`ref1`, `ref2`), ms | Difference | Spread | Class |
|---|---|---|---:|---:|---|
| 0, 1 | 99.76, 100.08 | 101.57, 102.63 | −2.18 | 1.06 | gain |
| 0, 2 | 93.64, 93.38 | 96.50, 97.11 | −3.30 | 0.61 | gain |
| 16,384, 1 | 113.26, 109.38 | 112.39, 112.30 | −1.02 | 3.88 | negligible |
| 16,384, 2 | 105.49, 105.33 | 108.60, 108.49 | −3.13 | 0.17 | gain |

- **Replies:** at depth 0 the token ids `0d1121be…` (269 drafted, 164 accepted, 2.783 tokens a step), at depth
  16,384 `41cfc791…` (219 drafted, 181 accepted, 3.413 tokens a step), the same in all four loads on both passes and
  the same md5s as the preset's replies in R271, R272, R273 and R275.
- **Cards:** after the load 5,037, 5,275, 4,973, 5,291, 4,247, 4,989, 4,571, 5,001 and 5,923 MiB with the replay
  against 5,083, 5,311, 5,019, 5,327, 4,283, 5,035, 4,597, 5,047 and 5,933 (−46, −36, −46, −36, −36, −46, −26, −46 and
  −10), the same in both loads of each arm; at the peak 20 to 38 MiB less on cards 0 to 7 and 10 MiB less on card 8,
  which kept 84 MiB free at its peak against 74 ([lane/mem_cards.tsv](lane/mem_cards.tsv),
  [lane/mem_diff_rp_ref.tsv](lane/mem_diff_rp_ref.tsv)).
- **Host:** lowest MemAvailable 255 (`ref1`), 261 (`rp1`), 227 (`rp2`) and 265 MiB (`ref2`); swap in use at most 498
  MiB in `rp1` and 42, 46 and 46 MiB in the others ([lane/host_mem.tsv](lane/host_mem.tsv)). The RAM watchdog stopped
  nothing.
- **Switches as each server read them** ([lane/decision_lines.txt](lane/decision_lines.txt)): `LLAMA_RS_REPLAY=1` only
  in `rp1` and `rp2`, the floor kernel and the gates block in all five.
- **The slow request:** `rp1`'s first pass at depth 16,384 took 113.26 ms a step, against 109.38 in `rp2`; it sets
  that row's spread, as `ref1`'s 120.32 did in R273.

## Why the replay pays now

With four snapshots each recurrent layer's state update writes the state after every token of a verify pass; with the
replay it writes one state and keeps the micro-batch's inputs, and a rollback costs a replay of the kept tokens in the
next pass's op. R275's group profile at depth 0 (the same build and preset) put the update at 129.53 µs a launch with
the replay against 241.61 with the snapshots, 4,034.87 µs a step less, against 178 more launch groups for the replay's
own graph (the unfused convolution, the q/k norms, the gathers of the kept tokens). Before the floor kernel, R267 found
the replay negligible on the coding agent with a decode step 0.59 ms shorter; with it the step is 3.50 ms shorter.

With the replay the state update no longer grows with the draft's length, which is one of the costs that made drafts
of 4 tokens a loss in R163 ([2026-11-13_r163_agent_draft4](../2026-11-13_r163_agent_draft4/README.md)). It removes
est. about 5 ms of a 5-token verify step, against a shortfall of est. 17.33 ms there, so drafts of 4 again are parked
as [Q2031](../../../quants/experiments.md) until a measured step says otherwise.

## Files

| File | What |
|---|---|
| [agent/agent.tsv](agent/agent.tsv), [agent/classes_rp.tsv](agent/classes_rp.tsv), [agent/agent_tables.console](agent/agent_tables.console) | the four agent runs side by side (`bench/agent_check/agent_tables.py`, `ref`'s work held fixed) and the replay's class against the preset |
| [agent/steps_rp_ref.md](agent/steps_rp_ref.md), [agent/classes_steps_rp_ref.tsv](agent/classes_steps_rp_ref.tsv) | ms a decode step by context bucket per run, and its class |
| [agent/mem_cards.tsv](agent/mem_cards.tsv), [agent/mem_cards_diff_rp_ref.tsv](agent/mem_cards_diff_rp_ref.tsv) | each card's memory after the load and at its peak per run, and the replay's difference |
| [agent/same_prompts.tsv](agent/same_prompts.tsv), [agent/prompt_by_task.tsv](agent/prompt_by_task.tsv) | prompt seconds on the turns every run read alike, and the prompt tokens each run read per task |
| [agent/capped.tsv](agent/capped.tsv) | the tasks that ran to a cap (one, in `rp2`) |
| [agent/compare.md](agent/compare.md), [agent/report_table.md](agent/report_table.md), [agent/gonogo.md](agent/gonogo.md) | the agent check's report: per task and per arm, its summary table, its go/no-go |
| [lane/steps.md](lane/steps.md), [lane/steps.tsv](lane/steps.tsv) | step 2: the step per request, tokens a step, drafted and accepted counts, the token ids' md5s, `rp` against `ref` |
| [lane/mem_cards.tsv](lane/mem_cards.tsv), [lane/mem_diff_rp_ref.tsv](lane/mem_diff_rp_ref.tsv), [lane/host_mem.tsv](lane/host_mem.tsv) | step 2: each card's MiB after each load and at its peak, `rp` against `ref`, and the host per load |
| [lane/decision_lines.txt](lane/decision_lines.txt) | step 2: the delta-net switches as each server read them |
| [lane/lane_table.md](lane/lane_table.md), [lane/lane_classes.tsv](lane/lane_classes.tsv), [lane/lane_loads.tsv](lane/lane_loads.tsv), [lane/lane_requests.csv](lane/lane_requests.csv) | step 2: the deep lane's own tables, loads and requests |
| [run/chain.sh](run/chain.sh) | the two steps in one detached chain, the lane only if it ends by 22:00 and on a quiet rig, the rig's state at the end |
| [run/launch_agent.sh](run/launch_agent.sh) | step 1, the agent check's launcher (arms, client ports and folders, the 4-hour timeout, the rig's start and end state) |
| [run/dry_lines.txt](run/dry_lines.txt) | the four server lines of step 1, with their md5: the replay's add the one word |
| [run/r280_lane.sh](run/r280_lane.sh) | step 2, the deep lane at depths 0 and 16,384 |
| [run/tables_agent.sh](run/tables_agent.sh) | the tables of step 1 |
| [run/load_tables.sh](run/load_tables.sh) | the tables of step 2 |

## Commands

The engine is the rig tarball of `9db04e32e`, the commit `pascal-p106-v5` points at (built as its candidate branch with
`TESTS=1 scripts/build_llamacpp_docker.sh fork/pascal-p106-v5-b13338`), unpacked in the rig's builds folder.

```bash
# a snapshot of this repository (git archive of the commit with these scripts) in R/repo, on a machine that runs
# only ssh, tar and the agent check's client; the rig's paths in the environment
R=<run folder>
WORK=$R RIG=<rig alias> DRY=1 bash $R/repo/docs/data/2026-12-16_r280_replay_preset_rig2/run/launch_agent.sh
( cd $R/repo && RIG=<rig alias> BIN=<the build on the rig>/bin/llama-server \
    MODEL=<models>/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
    MODEL_DRAFT=<models>/mtp-Qwen3.8-Flash-Next-draft.gguf TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz> \
    WORK=/var/tmp/r280l STEP=dry bash docs/data/2026-12-16_r280_replay_preset_rig2/run/r280_lane.sh )
setsid -f nohup env R=$R RIG=<rig alias> BIN=... MODEL=... MODEL_DRAFT=... TEXT_LOCAL=... \
  bash $R/repo/docs/data/2026-12-16_r280_replay_preset_rig2/run/chain.sh >> $R/chain.log 2>&1 < /dev/null
#   agent check 19:26:29 to 21:15:35 (ref 19:26-19:52, rp -20:11, ref2 -20:34, rp2 -21:15);
#   lane 21:15:39 to 21:42:58 (warm ref1 rp1 rp2 ref2), collected 21:43:05
# the tables, from the repository's root (python3 -I, standard library only)
bash docs/data/2026-12-16_r280_replay_preset_rig2/run/tables_agent.sh $R/agent/out/agent agent
WORK=/var/tmp/r280l bash docs/data/2026-12-16_r280_replay_preset_rig2/run/load_tables.sh <a copy of $R/lane> lane
```

The replay's code is upstream llama.cpp's (#31669, from b12723) with the fork's device stores carrying each cell's
pending tokens (C1119, [2026-12-15_c1119_rs_replay](../2026-12-15_c1119_rs_replay/README.md)); the switch is read in
`src/llama-memory-recurrent.h` and `src/llama-context.cpp`, and the replay's graph is built in
`src/models/delta-net-base.cpp` and `src/models/qwen4exp.cpp` of
[Miner Llama](https://github.com/Cinderella-Man/miner-llama/tree/9db04e32e).

The rig was checked quiet before each step, and was left with no llama process, 0 MiB on every card and stock clocks.

## Provenance and licence

Code: Miner Llama (MIT, like llama.cpp), branch `pascal-p106-v5` `9db04e32e`; the replay rollback is upstream
llama.cpp's (MIT). Model: Swift-1.5 GSQ-RCO Qwen3.8-Flash-Next Q2_0
([ukisai](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), Swift Open License 1.0 and
qwen-community-1.0) with its MTP draft file. The deep lane's prompts are its recorded agent text
([bench/deep_lane](../../../bench/deep_lane/README.md)), the same file as R271's. The agent check's tasks are the
bench's own ([bench/agent_check](../../../bench/agent_check/README.md)), from Exercism's tracks under the MIT licence.
The tables hold times, counts, memory and md5s, no text. Measured on a Manli M-P106L9-N6G (nine P106-090).
