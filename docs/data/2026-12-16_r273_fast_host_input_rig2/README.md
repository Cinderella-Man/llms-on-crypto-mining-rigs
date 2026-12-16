# Upstream's asynchronous host inputs on Flash-Next, nine P106 cards (R273; Q2014; 2026-12-16)

What this measured: whether upstream llama.cpp b13338's asynchronous host-input copy (llama.cpp #30685) changes
Qwen3.8-Flash-Next's replies, memory or coding-agent speed on nine P106-090 cards. A graph split's inputs are copied
to its card before it runs. When the scheduler keeps a single copy of its inputs (no pipeline parallelism) and an
input sits in host memory on the CPU backend, upstream sends it with an asynchronous set on the card's stream and lets
the host wait for that stream once per split. Without it, the scheduler waits for the card before each such input and
copies it with a blocking set. Upstream uses the asynchronous copy wherever the backend offers it. The
upstream-b13338 candidate of Miner Llama keeps it off unless `GGML_SCHED_FAST_HOST_INPUT=1`, because the host's
wait covers the card's whole stream, and the fork keeps evaluations in flight on it
([2026-12-16_c1251_b13338](../2026-12-16_c1251_b13338/README.md)). Registry row Q2014 in
[quants/experiments.md](../../../quants/experiments.md); the switch is in [docs/switches.md](../../switches.md).

Setup:
- the fork's candidate branch `pascal-p106-v5-b13338` at `9db04e32e` (upstream b13338 merged into `pascal-p106-v5`),
  `llama-server` md5 `49ef0138eef84e2695c780626f4f5f52`, every run on this one build;
- Swift GSQ-RCO Q2_0 with its MTP draft, the v5 preset
  ([release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env)) unchanged but for the switch in
  one arm (and `-lv 4` in the two reply loads);
- the second rig at stock clocks (75 W, 1,911 MHz), 4 GB of host RAM as sold, one boot for every run.

Three steps, each on the rig alone:

| Step | Tool | Arms, in the order they ran | What |
|---|---|---|---|
| 1. Replies and memory | deep lane ([bench/deep_lane](../../../bench/deep_lane/README.md)) | `pre1`, `fast1` | depth 0 twice, 256 tokens at temperature 0, `-lv 4` |
| 2. Coding agent | agent check ([bench/agent_check](../../../bench/agent_check/README.md)) | `pre`, `fast`, `pre2`, `fast2` | 12 tasks a run, the release check's task set |
| 3. The step | deep lane | `warm`, `ref1`, `fast1`, `fast2`, `ref2` | depths 0 and 16,384, two passes each, 256 tokens at temperature 0 |

`pre*` and `ref*` run the preset as it is; `fast*` add `GGML_SCHED_FAST_HOST_INPUT=1`. Step 3 ran because the agent
check moved its generation speed beyond the spread.

## Where the switch acts

With `-lv 4` the server prints llama.cpp's own scheduler lines ([load/scheduler_lines.txt](load/scheduler_lines.txt)).
The target context runs with pipeline parallelism and four input copies ("sched copies = 4"), so it never takes the
asynchronous copy. Neither does the MTP draft's shared scheduler, which has four copies too. The draft keeps one
scheduler for each batch shape of up to 8 tokens (`LLAMA_MTP_GRAPH_KEEP=1`), and each of those has one input copy:
the drafting passes of one token and the catch-up batches of two, three and four tokens. Six such schedulers
were made in each load. These are where the switch acts. No log line marks a copy that took the asynchronous path.

## Result

**Negligible on the coding agent, with a small gain in the step, the same replies and the same memory.** A task at
equal work took 1.33 and 1.29 minutes with the switch against 1.33 and 1.32 without (−1.1 %, within the spread of
0.04). No measure is a loss by the rule.
- **The step is a little shorter.** In the agent check a decode step took 112.29 and 111.58 ms over all requests with
  the switch against 113.11 and 112.61 (−0.8 %, a gain: the spreads are 0.71 and 0.50). In the deep lane at depth
  16,384, second pass, it took 108.95 and 108.96 ms against 109.26 and 109.20 (−0.27 ms, a gain: the spread is 0.07).
  The lane's other three requests are within their spreads, each of them shorter with the switch.
- **The prompts that every run read alike** took 76.74 and 77.08 s with the switch against 77.45 and 77.44 (−0.7 %, a
  gain).
- **Generation:** 28.77 and 28.98 tok/s against 28.10 and 28.21 (+2.6 %, a gain). About a third of it is the step; the
  rest is the runs' different text, of which the switch's runs accepted more drafted tokens.
- **Replies:** the same greedy token ids and draft counts at depth 0 in all six timed loads and at depth 16,384 in
  the lane's four.
- **Memory:** the same MiB on every card after the load, and at the peak at the same depth; the same lowest
  MemAvailable on the host, within each arm's own variation.

**Verdict: negligible by the agent check, a gain in its diagnostics, quality-neutral (the same replies).** Upstream's
default (on) does not block landing the candidate: with it, Flash-Next's v5 preset gives the same replies and memory
and is not slower. The fork kept it off because the host's wait would sit behind the evaluations it keeps in flight,
and that did not show on this preset. The switch stays off in the candidate. Turning it on in the v5 preset once the
preset runs on the candidate is Q2027.

### 1. Replies and memory: the same

The two reply loads match on every measure but the step's noise ([load/](load/)):

- **Replies:** the same greedy token ids on both requests in both loads (`0d1121be…`, the same md5 as the preset's
  depth-0 reply in [R271](../2026-12-16_r271_kv_rows_rig2/README.md) and
  [R272](../2026-12-16_r272_share_compute_buffers_rig2/README.md)), 269 drafted and 164 accepted tokens, 2.783 tokens a
  step.
- **Cards:** the same MiB on all nine cards after the load (5,083, 5,311, 5,019, 5,327, 4,283, 5,035, 4,597, 5,047 and
  5,933) and at the peak (5,194, 5,420, 5,130, 5,436, 4,392, 5,146, 4,702, 5,158 and 6,042).
- **Host:** lowest MemAvailable 283 MiB (`pre1`) and 291 MiB (`fast1`), at most 24 MiB of swap in use in both; the RAM
  watchdog stopped nothing. Each server answered 224 and 225 s after its start.
- **Step:** 103.70 and 96.94 ms a step on the two requests of `pre1`, 101.68 and 96.63 on those of `fast1`, 27.74 and
  28.06 tok/s. With one load an arm there is no spread to class them by (the class column in
  [load/steps.md](load/steps.md) has none); the first request of a fresh load varies from load to load, by 9.65 ms
  between three loads of one arm in R271.

### 2. The coding agent

Each run by value: with the switch (`fast`, `fast2`) | the preset (`pre`, `pre2`). The class is
[bench/agent_check/class_arms.py](../../../bench/agent_check/class_arms.py)'s: a gain or a loss only where the
difference of the means is beyond the larger of the two arms' spreads (the difference between an arm's two runs).

| Measure | Switch | Preset | Difference | Class |
|---|---|---|---:|---|
| tasks passed | 12/12, 12/12 | 12/12, 12/12 | | |
| minutes a task at equal work (`pre`'s work) | 1.33, 1.29 | 1.33, 1.32 | −1.1 % | negligible |
| generation tok/s | 28.77, 28.98 | 28.10, 28.21 | +2.6 % | gain |
| prompt tok/s | 147.0, 162.9 | 156.4, 158.9 | −1.7 % | negligible |
| first token median s | 2.36, 2.36 | 2.45, 2.72 | −8.7 % | negligible |
| first token p90 s | 7.77, 8.39 | 8.07, 8.04 | +0.3 % | negligible |
| first token on a task's first turn, median s | 4.87, 4.82 | 5.00, 4.90 | −2.1 % | gain |
| prompt tokens read a task | 3,203, 3,249 | 3,086, 3,234 | +2.1 % | negligible |
| reply tokens re-read a task | 0, 0 | 0, 0 | | negligible |
| longest first-token wait s | 19.63, 19.52 | 19.50, 19.33 | +0.8 % | negligible |
| card joules a task at equal work | 27,856, 27,026 | 27,812, 27,662 | −1.1 % | negligible |
| draft acceptance | 0.742, 0.743 | 0.724, 0.723 | | |
| tokens a step | 3.23, 3.23 | 3.17, 3.17 | | |
| minutes, all tasks | 29.7, 17.7 | 16.0, 17.1 | | |

- **The generation gain is mostly what the runs generated.** tok/s is tokens a step over the time a step takes. The
  switch's runs accepted more drafted tokens (3.23 and 3.23 tokens a step against 3.17 and 3.17), and acceptance
  follows the text, which differs from run to run at the preset's temperature of 1.0. With the same text the switch
  drafts and accepts exactly what the preset does (step 1, and step 3 below). The step itself is 0.8 % shorter (the
  next table), so about a third of the +2.6 % is the switch.
- **No task ran to a cap** in any run ([capped.tsv](agent/capped.tsv)). The minutes for all tasks follow what each run
  generated: in `fast`, `bugfix-javascript-variable-length-quantity` took 9.7 minutes against 1.4, 1.7 and 3.3 in
  `pre`, `pre2` and `fast2`, and its third turn grew the context from 18,480 to 21,933 tokens; per task
  ([agent/compare.md](agent/compare.md), [agent/prompt_by_task.tsv](agent/prompt_by_task.tsv)) the runs differ in both
  directions. A task at equal work holds that work fixed.
- **The same prompts:** the 13 turns that read the same new tokens on the same cached length in all four runs (every
  task's first turn and one more, 12,451 tokens) took 76.74 and 77.08 s with the switch against 77.45 and 77.44
  without (−0.7 %, a gain by the rule: the spreads are 0.33 and 0.01; [agent/same_prompts.tsv](agent/same_prompts.tsv)).
  The first turns' first token, 4.87 and 4.82 s against 5.00 and 4.90, is the same gain seen from the client.

The decode step by context: each request in the bucket of its middle context (its start plus half the tokens it
generated), ms a decode step from the draft's accepted tokens and mean length
([agent/steps_fast_pre.md](agent/steps_fast_pre.md), [agent/classes_steps_fast_pre.tsv](agent/classes_steps_fast_pre.tsv),
R267's [steps_replay.py](../2026-12-15_r267_rs_replay_agent/run/steps_replay.py)):

| Middle context (cells) | Switch | Preset | Requests | Difference, class |
|---|---|---|---|---|
| 0 to 3,999 | 111.13, 111.27 | 111.30, 111.21 | 22, 15 / 17, 20 | −0.06 (−0.1 %), negligible |
| 4,000 to 7,999 | 112.03, 111.52 | 113.12, 112.85 | 42, 46 / 46, 38 | −1.21 (−1.1 %), gain |
| 8,000 to 15,999 | 112.23, 114.79 | 118.21, 112.65 | 11, 3 / 2, 6 | −1.92 (−1.7 %), negligible |
| 16,000 and up | 115.71, — | —, — | 3, 0 / 0, 0 | not classed |
| all | 112.29, 111.58 | 113.11, 112.61 | 78, 64 / 65, 64 | −0.92 (−0.8 %), gain |

Each card's memory, from the card log ([agent/mem_cards.tsv](agent/mem_cards.tsv),
[agent/mem_cards_diff_fast_pre.tsv](agent/mem_cards_diff_fast_pre.tsv), R267's
[mem_cards.py](../2026-12-15_r267_rs_replay_agent/run/mem_cards.py)): after the load the same on every card in all
four runs (5,158, 5,386, 5,094, 5,402, 4,358, 5,110, 4,672, 5,122 and 6,008 MiB). The peak is 10 to 16 MiB higher on
cards 0 to 7 and 4 to 6 MiB on card 8 in both of the switch's runs, which `mem_cards_diff` calls a loss, but the runs
did not reach the same context: each card rose to its higher peak at the first request past about 10,000 tokens
(13:34:32 in `fast`, at 10,576 cached tokens; 14:32:39 in `fast2`, at 10,128), and the preset's runs never went past
9,841 tokens. In step 3, at the same depth of 16,384 tokens, both arms peak at the same MiB on every card.

Health: all four loads valid; 0 graph reallocations; 0 malformed of 250 tool calls; no NaN; the RAM watchdog stopped
nothing (lowest MemAvailable 291 and 294 MiB with the switch, 290 and 240 without). Swap in use grew through each of
the preset's runs, to 1,088 and 883 MiB, and stopped at 408 and 369 MiB in the switch's runs, while the page cache grew
by as much as the swap; each server's stop freed it. R267 saw the same swap in one run of four with the same preset
and none in the others, so two runs an arm do not tie this to the switch. The report's go/no-go
([agent/gonogo.md](agent/gonogo.md)) is NO-GO on memory, as in every Flash-Next run of this preset, and GO on
everything else.

### 3. The step at depths 0 and 16,384

Five deep-lane loads, alternated ([lane/](lane/)): `warm` (the preset, so that the model's files are read once before
the timed loads; not compared), then `ref1`, `fast1`, `fast2` and `ref2`. Each answered depth 0 (a 64-token prompt)
and depth 16,384 (a prompt of exactly 16,384 tokens) twice, 256 tokens at temperature 0. The second pass reads 4 new
tokens on the cached prompt. The step is the server's generation time over its steps
([lane/steps.md](lane/steps.md), R271's [lane_steps.py](../2026-12-16_r271_kv_rows_rig2/run/lane_steps.py)):

| Depth, pass | Switch (`fast1`, `fast2`), ms | Preset (`ref1`, `ref2`), ms | Difference | Spread | Class |
|---|---|---|---:|---:|---|
| 0, 1 | 103.40, 103.42 | 103.13, 103.82 | −0.06 | 0.69 | negligible |
| 0, 2 | 96.73, 96.76 | 98.40, 97.11 | −1.01 | 1.29 | negligible |
| 16,384, 1 | 112.74, 113.03 | 120.32, 113.09 | −3.83 | 7.22 | negligible |
| 16,384, 2 | 108.95, 108.96 | 109.26, 109.20 | −0.27 | 0.07 | gain |

- **Replies:** at depth 0 the token ids `0d1121be…` (269 drafted, 164 accepted, 2.783 tokens a step), at depth
  16,384 `41cfc791…` (219 drafted, 181 accepted, 3.413 tokens a step), the same in all four loads on both passes.
- **Cards:** the same MiB in all four loads after the load (as in step 1) and at the peak: 5,248, 5,458, 5,172, 5,474,
  4,430, 5,188, 4,732, 5,200 and 6,070 MiB; card 8 kept 74 MiB free at its peak
  ([lane/mem_cards.tsv](lane/mem_cards.tsv), [lane/mem_diff_fast_ref.tsv](lane/mem_diff_fast_ref.tsv)). At this
  depth the switch changes no card's peak. What raised the agent runs' peaks past 10,000 tokens (step 2) is not
  known, since the preset's agent runs never reached that context.
- **Host:** lowest MemAvailable 243 (`ref1`), 262 (`fast1`), 257 (`fast2`) and 261 MiB (`ref2`); swap in use at most
  348 MiB in `ref1`, the first load after `warm`, and 46, 47 and 48 MiB in the others
  ([lane/host_mem.tsv](lane/host_mem.tsv)). The RAM watchdog stopped nothing.
- **The slow request:** `ref1`'s first pass at depth 16,384 took 120.32 ms a step, against 113.09, 112.74 and 113.03
  in the other three loads; it sets that row's spread.

## Files

| File | What |
|---|---|
| [load/scheduler_lines.txt](load/scheduler_lines.txt) | per reply load: the switch as the server read it, then each context's pipeline parallelism and scheduler copies and the MTP draft's per-size schedulers with their input copies |
| [load/steps.md](load/steps.md), [load/steps.tsv](load/steps.tsv) | the reply loads' step per request, tokens a step, drafted and accepted counts, the token ids' md5s (R271's `lane_steps.py`) |
| [load/mem_cards.tsv](load/mem_cards.tsv), [load/mem_diff_fast_pre.tsv](load/mem_diff_fast_pre.tsv) | each card's MiB after each reply load and at its peak, and `fast` against `pre` (one load each, so no spread; R269's `lane_mem.py`) |
| [load/host_mem.tsv](load/host_mem.tsv) | per reply load: the lowest MemAvailable and the most swap in use (the RAM watchdog's samples) |
| [load/lane_table.md](load/lane_table.md), [load/lane_classes.tsv](load/lane_classes.tsv), [load/lane_loads.tsv](load/lane_loads.tsv), [load/lane_requests.csv](load/lane_requests.csv) | the deep lane's own tables, loads and requests of step 1 |
| [agent/agent.tsv](agent/agent.tsv), [agent/classes_fast.tsv](agent/classes_fast.tsv), [agent/agent_tables.console](agent/agent_tables.console) | the four agent runs side by side (`bench/agent_check/agent_tables.py`, `pre`'s work held fixed) and the switch's class against the preset |
| [agent/steps_fast_pre.md](agent/steps_fast_pre.md), [agent/classes_steps_fast_pre.tsv](agent/classes_steps_fast_pre.tsv) | ms a decode step by context bucket per run, and its class |
| [agent/mem_cards.tsv](agent/mem_cards.tsv), [agent/mem_cards_diff_fast_pre.tsv](agent/mem_cards_diff_fast_pre.tsv) | each card's memory after the load and at its peak per run, and the switch's difference |
| [agent/same_prompts.tsv](agent/same_prompts.tsv), [agent/prompt_by_task.tsv](agent/prompt_by_task.tsv) | prompt seconds on the turns every run read alike, and the prompt tokens each run read per task |
| [agent/capped.tsv](agent/capped.tsv) | the tasks that ran to a cap (none) |
| [agent/compare.md](agent/compare.md), [agent/report_table.md](agent/report_table.md), [agent/gonogo.md](agent/gonogo.md) | the agent check's report: per task and per arm, its summary table, its go/no-go |
| [lane/steps.md](lane/steps.md), [lane/steps.tsv](lane/steps.tsv) | step 3: the step per request, tokens a step, drafted and accepted counts, the token ids' md5s, `fast` against `ref` |
| [lane/mem_cards.tsv](lane/mem_cards.tsv), [lane/mem_diff_fast_ref.tsv](lane/mem_diff_fast_ref.tsv), [lane/host_mem.tsv](lane/host_mem.tsv) | step 3: each card's MiB after each load and at its peak, `fast` against `ref`, and the host per load |
| [lane/scheduler_lines.txt](lane/scheduler_lines.txt) | step 3: the switch as each server read it, and the draft's re-plans (no `-lv 4` here, so no scheduler copies) |
| [lane/lane_table.md](lane/lane_table.md), [lane/lane_classes.tsv](lane/lane_classes.tsv), [lane/lane_loads.tsv](lane/lane_loads.tsv), [lane/lane_requests.csv](lane/lane_requests.csv) | step 3: the deep lane's own tables, loads and requests |
| [run/r273_load.sh](run/r273_load.sh) | step 1, the two reply loads |
| [run/launch_agent.sh](run/launch_agent.sh) | step 2, the agent check's launcher (arms, client ports and folders, the 4-hour timeout, the rig's start and end state) |
| [run/dry_lines.txt](run/dry_lines.txt) | the four server lines of step 2, with their md5: the switch's add the one word |
| [run/r273_lane.sh](run/r273_lane.sh) | step 3, the deep lane at depths 0 and 16,384 |
| [run/load_tables.sh](run/load_tables.sh) | the tables of steps 1 and 3 |
| [run/tables_agent.sh](run/tables_agent.sh) | the tables of step 2 |

## Commands

The engine is the rig tarball of `pascal-p106-v5-b13338` at `9db04e32e` (built with
`TESTS=1 scripts/build_llamacpp_docker.sh fork/pascal-p106-v5-b13338`), unpacked in the rig's builds folder.

```bash
# from the repository root on a machine that runs only ssh and tar; the rig's paths in the environment
export RIG=<rig alias> BIN=<the candidate's build on the rig>/bin/llama-server \
  MODEL=<models>/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  MODEL_DRAFT=<models>/mtp-Qwen3.8-Flash-Next-draft.gguf \
  TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz>
# step 1
WORK=<run folder on the rig> STEP=dry bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/r273_load.sh
WORK=<same> STEP=start bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/r273_load.sh   # 12:46:27 to 12:54:55
WORK=<same> STEP=wait bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/r273_load.sh
WORK=<same> OUT=<folder> STEP=collect bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/r273_load.sh
WORK=<same> bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/load_tables.sh <folder> load
# step 3
WORK=<run folder on the rig> STEP=dry bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/r273_lane.sh
WORK=<same> STEP=start bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/r273_lane.sh   # 14:35:15 to 15:02:40
WORK=<same> STEP=wait bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/r273_lane.sh
WORK=<same> OUT=<folder> STEP=collect bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/r273_lane.sh
BASE=ref WORK=<same> bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/load_tables.sh <folder> lane
```

Step 2, from a snapshot of this repository (`git archive` of the commit with these scripts) in `WORK/repo`, with
`MODELS` and `BUILDS` the rig's folders when they differ from the launcher's defaults:

```bash
WORK=... RIG=<rig alias> DRY=1 bash repo/docs/data/2026-12-16_r273_fast_host_input_rig2/run/launch_agent.sh
setsid -f nohup env WORK=... RIG=<rig alias> bash repo/docs/data/2026-12-16_r273_fast_host_input_rig2/run/launch_agent.sh \
  >> run.log 2>&1 < /dev/null     # 12:55:13 to 14:33:07
# the tables, from the repository's root, with OUT the check's collected agent/ folder (WORK/agent/out/agent)
bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/tables_agent.sh $OUT agent
```

The candidate's code, in
[ggml/src/ggml-backend.cpp](https://github.com/Cinderella-Man/miner-llama/blob/9db04e32e/ggml/src/ggml-backend.cpp):
`ggml_backend_sched_copy_input` (the asynchronous copy, taken only where the split's backend has no event for the
current copy, the input's backend is the CPU and its buffer is in host memory) and `ggml_backend_sched_new` (where
the switch and the backend's `fast_async_host_input` capability set it per backend). The draft's per-size schedulers
are in `src/llama-context.cpp` (`process_ubatch_graph`).

The rig was checked quiet before each step, and was left with no llama process, 0 MiB on every card and stock clocks.

## Provenance and licence

Code: Miner Llama (MIT, like llama.cpp), branch `pascal-p106-v5-b13338` `9db04e32e`; the asynchronous copy is upstream
llama.cpp's (MIT). Model: Swift-1.5 GSQ-RCO Qwen3.8-Flash-Next Q2_0
([ukisai](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), Swift Open License 1.0 and
qwen-community-1.0) with its MTP draft file. The deep lane's prompts are its recorded agent text
([bench/deep_lane](../../../bench/deep_lane/README.md)), the same file as R271's. The agent check's tasks are the
bench's own ([bench/agent_check](../../../bench/agent_check/README.md)), from Exercism's tracks under the MIT licence.
The tables hold times, counts, memory and md5s, no text. Measured on a Manli M-P106L9-N6G (nine P106-090).
