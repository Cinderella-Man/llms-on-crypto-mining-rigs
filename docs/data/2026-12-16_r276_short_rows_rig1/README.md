# Upstream's short-row soft_max and sum_rows on Flash-Next, nine P106 cards (R276; Q2019; 2026-12-16)

What this measured: whether upstream llama.cpp b13338's one-thread-per-row soft_max and sum_rows kernels (llama.cpp
#33187) change Qwen3.8-Flash-Next's replies, memory or coding-agent speed on nine P106-090 cards. For rows of at most 8
values upstream gives each row one thread, which adds the row's values in another order than the warp kernels do. The
upstream-b13338 candidate of Miner Llama keeps the warp kernels unless `GGML_CUDA_SHORT_ROWS=1`
([2026-12-16_c1251_b13338](../2026-12-16_c1251_b13338/README.md)). Registry row Q2019 in
[quants/experiments.md](../../../quants/experiments.md); the switch is in [docs/switches.md](../../switches.md).

Setup:
- the fork's `pascal-p106-v5` at `9db04e32e` (upstream b13338 merged), `llama-server` md5
  `49ef0138eef84e2695c780626f4f5f52`, every run on this one build;
- Swift GSQ-RCO Q2_0 with its MTP draft, the v5 preset
  ([release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env), with
  `GGML_SCHED_FAST_HOST_INPUT=1`) unchanged but for the switch in one arm (and `-lv 4` in the two reply loads, the
  group profile's words in step 4);
- the first rig at stock clocks (75 W, 1,911 MHz), 4 GB of host RAM as sold, one boot for every run.

Four steps, each on the rig alone:

| Step | Tool | Arms, in the order they ran | What |
|---|---|---|---|
| 1. Replies and memory | deep lane ([bench/deep_lane](../../../bench/deep_lane/README.md)) | `ref1`, `short1` | depth 0 twice, 256 tokens at temperature 0, `-lv 4` |
| 2. Coding agent | agent check ([bench/agent_check](../../../bench/agent_check/README.md)) | `ref`, `short`, `ref2`, `short2` | 12 tasks a run, the release check's task set |
| 3. The step | deep lane | `warm`, `ref1`, `short1`, `short2`, `ref2` | depths 0 and 16,384, two passes each, 256 tokens at temperature 0 |
| 4. Where the time goes | deep lane with the group profile | `gref1`, `gshort1`, `dshort1`, `dref1` | depth 0, a four-token verify (`g*`, the draft on) and a one-token decode (`d*`, the draft off) |

`ref*` run the preset as it is; `short*` add `GGML_CUDA_SHORT_ROWS=1`.

## Where the switch acts

The candidate takes the short kernels only for a soft_max or a contiguous sum_rows whose rows hold at most 8 values
(`softmax.cu`, `sumrows.cu`; `sum.cu` reaches the sum_rows kernel only in a build without CUB, and the CUDA 12 builds
for the P106 have it). Flash-Next's graph has no such rows with this preset:
- **the hyper-connections** mix and scatter their four streams through sigmoids, a scale and adds
  (`build_hc_mix`, `build_hc_combine` in `src/models/qwen4exp.cpp`), with no soft_max or sum_rows;
- **the router** takes a soft_max over the 512 experts and sums the 10 chosen weights (`build_moe_ffn` in
  `src/llama-graph.cpp`), both inside the fused top-k MoE launch on the cards, and the MoE tail cut sums the same 10
  weights (`build_moe_tail`): rows of 512 and 10;
- **the PLE gate** sums over a whole embedding row (`build_ple`);
- **sampling on the cards** (`-bs`), the target's and the MTP draft's, takes its soft_max over the top 20 tokens and its
  sums through CUB;
- attention runs as flash attention (`-fa on`), so it has no soft_max node.

So the switch is expected to change nothing on this preset; step 4 checks that on the cards.

## Result

**The switch runs no kernel on Flash-Next's v5 preset: the same launches, the same replies, the same memory, and
negligible on the coding agent.** A task at equal work took 1.93 and 1.88 minutes with the switch against 1.94 and 1.85
without (+0.5 %, within the spread of 0.09); no measure of the agent check is a gain or a loss by the rule.
- **The cards run the same launches:** in the group profile each pair has the same launch groups with the same counts
  on every card, and the soft_max, sum_rows and sum groups have the same median time a launch.
- **Replies:** the same greedy token ids and draft counts in every load: at depth 0 in all eight loads with the draft,
  at depth 16,384 in step 3's four, and the one-token reply in step 4's two.
- **Memory:** the same MiB on every card, after the load and at the peak, in every step.
- **The step:** within the spread in the agent check and in the deep lane, but for one row that the rule calls a loss
  (depth 0's second pass, +0.10 ms against a spread of 0.09) where both arms run the same kernels.

**Verdict: negligible, quality-neutral (`[same]`: the same launches and replies).** Upstream's default (on) would not
block a later merge for Flash-Next: with it, the v5 preset runs exactly what it runs without it. The switch does not go
into the preset, since it changes nothing there, and stays off. Other models can differ: Flint's router sums the
weights of 6 experts a token, a row short enough for the kernel wherever that sum is not part of the fused router
launch, and this run did not look at Flint or Ornith.

### 1. Replies and memory: the same

The two reply loads match on every measure but the step's noise ([load/](load/)):

- **Replies:** the same greedy token ids on both requests in both loads (`0d1121be…`, the same md5 as the preset's
  depth-0 reply in [R273](../2026-12-16_r273_fast_host_input_rig2/README.md)), 269 drafted and 164 accepted tokens,
  2.783 tokens a step. No reply parts, so there is no first parting token to look at.
- **Cards:** the same MiB on all nine cards after the load (5,083, 5,311, 5,019, 5,327, 4,283, 5,035, 4,597, 5,047 and
  5,933) and at the peak (5,194, 5,420, 5,130, 5,436, 4,392, 5,146, 4,702, 5,158 and 6,042); card 8 kept 102 MiB free
  at its peak.
- **Host:** lowest MemAvailable 294 MiB (`ref1`) and 288 MiB (`short1`), at most 28 MiB of swap in use in both; the RAM
  watchdog stopped nothing. Each server answered 307 and 306 s after its start.
- **The switch as read:** `ref1`'s server listed 47 switches set, `short1`'s 48, the extra one
  `GGML_CUDA_SHORT_ROWS=1` ([load/switch_lines.txt](load/switch_lines.txt)).
- **Step:** 103.88 and 96.93 ms a step on the two requests of `ref1`, 102.20 and 96.92 on those of `short1`. With one
  load an arm there is no spread to class them by: the class column in [load/steps.md](load/steps.md) reads "gain"
  against a spread of 0.00, which one load cannot give. The first request of a fresh load varies from load to load (by
  9.65 ms between three loads of one arm in [R271](../2026-12-16_r271_kv_rows_rig2/README.md)).

### 2. The coding agent: negligible on every measure

Each run by value: with the switch (`short`, `short2`) | the preset (`ref`, `ref2`). The class is
[bench/agent_check/class_arms.py](../../../bench/agent_check/class_arms.py)'s: a gain or a loss only where the
difference of the means is beyond the larger of the two arms' spreads (the difference between an arm's two runs).

| Measure | Switch | Preset | Difference | Class |
|---|---|---|---:|---|
| tasks passed | 12/12, 12/12 | 12/12, 12/12 | | |
| minutes a task at equal work (`ref`'s work) | 1.93, 1.88 | 1.94, 1.85 | +0.5 % | negligible |
| generation tok/s | 27.76, 28.65 | 27.64, 28.94 | −0.3 % | negligible |
| prompt tok/s | 151.4, 150.3 | 149.3, 158.4 | −1.9 % | negligible |
| first token median s | 2.37, 2.24 | 2.33, 2.42 | −2.9 % | negligible |
| first token p90 s | 8.01, 7.95 | 8.04, 7.92 | 0.0 % | negligible |
| first token on a task's first turn, median s | 4.85, 4.83 | 4.92, 4.81 | −0.5 % | negligible |
| prompt tokens read a task | 3,253, 3,106 | 2,859, 3,098 | +6.7 % | negligible |
| reply tokens re-read a task | 0, 19 | 0, 0 | | negligible |
| longest first-token wait s | 19.61, 19.71 | 19.71, 19.22 | +1.0 % | negligible |
| card joules a task at equal work | 39,805, 38,314 | 39,959, 38,229 | −0.1 % | negligible |
| draft acceptance | 0.703, 0.734 | 0.710, 0.747 | | |
| tokens a step | 3.11, 3.20 | 3.13, 3.24 | | |
| minutes, all tasks | 18.1, 21.7 | 23.2, 21.4 | | |

- **No task ran to a cap** in any run ([agent/capped.tsv](agent/capped.tsv)). The minutes for all tasks follow what
  each run generated, which differs from run to run at the preset's temperature of 1.0: per task
  ([agent/compare.md](agent/compare.md)) the runs differ in both directions, by as much as 4.5 and 4.8 minutes in
  `ref2` and `short2` against 1.8 and 1.5 in `ref` and `short` for `bugfix-python-variable-length-quantity`. A task at
  equal work holds that work fixed.
- **The same prompts:** the 12 turns that read the same new tokens on the same cached length in all four runs (every
  task's first turn, 10,746 tokens) took 69.29 and 68.79 s with the switch against 69.14 and 68.66 without (+0.2 %,
  negligible: the spreads are 0.50 and 0.48; [agent/same_prompts.tsv](agent/same_prompts.tsv)).
- **One reply re-read:** in `short2` one turn read 225 tokens of the model's own reply again (0.18 s of prompt time a
  task). The preset's runs re-read none; R273's four runs none either. One turn in four runs is not tied to the switch,
  which runs no kernel of its own on this preset (step 4).

The decode step by context: each request in the bucket of its middle context (its start plus half the tokens it
generated), ms a decode step from the draft's accepted tokens and mean length
([agent/steps_short_ref.md](agent/steps_short_ref.md),
[agent/classes_steps_short_ref.tsv](agent/classes_steps_short_ref.tsv), R267's
[steps_replay.py](../2026-12-15_r267_rs_replay_agent/run/steps_replay.py)):

| Middle context (cells) | Switch | Preset | Requests | Difference, class |
|---|---|---|---|---|
| 0 to 3,999 | 113.92, 116.12 | 120.62, 114.20 | 20, 19 / 20, 16 | −2.39 (−2.0 %), negligible |
| 4,000 to 7,999 | 112.05, 111.37 | 112.77, 112.00 | 48, 43 / 39, 38 | −0.67 (−0.6 %), negligible |
| 8,000 to 15,999 | 113.01, 112.12 | 115.13, 112.02 | 8, 12 / 6, 10 | −1.01 (−0.9 %), negligible |
| all | 112.37, 112.05 | 113.40, 112.10 | 76, 74 / 65, 64 | −0.54 (−0.5 %), negligible |

Each card's memory, from the card log ([agent/mem_cards.tsv](agent/mem_cards.tsv),
[agent/mem_cards_diff_short_ref.tsv](agent/mem_cards_diff_short_ref.tsv), R267's
[mem_cards.py](../2026-12-15_r267_rs_replay_agent/run/mem_cards.py)): the same in all four runs on every card, after
the load (5,158, 5,386, 5,094, 5,402, 4,358, 5,110, 4,672, 5,122 and 6,008 MiB) and at the peak (5,264, 5,472, 5,188,
5,490, 4,444, 5,204, 4,742, 5,216 and 6,072 MiB); card 8 kept 72 MiB free at its peak.

Health: 48 of 48 attempts finished; 0 graph reallocations; 0 malformed of 256 tool calls; no NaN; the RAM watchdog
stopped nothing (lowest MemAvailable 311 and 277 MiB with the switch, 287 and 248 without). Swap in use grew through
each run, to 411 and 462 MiB with the switch and 1,173 and 771 MiB without; each server's stop freed it. R273's check
had its control in the same places, the first and third runs, and saw the same pattern (1,088 and 883 MiB against 408
and 369) with another switch. Here the two arms run the same kernels, so the swap follows something other than the
switch: the run's place in the order or the text it generated. The report's go/no-go ([agent/gonogo.md](agent/gonogo.md))
is NO-GO on memory, as in every Flash-Next run of this preset, and GO on everything else.

### 3. The step at depths 0 and 16,384

Five deep-lane loads, alternated ([lane/](lane/)): `warm` (the preset, so that the model's files are read once before
the timed loads; not compared), then `ref1`, `short1`, `short2` and `ref2`. Each answered depth 0 (a 64-token prompt)
and depth 16,384 (a prompt of exactly 16,384 tokens) twice, 256 tokens at temperature 0. The second pass reads 4 new
tokens on the cached prompt. The step is the server's generation time over its steps
([lane/steps.md](lane/steps.md), R271's [lane_steps.py](../2026-12-16_r271_kv_rows_rig2/run/lane_steps.py)):

| Depth, pass | Switch (`short1`, `short2`), ms | Preset (`ref1`, `ref2`), ms | Difference | Spread | Class |
|---|---|---|---:|---:|---|
| 0, 1 | 102.93, 103.24 | 101.89, 103.18 | +0.55 | 1.29 | negligible |
| 0, 2 | 96.94, 96.85 | 96.75, 96.84 | +0.10 | 0.09 | loss by the rule |
| 16,384, 1 | 124.25, 112.73 | 116.70, 112.67 | +3.80 | 11.52 | negligible |
| 16,384, 2 | 108.83, 109.17 | 108.86, 108.81 | +0.17 | 0.34 | negligible |

- **The row the rule calls a loss** is depth 0's second pass: +0.10 ms (+0.1 %) against a spread of 0.09 ms. Both
  arms run the same launches (step 4), so two loads gave this request a band narrower than its load-to-load variation:
  R273's two loads of the same preset on the same request took 98.40 and 97.11 ms. It is not a loss of the switch's.
- **Replies:** at depth 0 the token ids `0d1121be…` (269 drafted, 164 accepted, 2.783 tokens a step), at depth
  16,384 `41cfc791…` (219 drafted, 181 accepted, 3.413 tokens a step), the same in all four loads on both passes and
  the same as R273's.
- **Cards:** the same MiB in all four loads after the load (as in step 1) and at the peak: 5,248, 5,458, 5,172, 5,474,
  4,430, 5,188, 4,732, 5,200 and 6,070 MiB; card 8 kept 74 MiB free at its peak
  ([lane/mem_cards.tsv](lane/mem_cards.tsv), [lane/mem_diff_short_ref.tsv](lane/mem_diff_short_ref.tsv)).
- **Host:** lowest MemAvailable 246 (`ref1`), 280 (`short1`), 245 (`short2`) and 258 MiB (`ref2`); swap in use at most
  51, 502, 52 and 55 MiB ([lane/host_mem.tsv](lane/host_mem.tsv)). The RAM watchdog stopped nothing.
- **The slow request:** `short1`'s first pass at depth 16,384 took 124.25 ms a step, against 112.73, 116.70 and 112.67
  in the other three loads; it sets that row's spread. In `short1` the host's swap passed 100 MiB 9 s into the server's
  read of the 16,384-token prompt and reached 502 MiB; this request was the first after that read. In R273 the slow request sat in
  the same place, after the same swap (348 MiB in `ref1`, the preset's load there). The swap falls on a load of either
  arm, so it is not the switch's.

### 4. Where the time goes: no launch takes the short kernels

Four deep-lane loads with every launch group timed (`GGML_CUDA_PROFILE_MODE=group`), depth 0 twice, 256 tokens at
temperature 0: `gref1` and `gshort1` with the draft (verify passes of 4 tokens), `dshort1` and `dref1` without it
(one-token passes). Every soft_max, sum_rows and sum group by its launches and µs a launch, median and mean
([profile/profile_rows.tsv](profile/profile_rows.tsv), [run/profile_rows.py](run/profile_rows.py)); "on" and "off" are
the draft:

| Group | What it is | Launches, on / off | Median µs, preset → switch, on | off | Mean µs, on | off |
|---|---|---|---|---|---|---|
| `SOFT_MAX+ARGSORT+GET_ROWS+SUM_ROWS+CLAMP+DIV ffn_moe_probs` | the router: soft_max over 512 experts, the 10 chosen weights' sum, one fused launch | 10,274 / 26,302 | 18.43 → 18.43 | 18.43 → 18.43 | 22.67 → 22.51 | 20.12 → 20.24 |
| `SUM_ROWS` (unnamed node) | the PLE gate's sum over an embedding row, card 0 | 202 / 548 | 10.24 → 10.24 | 10.24 → 10.24 | 15.50 → 16.61 | 11.79 → 12.68 |
| `SOFT_MAX top_p_softmax` | sampling on the cards, over the top 20 tokens | 777 / 546 | 10.24 → 10.24 | 9.22 → 8.19 | 13.66 → 13.23 | 13.41 → 13.23 |
| `SUM top_p_index_f32` | sampling: a sum, through CUB | 777 / 546 | 9.22 → 9.22 | 7.17 → 7.17 | 11.77 → 455.21 | 10.76 → 10.96 |
| `SOFT_MAX dist_probs`, `SUM dist_index_f32` | the final draw | 1 / 2 each | | | | |

- **The same launches:** each pair ran the same launch groups with the same counts on every card: 501,394 groups in
  `gref1` and `gshort1`, 1,193,766 in `dref1` and `dshort1`.
- **The medians are equal** on every group above but `top_p_softmax` without the draft, 9.22 against 8.19 µs: one step
  of the profiler's clock, which moves in steps of about 1.02 µs, so a group of 10 µs moves in steps of about 10 %.
- **The means move more, from single launches.** `top_p_index_f32`'s +3,767 % with the draft is one launch: the first
  evaluation's took 346.39 ms in `gshort1` against 1.62 ms in `gref1` (a first-call cost; CUB's sum is not one of the
  switch's kernels). The PLE gate's +7.2 % and +7.5 % come from a few slower launches; its medians are equal. Small
  groups drift this much between any two loads: of the 488 groups (counted by card) with at least 100 launches and 5 to
  40 µs a launch, 35 moved their mean by more than 7 % between `gref1` and `gshort1`; 66 of 559 between `dref1` and
  `dshort1`.
- **The whole profile:** 26,939.52 ms of GPU time over all launch groups in `gref1` against 27,245.98 in `gshort1`;
  344.77 ms of the 306.47 ms difference is that one first launch, so without it `gshort1` is 38.30 ms shorter (−0.1 %).
  Without the draft, 40,849.18 against 40,819.46 ms (−0.1 %).
- **Replies:** the same token ids in each pair, `0d1121be…` with the draft (269 drafted, 164 accepted) and
  `30870817…` without it (the preset's one-token reply in
  [R275](../2026-12-16_r275_gdn_prologue_rig2/README.md)).

## Files

| File | What |
|---|---|
| [load/steps.md](load/steps.md), [load/steps.tsv](load/steps.tsv) | the reply loads' step per request, tokens a step, drafted and accepted counts, the token ids' md5s (R271's `lane_steps.py`) |
| [load/mem_cards.tsv](load/mem_cards.tsv), [load/mem_diff_short_ref.tsv](load/mem_diff_short_ref.tsv) | each card's MiB after each reply load and at its peak, and `short` against `ref` (one load each, so no spread; R269's `lane_mem.py`) |
| [load/host_mem.tsv](load/host_mem.tsv) | per reply load: the lowest MemAvailable and the most swap in use (the RAM watchdog's samples) |
| [load/switch_lines.txt](load/switch_lines.txt) | per reply load: the count of switches the server read, and whether `GGML_CUDA_SHORT_ROWS` was among them |
| [load/lane_table.md](load/lane_table.md), [load/lane_classes.tsv](load/lane_classes.tsv), [load/lane_loads.tsv](load/lane_loads.tsv), [load/lane_requests.csv](load/lane_requests.csv) | the deep lane's own tables, loads and requests of step 1 |
| [agent/agent.tsv](agent/agent.tsv), [agent/classes_short.tsv](agent/classes_short.tsv), [agent/agent_tables.console](agent/agent_tables.console) | the four agent runs side by side (`bench/agent_check/agent_tables.py`, `ref`'s work held fixed) and the switch's class against the preset |
| [agent/steps_short_ref.md](agent/steps_short_ref.md), [agent/classes_steps_short_ref.tsv](agent/classes_steps_short_ref.tsv) | ms a decode step by context bucket per run, and its class |
| [agent/mem_cards.tsv](agent/mem_cards.tsv), [agent/mem_cards_diff_short_ref.tsv](agent/mem_cards_diff_short_ref.tsv) | each card's memory after the load and at its peak per run, and the switch's difference |
| [agent/same_prompts.tsv](agent/same_prompts.tsv), [agent/prompt_by_task.tsv](agent/prompt_by_task.tsv) | prompt seconds on the turns every run read alike, and the prompt tokens each run read per task |
| [agent/capped.tsv](agent/capped.tsv) | the tasks that ran to a cap (none) |
| [agent/compare.md](agent/compare.md), [agent/report_table.md](agent/report_table.md), [agent/gonogo.md](agent/gonogo.md) | the agent check's report: per task and per arm, its summary table, its go/no-go |
| [lane/steps.md](lane/steps.md), [lane/steps.tsv](lane/steps.tsv) | step 3: the step per request, tokens a step, drafted and accepted counts, the token ids' md5s, `short` against `ref` |
| [lane/mem_cards.tsv](lane/mem_cards.tsv), [lane/mem_diff_short_ref.tsv](lane/mem_diff_short_ref.tsv), [lane/host_mem.tsv](lane/host_mem.tsv) | step 3: each card's MiB after each load and at its peak, `short` against `ref`, and the host per load |
| [lane/switch_lines.txt](lane/switch_lines.txt) | step 3: the count of switches each server read, and whether `GGML_CUDA_SHORT_ROWS` was among them |
| [lane/lane_table.md](lane/lane_table.md), [lane/lane_classes.tsv](lane/lane_classes.tsv), [lane/lane_loads.tsv](lane/lane_loads.tsv), [lane/lane_requests.csv](lane/lane_requests.csv) | step 3: the deep lane's own tables, loads and requests |
| [profile/profile_rows.tsv](profile/profile_rows.tsv) | step 4: every soft_max, sum_rows and sum launch group per arm, its launches, total ms, mean and median µs a launch, and all launch groups together |
| [profile/lane_requests.csv](profile/lane_requests.csv), [profile/lane_table.md](profile/lane_table.md) | step 4: the deep lane's requests (token ids' md5s, draft counts) and its own table (the profiler's cost is in these times) |
| [run/r276_load.sh](run/r276_load.sh) | step 1, the two reply loads |
| [run/launch_agent.sh](run/launch_agent.sh) | step 2, the agent check's launcher (arms, client ports and folders, the 4-hour timeout, the rig's start and end state) |
| [run/dry_lines.txt](run/dry_lines.txt) | the four server lines of step 2, with their md5: the switch's add the one word |
| [run/tables_agent.sh](run/tables_agent.sh) | the tables of step 2 |
| [run/r276_lane.sh](run/r276_lane.sh) | steps 3 (`LANE=a`) and 4 (`LANE=b`) |
| [run/load_tables.sh](run/load_tables.sh) | the tables of steps 1 and 3 |
| [run/profile_rows.py](run/profile_rows.py) | step 4's table: every soft_max, sum_rows and sum launch group in each arm's profile, its launches, mean and median time |

## Commands

The engine is the rig tarball of `pascal-p106-v5` at `9db04e32e` (the candidate branch `pascal-p106-v5-b13338` built
with `TESTS=1 scripts/build_llamacpp_docker.sh fork/pascal-p106-v5-b13338`), unpacked in the rig's builds folder.

```bash
# from the repository root on a machine that runs only ssh and tar; the rig's paths in the environment
export RIG=<rig alias> BIN=<the build on the rig>/bin/llama-server \
  MODEL=<models>/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  MODEL_DRAFT=<models>/mtp-Qwen3.8-Flash-Next-draft.gguf \
  TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz>
D=docs/data/2026-12-16_r276_short_rows_rig1
# step 1
WORK=<run folder on the rig> STEP=dry bash $D/run/r276_load.sh
WORK=<same> STEP=start bash $D/run/r276_load.sh   # 17:45:27 to 17:56:42
WORK=<same> STEP=wait bash $D/run/r276_load.sh
WORK=<same> OUT=<folder> STEP=collect bash $D/run/r276_load.sh
WORK=<same> bash $D/run/load_tables.sh <folder> $D/load
# steps 3 and 4, each after the one before has ended
LANE=a WORK=<run folder on the rig> STEP=dry bash $D/run/r276_lane.sh
LANE=a WORK=<same> STEP=start bash $D/run/r276_lane.sh   # 19:44:29 to 20:18:42
LANE=a WORK=<same> STEP=wait bash $D/run/r276_lane.sh
LANE=a WORK=<same> OUT=<folder a> STEP=collect bash $D/run/r276_lane.sh
BASE=ref WORK=<same> bash $D/run/load_tables.sh <folder a> $D/lane
LANE=b WORK=<another run folder on the rig> STEP=dry bash $D/run/r276_lane.sh
LANE=b WORK=<same> STEP=start bash $D/run/r276_lane.sh   # 20:18:59 to 20:42:27
LANE=b WORK=<same> STEP=wait bash $D/run/r276_lane.sh
LANE=b WORK=<same> OUT=<folder b> STEP=collect bash $D/run/r276_lane.sh
python3 -I $D/run/profile_rows.py <folder b> gref:gshort dref:dshort > $D/profile/profile_rows.tsv
```

Step 2, from a snapshot of this repository (`git archive` of the commit with these scripts) in `WORK/repo`, with
`MODELS` and `BUILDS` the rig's folders when they differ from the launcher's defaults:

```bash
WORK=... RIG=<rig alias> DRY=1 bash repo/docs/data/2026-12-16_r276_short_rows_rig1/run/launch_agent.sh
setsid -f nohup env WORK=... RIG=<rig alias> bash repo/docs/data/2026-12-16_r276_short_rows_rig1/run/launch_agent.sh \
  >> run.log 2>&1 < /dev/null     # 17:57:13 to 19:44:24
# the tables, from the repository's root, with OUT the check's collected agent/ folder (WORK/agent/out/agent)
bash docs/data/2026-12-16_r276_short_rows_rig1/run/tables_agent.sh $OUT agent
```

Steps 2 to 4 ran as one detached chain on the operator's machine: the agent check, then each lane after a check that
the rig was quiet (no compute process on any card, no llama process) and a dry run.

The candidate's code, in
[ggml/src/ggml-cuda/](https://github.com/Cinderella-Man/miner-llama/tree/9db04e32e/ggml/src/ggml-cuda):
`softmax.cu` (`soft_max_f32_short`, taken for rows of at most `CUDA_SOFT_MAX_SHORT_NCOLS` = 8 values),
`reduce_rows.cuh` and `sumrows.cu` (`reduce_rows_f32_short`, at most `CUDA_REDUCE_ROWS_SHORT_NCOLS` = 8), and
`fork-switches.cuh` (`ggml_cuda_short_rows_enabled`). The graph's soft_max and sum_rows nodes are in
`src/llama-graph.cpp` (`build_moe_ffn`, `build_moe_tail`) and `src/models/qwen4exp.cpp` (`build_ple`).

The rig was checked quiet before each step, and was left with no llama process, 0 MiB on every card and stock clocks.

## Provenance and licence

Code: Miner Llama (MIT, like llama.cpp), `pascal-p106-v5` `9db04e32e`; the short-row kernels are upstream llama.cpp's
(MIT). Model: Swift-1.5 GSQ-RCO Qwen3.8-Flash-Next Q2_0
([ukisai](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), Swift Open License 1.0 and
qwen-community-1.0) with its MTP draft file. The deep lane's prompts are its recorded agent text
([bench/deep_lane](../../../bench/deep_lane/README.md)), the same file as R271's and R273's. The agent check's tasks are
the bench's own ([bench/agent_check](../../../bench/agent_check/README.md)), from Exercism's tracks under the MIT
licence. The tables hold times, counts, memory and md5s, no text. Measured on a Manli M-P106L9-N6G (nine P106-090).
