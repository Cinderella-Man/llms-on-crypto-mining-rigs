# Flash-Next's delta-net update toward its state floor and the gates block in one launch, on nine P106s (R266, Q1996, 2026-12-15)

What this measured: C308's two switches ([2026-12-15_c308_gdn_floor](../2026-12-15_c308_gdn_floor/README.md), the
fork branch `pascal-p106-v5-gdn-floor`, rig build `c29b65366`) against the same build with both unset, on
Qwen3.8-Flash-Next's v5 preset on nine P106-090 cards.
- `GGML_CUDA_GDN_FLOOR=1` runs the delta-net state update of each recurrent layer (36 a token) on a kernel that
  stages its token inputs while the state loads are in flight. `GGML_CUDA_GDN_FLOOR_CG` sets the column groups a warp
  (1, 2 or 4; default 2).
- `GGML_CUDA_GDN_AB=1` runs each recurrent layer's beta and alpha products with their gates as one launch instead of
  five (one token) or six (2 to 4 tokens).

Both give the unset build's bits. The build machine counted 144 fewer kernels a token and 180 a 4-token pass and
measured no time; this is their time on the cards, in two parts: the decode step at depth 0 with every launch group
timed, and the coding-agent check. Registry row [Q1996](../../../quants/experiments.md).

**Result: negligible on the coding agent, a gain in the profiled decode step.**
- **Coding agent:** with both switches at one column group, a task at equal work took 2.67 and 2.78 minutes, against
  2.74 and 2.70 without (+0.2 %, inside the spread). Generation was 29.62 and 28.59 tok/s, against 29.07 and 29.41.
- **Profiled 4-token verify step:** est. 0.84 ms less, of 101.30 ms. The update gives 0.47 ms of that (best at one
  column group) and the gates block 0.45 ms. The saving is beyond the 0.31 ms by which two unset loads differ, but too
  small for whole agent runs to resolve.
- **With upstream's replay rollback:** the step is est. 1.58 ms less.
- **At one token:** the update kernel is slower (89.43 µs a launch against 81.54), so it pays only in passes of 2 or
  more tokens.
- **Replies and memory:** the same as the unset build's.

Both switches go to the negligible list at `GGML_CUDA_GDN_FLOOR_CG=1`. Running one-token passes on the default update
kernel and making one column group the default are a new code row: [Q2011](../../../quants/experiments.md) (C1258).

## The decode step at depth 0, profiled

The deep lane ([bench/deep_lane](../../../bench/deep_lane/README.md), [run/r266_lane.sh](run/r266_lane.sh)): one
server a load, a prompt of depth 0 cut from the release check's recorded agent text, 256 tokens at temperature 0
twice a load, the v5 preset's line. Every timed load ran with `GGML_CUDA_PROFILE` in group mode, which times each
launch group with CUDA events. The loads, one boot, stock clocks, 18:35–19:07:
- `warm`: unset, unprofiled (the warm-up);
- `pg`: unset, the MTP draft on (verify passes of 4 tokens);
- `g1`, `g2`, `g4`: both switches at 1, 2 and 4 column groups, the draft on;
- `p1`: unset, the draft off (one-token passes);
- `b1`: both switches at 2 column groups, the draft off.

[run/gdn_profile.py](run/gdn_profile.py) finds the target model's pass on each card, averages its launch groups and
sums the nine cards. A step is one such pass on every card. The profiler adds about 7.6 µs to every group (C140), so
the "est." figures take that off for each group a switch removes or adds. Each figure is one load. The second lane's
repeat of the unset load gives one load's spread: 39.90 µs a step in the update and 310.83 µs in the whole step.

### Four-token verify passes

| Load | Column groups | The update a step (36 launches), µs | A launch, µs | Against `pg` | The gates block a step, µs | All launch groups a step | GPU µs a step | Less than `pg` | est. less, without the profiler's events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pg` | unset | 9,182.75 | 255.08 | | 2,603.55 in 216 launches | 2,385 | 101,298.74 | | |
| `g1` | 1 | 8,717.57 | 242.15 | −465.18 | 789.03 in 36 | 2,205 | 99,091.20 | 2,207.53 | 839.53 |
| `g2` | 2 | 8,996.49 | 249.90 | −186.26 | 792.91 in 36 | 2,205 | 99,343.07 | 1,955.67 | 587.67 |
| `g4` | 4 | 9,206.58 | 255.74 | +23.84 | 811.24 in 36 | 2,205 | 99,574.90 | 1,723.84 | 355.84 |

- **The update is fastest at one column group:** 242.15 µs a launch against 255.08 unset (−5.1 %), 465.18 µs a step
  less. At two groups (the default) it saves 186.26 µs; at four it is 23.84 µs slower. So the agent pair ran at
  `GGML_CUDA_GDN_FLOOR_CG=1`.
- **The gates block:** the six launches it replaces (the beta and alpha products, the sigmoid, the add of `dt`, the
  softplus, the multiply by `a`) take 2,603.55 µs a step in `pg`; the one launch takes 789.03 µs (`g1`). Without the
  profiler's events (est.): 961.95 against 515.43, 446.52 µs a step less, 12.4 µs a layer.
- **The whole step (est.):** 0.84 ms less at one column group, 0.59 at two and 0.36 at four, of a profiled step of
  101.30 ms.

### One-token passes (the draft off)

| Load | Column groups | The update a step, µs | A launch, µs | The gates block a step, µs | All launch groups a step | GPU µs a step |
|---|---:|---:|---:|---:|---:|---:|
| `p1` | unset | 2,935.45 | 81.54 | 1,979.93 in 180 launches | 2,342 | 67,377.06 |
| `b1` | 2 | 3,190.16 | 88.62 | 710.66 in 36 | 2,198 | 66,101.11 |

- **At one token and two column groups the update is slower:** 88.62 µs a launch against 81.54, +254.71 µs a step.
  With fewer tokens to stage, the kernel's extra set-up is not paid back.
- **The gates block** saves 1,269.27 µs a step with the profiler's events and est. 175.34 without; the whole step
  est. 181.56 µs less.

### The leftover loads, after the agent pair

A second lane ran after the agent pair, at one column group, on the same boot, 21:17–21:50. Its loads:
- `warm`: unset, unprofiled (the warm-up);
- `pg`: unset again;
- `fg`: the update alone;
- `ag`: the gates block alone;
- `rp`: unset with upstream's replay rollback (`LLAMA_RS_REPLAY=1`);
- `rg`: both switches with the replay;
- `b1`: both switches, the draft off.

`fg` and `ag` are compared with this lane's `pg`, `rg` with `rp`, and `b1` with the first lane's `p1`
([lane2/](lane2/)).

| Load | Against | The update a step, µs | A launch, µs | The gates block a step, µs | GPU µs a step | est. less, without the profiler's events |
|---|---|---:|---:|---|---:|---:|
| `pg` | the first `pg` | 9,142.85 against 9,182.75 | 253.97 against 255.08 | | 100,987.90 against 101,298.74 | 310.83 |
| `fg` | `pg` | 8,680.36 (−462.49) | 241.12 | | 100,609.55 | 378.35 |
| `ag` | `pg` | 9,118.39 (−24.45) | 253.29 | 786.28 in 36 launches against 2,606.46 in 216 | 99,216.35 | 403.55 |
| `rg` | `rp` | 4,663.38 against 6,019.75 (−1,356.37) | 129.54 against 167.22 | 933.20 in 36 against 2,387.54 in 216 | 100,551.83 against 103,504.34 | 1,584.52 |
| `b1`, one group | `p1` | 3,219.31 against 2,935.45 (+283.86) | 89.43 against 81.54 | 790.67 in 36 against 1,958.24 in 180 | 66,086.61 against 67,377.06 | 196.05 |

- **Two unset loads of the same build differ by 39.90 µs a step in the update and 310.83 µs in the whole step.** That
  is one load's spread. The update's saving at one column group, 462.49 µs (`fg`) and 465.18 µs (`g1`), is far
  beyond it. The whole step's est. 0.84 ms with both switches is beyond it too; with either switch alone (0.38 and
  0.40 ms) it is only just beyond.
- **Each switch does its own part.** The update alone saves what it saves with both. With the gates block alone the
  update stays as it was (−24.45 µs, inside the spread), and the block saves est. 452.18 µs a step.
- **With the replay rollback the update saves almost three times as much:** 129.54 µs a launch against 167.22
  (−22.5 %), 1,356.37 µs a step, and the whole step est. 1.58 ms less (of 103.50 ms profiled). In the replay form the
  update writes no state copy for each drafted token, so its own time is lower (167.22 µs against 253.97), and the
  kernel's staged loads take a larger share of it.
- **At one token the update kernel is slower at either column count:** 89.43 µs a launch at one group and 88.62 at two,
  against 81.54 (+283.86 and +254.71 µs a step). The gates block still makes the whole step est. 0.20 and 0.18 ms
  shorter. The preset's verify passes are 4 tokens, so the agent check hardly runs one-token passes. Running one-token
  passes on the default update kernel is a new code row (Q2011).
- **Replies and memory:** every draft-on load wrote the unset reply, with and without the replay, and `b1` wrote the
  same ids as `p1`. `fg` and `ag` held the same MiB as `pg` on every card, and `rg` the same as `rp`. `b1` matched `p1`
  except card 6 (4,569 MiB against 4,571). The profiled loads' own tok/s are in
  [lane2/lane_table.md](lane2/lane_table.md); with one load each they have no class.

### Replies and memory

- **The same replies:** every draft-on load wrote the same 256 token ids at both passes, the unset build's reply; both
  draft-off loads wrote the same ids as each other (the draft changes the order of the sums, so its reply is another).
- **The same memory:** after the load each card held the same MiB in `pg`, `g1`, `g2` and `g4` (5,083 to 5,931 MiB
  across the nine cards, card by card equal), and in `p1` and `b1` within 2 MiB on one card.

## The agent pair: negligible

The coding-agent check ([bench/agent_check](../../../bench/agent_check/README.md)'s `preset_agent.sh`, through
[run/launch_agent.sh](run/launch_agent.sh), R265's launcher with this build): the bench's 12 tasks on the v5 preset's
line, one server a run, the runs in the order `pre` (unset), `gdn` (both switches at one column group), `pre2`, `gdn2`,
one boot, stock clocks, 19:08–21:16. [run/dry_lines.txt](run/dry_lines.txt) holds the four server lines: `gdn`'s is
`pre`'s with `GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_FLOOR_CG=1 GGML_CUDA_GDN_AB=1` added and nothing else.
[run/tables.sh](run/tables.sh) builds the tables in [agent/](agent/). Each class is the release check's rule: `gdn`
and `gdn2` against `pre` and `pre2`, and a difference beyond the larger of the two spreads is a gain or a loss.

| Measure | `gdn`, `gdn2` | `pre`, `pre2` | Difference | Class |
|---|---|---|---:|---|
| **Minutes a task at equal work** | **2.67 and 2.78** | **2.74 and 2.70** | **+0.2 %** | **negligible** |
| Generation tok/s | 29.62 and 28.59 | 29.07 and 29.41 | −0.5 % | negligible |
| Prompt tok/s | 160.4 and 148.9 | 147.6 and 156.8 | +1.6 % | negligible |
| First token, median s | 2.83 and 2.42 | 2.86 and 2.39 | 0.0 % | negligible |
| First token on a task's first turn, median s | 5.05 and 5.11 | 5.13 and 5.00 | +0.3 % | negligible |
| Longest first-token wait, s | 19.59 and 19.68 | 19.96 and 19.86 | −1.4 % | gain |
| Card joules a task at equal work | 54,287 and 56,347 | 56,239 and 54,648 | −0.2 % | negligible |

([agent/classes.tsv](agent/classes.tsv); the same with `gdn`'s work held fixed instead of `pre`'s:
[agent/classes_ref_gdn.tsv](agent/classes_ref_gdn.tsv), also negligible.)

**The decode step by the request's middle context** ([agent/steps.md](agent/steps.md),
[agent/classes_steps.tsv](agent/classes_steps.tsv)), ms a step with the requests in parentheses:

| Context | `gdn`, `gdn2` | `pre`, `pre2` | Difference | Class |
|---|---|---|---:|---|
| all | 111.90 (60) and 114.81 (96) | 113.66 (68) and 113.50 (66) | −0.2 % | negligible |
| 0 to 3,999 cells | 111.64 (16) and 111.91 (18) | 113.26 (18) and 111.54 (17) | −0.6 % | negligible |
| 4,000 to 7,999 | 111.71 (37) and 112.40 (40) | 112.95 (31) and 113.34 (43) | −1.0 % (−1.09 ms) | gain |
| 8,000 to 15,999 | 114.21 (7) and 114.74 (13) | 113.51 (13) and 113.46 (2) | +0.9 % | loss |

The delta-net state does not grow with the context, so the update's saving should be the same at every depth: the
profile's est. 0.84 ms a step is 0.7 % of a 113 ms step, inside the spread of whole runs. The context band with the most
requests shows it (−1.09 ms); the 8,000 to 15,999 band rests on 2 requests in `pre2`. Only `gdn2` (its capped task) and
the two `pre` runs reached 16,000 cells, so that band has no class.

**The same prompts:** the 11 first turns read the same 9,971 new tokens in every run, in 65.55 and 65.98 s with the
switches against 66.47 and 66.10 s without (−0.8 %, spreads 0.42 and 0.38 s): a gain by the rule
([agent/same_prompts.tsv](agent/same_prompts.tsv)). The update kernel also runs the prompt's micro-batches, 8 tokens at
a time; the gates block takes only passes of 1 to 8 tokens.

**Tasks:** `pre` and `pre2` passed 12 of 12, `gdn` and `gdn2` 11 of 12. `gdn` failed
`bugfix-python-variable-length-quantity` (23 of 31 tests) after 3 turns; `gdn2`'s `bugfix-javascript-complex-numbers`
ran to the 41-turn cap in 11.9 minutes ([agent/capped.tsv](agent/capped.tsv)). The preset samples its replies
(temperature 1.0), so any two runs take different paths: on the same Python task `pre` took 10.0 minutes and `pre2`
1.6. The switches give the unset build's bits, which the deep lane's greedy replies above show on the cards.

**Memory and health:** each card held the same MiB after the load in all four runs, and the same at its peak except
card 1 (5,472 MiB with the switches, 5,474 without) ([agent/mem_cards_diff.tsv](agent/mem_cards_diff.tsv)). The host's
lowest MemAvailable was 253 and 241 MiB with the switches and 200 and 210 MiB without. Swap use stayed at 22 MiB except
in `gdn2`, where it reached 1,205 MiB in the run with the capped task. [agent/gonogo.md](agent/gonogo.md) says NO-GO on
memory, as every Flash-Next run of this preset does. It also says NO-GO on proxy rows for the capped task (41 rows for
40 replies). There were 0 graph reallocations, 0 malformed of 270 tool calls, no NaN and no watchdog stop.

## Files

| File | What it holds |
|---|---|
| [lane/](lane/) | The first deep lane (`LANE=cg`): `lane_table.md`, `lane_classes.tsv`, `lane_requests.csv` and `lane_loads.tsv` (the lane's own tables: each pass's step, the prompts, the draft, the replies' token ids), `lane_fit.tsv` (each card's MiB after each load and the host's MemAvailable), and the profile's tables: `steps_verify4.tsv` and `steps_one.tsv` (per load: devices, passes, launch groups and GPU µs a step, the update's groups and µs), `gdn_verify4.tsv` and `gdn_one.tsv` (each arm against the unset load: the update, the replaced and new launch groups, the net, with and without the profiler's events), `sigs_*.tsv` (every launch-group signature's groups and µs a step per load), `graphs_*.tsv` (the evaluation kinds per card) |
| [lane2/](lane2/) | The second deep lane (`LANE=rest` with its own loads), the same tables: `gdn_verify4.tsv` (`fg`, `ag` against this lane's `pg`), `gdn_one.tsv` (`b1` at one column group against the first lane's `p1`), `gdn_replay.tsv` (`rg` against `rp`), `gdn_unset.tsv` (the two lanes' unset loads against each other) |
| [agent/](agent/) | The agent pair: `classes.tsv` (the classes above), `agent.tsv` (per run), `agent_ref_gdn.tsv` and `classes_ref_gdn.tsv` (`gdn`'s work held fixed), `steps.md` and `classes_steps.tsv` (the decode step by context), `same_prompts.tsv`, `prompt_by_task.tsv`, `capped.tsv`, `mem_cards.tsv` and `mem_cards_diff.tsv` (each card's MiB after the load and at its peak), `compare.md` and `gonogo.md` (the check's own report), `agent_tables*.console` |
| [run/r266_lane.sh](run/r266_lane.sh) | The deep lane's arms and loads (`LANE=cg` and `LANE=rest`; `LOADS` overrides), on [bench/deep_lane](../../../bench/deep_lane/README.md) |
| [run/lane_tables.sh](run/lane_tables.sh) | The lane's tables from its collected output |
| [run/gdn_profile.py](run/gdn_profile.py) | The launch groups of the target's pass from the group-mode profiles: the update, the gates block, every signature |
| [run/launch_agent.sh](run/launch_agent.sh) | The agent pair's launcher (R265's, with this build and run names) |
| [run/tables.sh](run/tables.sh) | The agent pair's tables |
| [run/dry_lines.txt](run/dry_lines.txt) | The agent pair's four server lines and their md5 |

## Commands

From this repository's root on the operator's machine, which runs only ssh and tar (the rig runs everything detached):

```bash
RIG=<rig> WORK=/var/tmp/r266 BIN=<the unpacked tarball>/bin/llama-server \
  MODEL=<Swift Q2_0's first shard on the rig> MODEL_DRAFT=<its MTP draft on the rig> \
  TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz> STEP=start bash docs/data/2026-12-15_r266_gdn_floor_rig2/run/r266_lane.sh
RIG=<rig> WORK=/var/tmp/r266 STEP=wait bash docs/data/2026-12-15_r266_gdn_floor_rig2/run/r266_lane.sh
RIG=<rig> WORK=/var/tmp/r266 OUT=<lane1> STEP=collect bash docs/data/2026-12-15_r266_gdn_floor_rig2/run/r266_lane.sh
WORK=/var/tmp/r266 bash docs/data/2026-12-15_r266_gdn_floor_rig2/run/lane_tables.sh <lane1> <tables1>
# the agent pair (WORK holds repo/, a git archive of this repository):
setsid -f nohup env WORK=<work> TAG=gdn CAND_ENV="GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_FLOOR_CG=1 GGML_CUDA_GDN_AB=1" \
  RIG=<rig> PORTS=2 bash <work>/repo/docs/data/2026-12-15_r266_gdn_floor_rig2/run/launch_agent.sh >> run.log 2>&1 < /dev/null
TAG=gdn bash docs/data/2026-12-15_r266_gdn_floor_rig2/run/tables.sh <work>/agent-gdn/out/agent <agent tables>
# the second lane: the same start, wait and collect steps with its own WORK and OUT, and
#   LANE=rest CG_BEST=1 LOADS="warm:pu pg:pg fg:fg ag:ag rp:rp rg:rg b1:b1"
WORK=/var/tmp/r266b BASE1=<lane1>/gp-p1.csv BASE_PG=<lane1>/gp-pg.csv \
  bash docs/data/2026-12-15_r266_gdn_floor_rig2/run/lane_tables.sh <lane2> <tables2>
```

## Provenance and licence

Measured by this project on its own rig; the tables and scripts are this repository's. The agent check's tasks are
the bench's own ([bench/agent_check](../../../bench/agent_check/README.md)), from Exercism's tracks under the MIT
licence; the deep lane's prompts are cut from the release check's recorded agent text, which is not published. The
model is UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, under the makers' licences. The
switches' code is the fork's (MIT), its designs after Strata's (MIT). Raw logs, server output and the group-profile
traces are not published.
