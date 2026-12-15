# Two draft windows in flight on nine P106s: the lookahead's rig check (R265)

Registry: [Q1109](../../../quants/experiments.md) (the code: [2026-12-15_c624_lookahead](../2026-12-15_c624_lookahead/README.md);
its offline gate: [2026-12-15_c624_gate](../2026-12-15_c624_gate/README.md)). Date: 2026-12-15. The second rig (nine
P106-090 cards, stock clocks: 75 W, 1,911 MHz), one boot, one build for every load and run.

**On Flash-Next's coding agent the lookahead at the floor 0.5 is negligible: a task at equal work took 2.39 and 2.42
minutes with it against 2.38 and 2.41 without.** Its guesses hold on agent text (75.50 % and 73.85 % of them), so a
verify step yields 4.445 and 4.256 tokens against 3.244 and 3.297, but the step takes 150.86 and 149.75 ms against 113.03
and 114.44, and the two cancel: 29.54 and 28.50 generated tokens a second against 29.42 and 28.90. The diagnostic on the
deep lane shows where the step's time goes:
- the second window adds about 33 ms to a guessed call, which is less than C624's estimate allowed;
- drafting seven tokens on every step adds about 14 ms, guessed or not;
- a missed guess costs about 42 ms more than a plain step, 7.7 ms of it the restore of the stored state.

On greedy replies (temperature 0) the guesses hold far less (27.4 % at the floor 0.2, 34.2 % at 0.5), so the lane
loses there at every floor (+12.1 % to +48.7 % a token). The switch stays off by default. Cutting the drafting it wastes
(Q1992, Q2005) and the restore (Q2004) are the next steps.

## What ran

- **The build:** the fork's branch `pascal-p106-v5-lookahead` at `239a146a4` (C624's six commits on the replay branch
  `5a1238905`, which sits on the b12723 candidate), the switch `LLAMA_SPEC_LOOKAHEAD` off by default. One rig tarball
  (`TESTS=1`, sm_61, md5 `49932212f9fa6b951266c03a541c3f4b`), streamed to the rig and unpacked once; its
  `llama-server` md5 `f9c69a42e70a8d78458decfb6b87aed7` ([lane/build.txt](lane/build.txt)).
- **The model and settings:** Swift GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, the v5 preset
  ([release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env)) unchanged, 131,072 tokens of
  context, plus only the switch, its floor and the profilers' own variables.
- **Arms:** `pre` the preset; `la` the preset with `LLAMA_SPEC_LOOKAHEAD=1` (the floor 0.2, the default); `la0` with
  `LLAMA_SPEC_LOOKAHEAD_FLOOR=0` too (a guess on every chain); `la5` with `LLAMA_SPEC_LOOKAHEAD_FLOOR=0.5`.
- **The diagnostic first** ([run/r265_lane.sh](run/r265_lane.sh)): R268's method, one detached
  [deep-lane](../../../bench/deep_lane/README.md) run at depths 0 and 4,096 tokens. Each depth: the prompt once at
  temperature 0 with 256 tokens out (`p1`), the same again (`p2`, from the cache), then once with the preset's sampler
  (`s`). Sixteen loads alternated (14:19-16:01): `pre`, `la` and `la0` twice each with no profiler, twice each with the
  host profile and the step trace (`hpre*`, `hla*`, `hla0*`), once each with the group profile (`gpre`, `gla`,
  `gla0`). Because both floors lost, a second run (16:02-16:37) put the floor 0.5 against the preset: `la5` and `pre`
  twice each, alternated, and one `la5` load with the step trace (`hla51`).
- **Then the agent pair at the floor 0.5** ([run/launch_agent.sh](run/launch_agent.sh)): the coding-agent check
  (`bench/agent_check/preset_agent.sh`), four runs alternated on the same boot and tarball, `pre`, `la5`, `pre2`,
  `la52`, the laptop as the client on its own ports and container prefix.

The switch never turned itself off: every load with it printed its start-up line and stored the state after a window
(908 bytes of its own besides the rows) at its first guess. Every greedy reply of every load, in both lane runs, is
the same 256 token ids as the preset's, so the lookahead changes no greedy reply on the cards. The sampled replies
differ from the preset's from early on (other draws from the same distribution, as C624 found), so they are one sample
each.

## The diagnostic: what the second window, the drafting and a miss cost

### The whole step: a loss at every floor on the greedy replies

Ms a token (generation time over the tokens) with no profiler, each load by value; the class by the project's rule
(gain or loss when the difference of the means passes the larger of the two arms' ranges, else negligible).
First run ([lane/compare.md](lane/compare.md) §2):

| Request | pre1, pre2 | la1, la2 (floor 0.2) | la − pre | class | la01, la02 (floor 0) | la0 − pre | class |
|---|---:|---:|---:|---|---:|---:|---|
| depth 0, first | 44.165, 44.131 | 52.227, 52.069 | +18.1 % | loss | 57.927, 57.803 | +31.1 % | loss |
| depth 0, repeated | 41.546, 41.553 | 49.701, 49.494 | +19.4 % | loss | 54.589, 54.506 | +31.3 % | loss |
| depth 0, sampler | 41.864, 38.457 | 35.530, 35.444 | −11.6 % | gain | 47.107, 46.981 | +17.1 % | loss |
| 4,096, first | 41.655, 40.782 | 50.300, 50.115 | +21.8 % | loss | 52.614, 52.553 | +27.6 % | loss |
| 4,096, repeated | 38.156, 38.004 | 45.962, 45.857 | +20.6 % | loss | 48.066, 48.187 | +26.4 % | loss |
| 4,096, sampler | 32.991, 33.169 | 40.790, 40.891 | +23.5 % | loss | 49.190, 49.202 | +48.7 % | loss |

Second run, the floor 0.5 ([lane2/compare.md](lane2/compare.md) §2):

| Request | pre3, pre4 | la51, la52 (floor 0.5) | la5 − pre | class |
|---|---:|---:|---:|---|
| depth 0, first | 44.119, 44.008 | 49.412, 49.408 | +12.1 % | loss |
| depth 0, repeated | 41.665, 41.616 | 46.825, 46.886 | +12.5 % | loss |
| depth 0, sampler | 38.484, 38.419 | 40.838, 40.841 | +6.2 % | loss |
| 4,096, first | 40.936, 40.806 | 47.549, 47.606 | +16.4 % | loss |
| 4,096, repeated | 38.397, 37.947 | 43.653, 43.633 | +14.3 % | loss |
| 4,096, sampler | 33.180, 33.282 | 29.907, 29.838 | −10.1 % | gain |

The preset's loads of the two runs agree (44.165 and 44.131 against 44.119 and 44.008 on the first request). A higher
floor loses less on every greedy reply: the misses are what costs. On the two sampled requests together the floor 0.2
took 76.32 ms a token summed against the preset's 73.24, the floor 0.5 70.71 against 71.68. So the agent pair ran at
the floor 0.5.

Guesses on the greedy replies (the same in both loads of each arm; [lane/lookahead.tsv](lane/lookahead.tsv)): at the
floor 0.2, 53 of 95 steps guessed on the first request at depth 0, 12 held and 41 dropped; at 4,096, 60 of 77, 19
held, 41 dropped. At the floor 0.5, 24 of 100 (8 held, 16 dropped) and 34 of 81 (12, 22). At the floor 0, 88 of 91 (16,
72) and 72 of 76 (19, 53). The sampled requests held more of their guesses: at the floor 0.2, 18 of 30 and 20 of 33;
at the floor 0.5, 15 of 23 and 25 of 27.

### The step's parts

From the step traces (each step's host marks, with the tokens it verified and the drafts it accepted;
[run/la_steps.py](run/la_steps.py)), the four greedy requests pooled, steps from the fourth on, ms
([lane/steps.tsv](lane/steps.tsv), [lane2/steps.tsv](lane2/steps.tsv)). A step is **plain** when it verifies the
window's three drafts (with the switch: no guess this step), **held** when it verified a guessed second window and
kept four or more drafts, **dropped** when the guess missed. *Draft* is the drafting passes (with the preset's
prepared verify pass), *call* the verify call through the nine cards, *accept* the sampling, the accept, a missed
guess's restore and the rollback.

| Load | Kind | Steps | Tokens a step | Step | Draft | Call | Accept |
|---|---|---:|---:|---:|---:|---:|---:|
| hpre1 | plain | 379 | 2.60 | 106.73 | 12.16 | 92.98 | 0.48 |
| hpre2 | plain | 379 | 2.60 | 106.64 | 12.12 | 92.95 | 0.48 |
| hla1 (0.2) | plain | 104 | 1.97 | 122.98 | 26.15 | 95.23 | 0.47 |
| | held | 60 | 6.72 | 162.36 | 29.18 | 131.21 | 0.85 |
| | dropped | 159 | 2.34 | 165.23 | 27.66 | 128.25 | 8.22 |
| | all | 323 | 3.03 | 151.09 | 27.45 | 118.17 | 4.35 |
| hla2 (0.2) | plain | 104 | 1.97 | 125.64 | 26.13 | 97.12 | 1.22 |
| | held | 60 | 6.72 | 164.07 | 29.14 | 132.85 | 0.91 |
| | dropped | 159 | 2.34 | 165.42 | 27.60 | 128.42 | 8.29 |
| | all | 323 | 3.03 | 152.36 | 27.41 | 119.17 | 4.64 |
| hla01 (0) | held | 69 | 6.65 | 169.23 | 30.66 | 136.54 | 0.90 |
| | dropped | 235 | 2.13 | 173.54 | 28.59 | 135.60 | 8.23 |
| | all | 312 | 3.14 | 171.83 | 28.61 | 135.65 | 6.42 |
| hla02 (0) | held | 69 | 6.65 | 164.34 | 28.68 | 133.67 | 0.87 |
| | dropped | 235 | 2.13 | 170.37 | 27.82 | 133.21 | 8.23 |
| | all | 312 | 3.14 | 168.23 | 27.60 | 133.10 | 6.41 |
| hla51 (0.5) | plain | 232 | 2.27 | 121.78 | 26.72 | 93.48 | 0.48 |
| | held | 38 | 7.26 | 158.89 | 29.74 | 127.16 | 0.85 |
| | dropped | 73 | 2.44 | 163.21 | 27.91 | 125.95 | 8.23 |
| | all | 343 | 2.86 | 134.71 | 27.31 | 104.12 | 2.17 |

(At the floor 0 only 8 steps were plain; they are left out above.)

- **The second window adds about 33 ms to a call.** A guessed call (held and dropped together) against a plain call of
  the same load: +33.83 and +32.52 ms at the floor 0.2, +32.89 at 0.5; against the preset's call (92.98 and 92.95):
  +36.08 and +36.69 at 0.2, +33.38 at 0.5, +42.83 and +40.36 at the floor 0, which guesses on every step. A whole
  four-token pass through the cards is ~93 ms, so the second micro-batch overlaps about two thirds of its pass. That
  is under C624's estimated break-even for a coding reply (~55 ms) and under C271's 48.8 ms for a pipelined four-token
  micro-batch on v3's engine, and above the prose reply's (~19 ms).
- **The drafting costs ~14 ms more on every step.** The draft chains on to seven tokens on every step, guessed or not,
  and the preset's prepared verify pass is not used: 26.15, 26.13 and 26.72 ms on a plain step and 29.18, 29.14 and
  29.74 on a held one, against 12.16 and 12.12 with the switch unset. The drafting's share of a step goes from 11.4 %
  (hpre1) to 18.2 % (hla1, all steps). On a plain step this is the whole loss: 122.98 against 106.73 ms, while the call
  is 95.23 against 92.98 (Q1992 stops the chain when no guess will be made; Q1993 keeps the prepared verify).
- **A miss costs ~42 ms over a plain step, ~58 ms over the preset's step.** A dropped step took 165.23 and 165.42 ms
  (0.2) and 163.21 (0.5) for 2.34 and 2.44 tokens: 42.25, 39.78 and 41.43 ms more than a plain step of the same load,
  and 58.50, 58.78 and 56.48 ms more than the preset's step, which took 106.73 and 106.64 ms for 2.60 tokens. That is
  about 1.4 of the preset's tokens a miss (40.98 ms a token in hpre1), against Q593's 372 ms (2.9 tokens) for Q550's
  pipelined speculation. Of it, the restore of the stored state is ~7.7 ms: a dropped step's accept part is 8.22,
  8.29 and 8.23 ms against 0.47, 1.22 and 0.48 on a plain step.
- **A held guess pays well:** 162.36 and 164.07 ms (0.2), 158.89 (0.5) for 6.72 and 7.26 tokens, 24.2 and 21.9 ms a
  token against the preset's 40.98.
- **So the guesses must hold.** At these costs, with every step guessed, the lookahead beats the preset only when more
  than ~38 % of guesses hold (est. from hla1's held and dropped steps against hpre1). The greedy replies held 27.4 %
  (0.2), 34.2 % (0.5) and 22.7 % (0); the offline gate found 68 % at 0.2 on recorded agent text, which is sampled
  like the agent check.

### Card memory

From the card log, per card, the most used during a load ([lane/mem_cards.tsv](lane/mem_cards.tsv),
[lane2/mem_cards.tsv](lane2/mem_cards.tsv); [run/lane_mem.py](run/lane_mem.py)). After the load the lookahead holds the
same as the preset to the MiB (the store is made at the first guess). At the peak it holds +58, +44, +60, +44, +48,
+60, +34, +60 and +14 MiB on cards 0-8, the same at the floors 0.2, 0 and 0.5 and in both loads of each (C624's estimate
was ~50 MiB a card). Card 8, which holds the output head, peaks at 6,086 of its 6,144 MiB (58 MiB free; the preset
6,072).

The group-profile loads (`gpre`, `gla`, `gla0`) time every launch group with the stream synchronized after each
evaluation, so a guessed call's two micro-batches run one after the other there and the overlap is lost; their ms a
token are in [lane/compare.md](lane/compare.md) §1: on the first request at depth 0, 86.975 ms at the floor 0.2 and
105.326 at the floor 0 against the preset's 56.446, so without the overlap the second window costs about a whole pass.
Their traces are not published (89 to 147 MB each).

## The agent pair at the floor 0.5

Four runs of the coding-agent check alternated on one boot (16:38-18:15), stock clocks, the same tarball:
`pre` 16:38-17:11, `la5` -17:34, `pre2` -17:53, `la52` -18:15. Each run is 12 tasks of one attempt. Classed by
`bench/agent_check/class_arms.py` (the lookahead's two runs against the preset's two; gain or loss beyond the larger
spread, else negligible; [agent/classes.tsv](agent/classes.tsv)). Each run by value: `la5`, `la52` | `pre`, `pre2`.

| Measure | The lookahead (la5, la52) | The preset (pre, pre2) | Difference | Class |
|---|---:|---:|---:|---|
| minutes a task at equal work | 2.39, 2.42 | 2.38, 2.41 | +0.4 % | negligible |
| generation tok/s | 29.54, 28.50 | 29.42, 28.90 | −0.5 % | negligible |
| prompt tok/s | 149.5, 154.4 | 157.1, 150.9 | −1.3 % | negligible |
| first token, median s | 2.38, 2.40 | 3.26, 3.24 | −26.5 % | gain (see below) |
| first token, p90 s | 8.55, 8.84 | 9.01, 8.37 | +0.1 % | negligible |
| first token on a task's first turn, median s | 5.24, 5.01 | 5.01, 5.18 | +0.6 % | negligible |
| prompt tokens read a task | 3,203, 3,158 | 3,088, 3,050 | +3.6 % | loss (see below) |
| longest first-token wait s | 19.96, 20.16 | 19.78, 20.08 | +0.7 % | negligible |
| card joules a task at equal work | 48,462, 49,383 | 47,607, 48,568 | +1.7 % | negligible |

- **Tasks passed:** 12/12 in `la5`, `pre2` and `la52`, 11/12 in `pre`: its `bugfix-python-scale-generator` ran to the
  12-minute cap after two turns ([agent/capped.tsv](agent/capped.tsv)), in the preset's own run.
- **The first token's median** falls on either side of a gap in the distribution: every run has a cluster of turns
  near 2.3-2.5 s and one near 3.0-3.3 s, and the lookahead's runs had more short turns (68 and 64 turns against 59
  and 61). The p90 and the first turns are level, and the turns that read the same prompt in all four runs took 72.67
  and 71.81 s against 71.17 and 72.39 ([agent/same_prompts.tsv](agent/same_prompts.tsv), negligible): the lookahead
  does not touch prompt reading. R267 saw the same flip (one run at 3.10 s, three near 2.45).
- **Prompt tokens read a task** move with two tasks' paths: `pre`'s capped task read 1,086 tokens and `pre2`'s
  `bugfix-javascript-complex-numbers` 2,115, where the other runs read 4,788 to 4,918
  ([agent/prompt_by_task.tsv](agent/prompt_by_task.tsv)). With those two tasks left out of every run
  ([agent/classes_skip.tsv](agent/classes_skip.tsv)) a task at equal work is 1.57, 1.58 against 1.56, 1.59 (+0.0 %),
  generation 29.83, 29.13 against 29.41, 28.88 (+1.1 %), prompt tokens a task −4.3 % (a gain by the rule, from the
  same paths), and every other measure negligible.

**Verdict: negligible.** By the project's rule the switch stays in the build behind its default (off) and joins the
negligible gains tested as a group; it does not go into the preset.

### What the guesses did on agent text

The lookahead's `/metrics` counters, from each task's counters before and after it ([agent/la_tasks.tsv](agent/la_tasks.tsv),
per task; [agent/la_agent.md](agent/la_agent.md); [run/la_agent.py](run/la_agent.py)), summed over the run's tasks:

| Run | Second windows | Held | Dropped | Verify steps | Guessed share of steps | Held share of guesses | Tokens a verify step |
|---|---:|---:|---:|---:|---:|---:|---:|
| pre | 0 | 0 | 0 | 12,600 | — | — | 3.244 |
| la5 | 2,922 | 2,206 | 716 | 5,681 | 51.43 % | 75.50 % | 4.445 |
| pre2 | 0 | 0 | 0 | 5,470 | — | — | 3.297 |
| la52 | 2,467 | 1,822 | 645 | 5,079 | 48.57 % | 73.85 % | 4.256 |

The requests' own counts (each reply's `timings`) sum to the same windows, held and dropped. `pre`'s capped task
generated 19,226 tokens in 6,078 verify steps, most of them in one reply the cap cut short, which is why `pre`'s totals
are the largest. The offline gate
predicted 76.6 % of guesses holding at the floor 0.5 on recorded agent text (42.15 % of steps held, 12.88 % missed);
the pair measured 75.50 % and 73.85 %.

The decode step by the request's middle context ([agent/steps.md](agent/steps.md),
[agent/classes_steps.tsv](agent/classes_steps.tsv)): 150.86 and 149.75 ms against 113.03 and 114.44 over all requests
(+32.2 %, a loss by the rule), with 4.46 and 4.27 tokens a step against 3.33 and 3.31. A fit over each run's requests
in Q593's manner (`predicted_ms = a·steps + k·steps·context + b·held + c·dropped`, least squares, R² 0.9998 and
0.9997; [agent/la_agent.md](agent/la_agent.md) §3) gives a step with no guess at 132.49 and 123.71 ms (the preset's
runs 111.13 and 116.10), a held guess +28.25 and +35.13 ms and a dropped one +57.74 and +59.61 ms on top of it. The
deep lane's step parts say the same: the drafting of seven tokens on every step, the second window's ~33 ms and the
restore.

Card memory ([agent/mem_cards_diff.tsv](agent/mem_cards_diff.tsv)): the same as the preset after the load; at the peak
+64, +50, +64, +50, +50, +64, +38, +64 and +16 MiB on cards 0-8. Card 8 peaked at 6,088 and 6,084 of its 6,144 MiB.
Health: 0 graph reallocations; 0 malformed of 234 tool calls; no watchdog stop. The lowest MemAvailable was 202 and
292 MiB with the lookahead and 240 and 265 without, and swap use reached 672 and 554 MiB against 22 and 1,060.
`gonogo.md` says NO-GO on memory, as every Flash-Next run of this preset does, and on proxy rows for `pre`'s capped
task.

### What would make it pay (all est.)

On agent text a held guess is worth what it costs: a step yields 31 % more tokens and takes 32 % longer. The costs
measured here are the levers:
- **Q1992 (C1242):** the draft stops at four tokens on steps that make no guess, about half the steps at the floor
  0.5. On those steps the whole loss is the drafting: 26.72 ms against 12.16, while the call is 93.48 against 92.98.
- **Q2005 (C1253):** a guessed step's four extra drafting passes run beside the first window's pass through the cards,
  not before it: ~14 ms on the other half.
- **Q2004 (C1252):** a missed guess's restore without its ~7.7 ms.
- **Q1993 and Q1994:** the prepared verify back on lookahead steps, and the missed window dropped before the last card.

Est. from the step parts, the first two together take ~14 ms off an average lookahead step. At the pair's 4.36 tokens a
step that is ~150 → ~136 ms, ~31 ms a token against the preset's ~34: est. +10 % generation.

## Files

| File | What it holds |
|---|---|
| [lane/](lane/), [lane2/](lane2/) | the two deep-lane runs: `requests.csv` (per load and request: tokens, times, drafts, token-id and text md5s), `table.md` (the lane's own tables), `loads.tsv` (every load's server line), `build.txt`, `lookahead.tsv` (each request's guesses, held and dropped), `compare.md` (run/lane_tables.py), `steps.tsv` (run/la_steps.py), `mem_cards.tsv` (run/lane_mem.py), `traces/` (the step traces, gzipped: per step its host marks and counts, no text) |
| [agent/](agent/) | the agent pair: `agent.tsv` and `classes.tsv` (the release check's measures and their classes), `agent_ref_la5.tsv`/`classes_ref_la5.tsv` (the lookahead's work held fixed), `agent_skip.tsv`/`classes_skip.tsv` (two tasks' paths left out), `steps.md`/`classes_steps.tsv` (ms a decode step by context), `mem_cards.tsv`/`mem_cards_diff.tsv`, `same_prompts.tsv`, `prompt_by_task.tsv`, `capped.tsv`, `la_agent.md`/`la_tasks.tsv`/`la_requests.tsv` (the lookahead's counters per task and per request, the fit), the report's `compare.md`, `gonogo.md` and `report_table.md`, `dry_lines.txt` (the four server lines' md5s and the words only the lookahead's line has) |
| [run/r265_lane.sh](run/r265_lane.sh) | the deep-lane run (`STEP=start\|wait\|collect`; `LANE=floor5` the second run) |
| [run/launch_agent.sh](run/launch_agent.sh) | the agent pair's launcher |
| [run/la_steps.py](run/la_steps.py) | every decode step of the step traces by kind (plain, held, dropped) and part |
| [run/lane_tables.py](run/lane_tables.py) | the lane's requests, the class per request, the step parts and what is derived from them |
| [run/lane_mem.py](run/lane_mem.py) | each card's memory per load from the card log |
| [run/la_agent.py](run/la_agent.py) | the lookahead's /metrics counters per task, the requests' own counts, a guess's cost per request (least squares) |
| [run/tables.sh](run/tables.sh) | the agent check's tables (R267's, with the arm named by `TAG`, plus run/la_agent.py) |

## Commands

From this repository's root on the operator's machine, which runs only ssh and tar (the rig runs everything detached):

```bash
RIG=<rig> WORK=/var/tmp/r265 BIN=<the unpacked tarball>/bin/llama-server \
  MODEL=<Swift Q2_0's first shard on the rig> MODEL_DRAFT=<its MTP draft on the rig> \
  TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz> STEP=start bash docs/data/2026-12-15_r265_lookahead_rig2/run/r265_lane.sh
RIG=<rig> WORK=/var/tmp/r265 STEP=wait bash docs/data/2026-12-15_r265_lookahead_rig2/run/r265_lane.sh
RIG=<rig> WORK=/var/tmp/r265 OUT=<here> STEP=collect bash docs/data/2026-12-15_r265_lookahead_rig2/run/r265_lane.sh
# the second run: the same three steps with LANE=floor5 and its own WORK and OUT
python3 -I docs/data/2026-12-15_r265_lookahead_rig2/run/la_steps.py --out <OUT> > steps.tsv
python3 -I docs/data/2026-12-15_r265_lookahead_rig2/run/lane_tables.py --out <OUT> --steps steps.tsv --arms pre,la,la0 > compare.md
python3 -I docs/data/2026-12-15_r265_lookahead_rig2/run/lane_mem.py <OUT> 6144 > mem_cards.tsv
# the agent pair (WORK holds repo/, a git archive of this repository):
setsid -f nohup env WORK=<work> TAG=la5 CAND_ENV="LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0.5" RIG=<rig> PORTS=2 \
  bash <work>/repo/docs/data/2026-12-15_r265_lookahead_rig2/run/launch_agent.sh >> run.log 2>&1 < /dev/null
TAG=la5 bash docs/data/2026-12-15_r265_lookahead_rig2/run/tables.sh <work>/agent-la5/out/agent <tables>
```

The lane's tables rebuild from this folder alone: `la_steps.py --out lane/traces`, then `lane_tables.py --out lane
--steps lane/steps.tsv` (it reads `lookahead.tsv` when the lane's own records are absent).

## Provenance and licence

- The model is UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next (three shards) with its MTP draft, under the
  makers' licences: the v5 preset's file.
- The deep lane's prompts are cut from the release check's recorded agent session (its `t1swift` requests), as in
  R121 and R268; the agent check's tasks are this repository's (`bench/agent_check/tasks`). No prompt or reply text is
  published here.
- The tables and scripts are this repository's, under its licence. Raw logs, server output and the group-profile
  traces are not published.
