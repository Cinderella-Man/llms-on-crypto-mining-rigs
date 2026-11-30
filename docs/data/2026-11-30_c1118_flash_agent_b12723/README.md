# C1118: Flash-Next's coding-agent check on upstream b12723 merged into v5 (2026-11-30)

Registry row [Q1851](../../../quants/experiments.md), the merge of upstream llama.cpp's tag b12723 into the v5 engine
([2026-11-25_upstream_b12723](../2026-11-25_upstream_b12723/README.md)). The merge (the candidate branch
`pascal-p106-v5-cand-b12723`, `caf27fdae`, its final build) passed its checks on the build machine and its P106 check
([2026-11-26_c1118_b12723_p106](../2026-11-26_c1118_b12723_p106/README.md)). Before `pascal-p106-v5` moves to it, each
model's coding-agent check runs on it. This folder is Flash-Next's (Swift Qwen3.8-Flash-Next Pascal Q2 GGUF): one run
on the candidate against two runs of the same started command on the b12674 candidate `eee615cdb`, made earlier the
same day on the same rig, boot, preset and client
([the mailbox's agent check](../2026-11-28_hop_speedup/README.md#the-coding-agent-check-of-the-mailbox-for-decode-hops-rig-1-2026-11-30-13561546),
runs `mbd` and `mbd2`). The engine's path is the only difference in the started command.

**On b12723 Flash-Next's agentic speed is unchanged, but its decode step is 1.1 % slower, a loss by the class rule. So
this check does not pass as it stands.** All three runs passed 12 of 12 tasks ([class.tsv](class.tsv)):
- **A task at equal work** (the work of `mbd`, the first control run): 1.62 minutes against 1.62 and 1.65 (−0.9 %,
  negligible).
- **Generation:** 29.27 tok/s against 29.33 and 28.83 (negligible).
- **Prompts:** 157.5 tok/s against 156.6 and 151.9 (negligible). The 13 requests all three runs read on the same prompt
  and cached prefix took 77.83 s against 78.07 and 78.73 s ([same_prompts.md](same_prompts.md)).
- **First token:** median 3.14 s against 2.46 and 2.80, p90 8.30 against 8.92 and 8.34, a task's first turn 4.97
  against 4.92 and 4.95, the longest wait 19.45 against 19.55 and 19.46. All four are negligible; the median differs
  from the control's mean by exactly its band (0.51 s).
- **The decode step: a loss.** Over all requests a step took 114.27 ms against 113.14 and 112.81 (+1.1 %, against a
  band of 1.23 ms). At the three runs' shared mix of contexts it took 114.29 against 113.14 and 112.88
  ([steps_mix.md](steps_mix.md)). At 4,000 to 8,000 tokens, where 85 % of the generated tokens are, it took 114.05
  against 113.02 and 112.78 ([steps.md](steps.md)). Generation did not slow because the draft's acceptance was higher
  (0.779 against 0.770 and 0.747). Acceptance follows the text the model sampled at temperature 1.0, so it is not the
  engine's.
- **No regressions elsewhere:** no server error, 0 malformed of 60 tool calls, no reply read again, no graph
  reallocation, no full re-processing, 11 checkpoints restored as in both control runs.

**Ruled out as causes of the slower step:**
- **The cards' clocks:** busy SM clock 1,882.6 MHz, the mean of the cards' medians, against 1,875.6 in both control
  runs ([clocks.tsv](clocks.tsv)).
- **The contexts the replies sat at:** the shared mix above compares like with like.
- **The server's host buffers:** its start-up log lists the same buffers as the control's.

**One possible cause stays open: the host's swap.** The candidate ran about three and a half hours after the control,
after other work on the rig. It pushed up to 1,109 MiB of the server's memory to swap; the control runs pushed 442 and
9 ([memory.tsv](memory.tsv)). Across the boot's five runs on Flash-Next (the control's day also had two runs of the
preset without the mailbox, `pre` and `pre2`), the two runs that swapped most had the slowest steps at the five runs'
shared mix:

| run | swap highest MiB | ms a step at the five runs' shared mix |
|---|---:|---:|
| `pre` (`eee615cdb`, no mailbox) | 833 | 115.12 |
| `mbd` (`eee615cdb`) | 442 | 113.27 |
| `pre2` (`eee615cdb`, no mailbox) | 8 | 113.02 |
| `mbd2` (`eee615cdb`) | 9 | 113.22 |
| **`mbdnew` (`caf27fdae`)** | **1,109** | **114.46** |

One run of the candidate cannot tell the engine from the host's state. The next check is
[Q1975](../../../quants/experiments.md): the decode step on both builds with repeats, the loads alternated on one
boot.

**That check ran the same evening and passes the gate on the step**
([2026-11-30_r257_b12723_step](../2026-11-30_r257_b12723_step/README.md)): on the deep lane, with the two builds
alternated on this boot, the step over every greedy decode request took 107.42 and 107.01 ms on the candidate
against 107.19 and 107.76 on `eee615cdb` (negligible), the candidate swapped no more (at most 51 and 52 MiB
against 38 and 340), and the one load that swapped had that run's two slowest requests.

## The runs

Each value is one run. `mbdnew` is the candidate; `mbd` and `mbd2` are the control. `pre` and `pre2` ran on the
control's engine and boot without the mailbox, so they are context only, not part of the class.

| | **`mbdnew`** | **`mbd`** | **`mbd2`** | `pre` | `pre2` |
|---|---|---|---|---|---|
| engine | **`caf27fdae` (b12723)** | **`eee615cdb` (b12674)** | **`eee615cdb`** | `eee615cdb` | `eee615cdb` |
| tasks run (rig's local time) | **18:48:30–19:07:57** | **14:42:35–15:02:09** | **15:30:20–15:45:36** | 14:01:26–14:37:01 | 15:07:44–15:24:45 |
| passed; turns | **12/12; 65** | **12/12; 68** | **12/12; 62** | 11/12; 93 | 12/12; 65 |
| minutes, all tasks | **19.3** | **19.4** | **15.1** | 35.4 | 16.9 |
| minutes a task at equal work (`mbd`'s work) | **1.62** | **1.62** | **1.65** | 1.72 | 1.64 |
| generation tok/s | **29.27** | **29.33** | **28.83** | 27.34 | 29.08 |
| ms a decode step, all requests | **114.27** | **113.14** | **112.81** | 116.00 | 112.73 |
| the draft's acceptance; tokens a step | **0.779; 3.34** | **0.770; 3.31** | **0.747; 3.24** | 0.722; 3.17 | 0.757; 3.27 |
| prompt tok/s | **157.5** | **156.6** | **151.9** | 150.6 | 149.5 |
| first token median; p90; a task's first turn median, s | **3.14; 8.30; 4.97** | **2.46; 8.92; 4.92** | **2.80; 8.34; 4.95** | 2.36; 8.72; 5.28 | 3.21; 8.31; 4.98 |
| longest first-token wait s | **19.45** | **19.55** | **19.46** | 20.20 | 19.84 |
| prompt tokens read a task; generated, all tasks | **3,314; 25,659** | **3,333; 25,828** | **2,936; 18,584** | 4,528; 46,127 | 3,030; 21,546 |
| reply tokens re-read | **0** | **0** | **0** | 0 | 0 |
| cards' joules a task at equal work | **33,091** | **33,689** | **34,445** | 35,505 | 34,298 |
| lowest MemAvailable MiB; swap highest MiB | **291; 1,109** | **335; 442** | **252; 9** | 315; 833 | 277; 8 |
| busy SM clock, mean of the cards' medians, MHz | **1,882.6** | **1,875.6** | **1,875.6** | 1,875.6 | 1,874.1 |

In `pre`, `bugfix-javascript-complex-numbers` ran to the 12-minute limit and one task took 11.4 minutes on one long
reply, so its minutes and work are not comparable. No task in the three classed runs ran to a cap
([capped.tsv](capped.tsv) is empty). Every server sampled all its tokens under the tool-call grammar
([grammar.tsv](grammar.tsv)), as since b12674.

## The class

The rule ([run/class.py](run/class.py), fixed and pushed at 18:45, before the candidate's first task): the candidate
is compared with the mean of the control's two runs. The band is the largest of three gaps:
- R227's gap between two runs of the v5 preset's line (C912's [class.tsv](../2026-11-24_c912_flash_agent/class.tsv),
  the band of rows 12a and C912);
- the control's own gap between its two runs;
- 1 % of the control's mean.

A measure is a gain or a loss only where the candidate differs from the control's mean by more than the band. After the
run a tolerance of 1e-9 was added to that comparison. Without it, the first-token median (3.14 against a mean of 2.63
s, band 0.51) printed as a loss through floating-point rounding, although at the inputs' two decimals it equals the
band. No other class changed.

| measure | `mbdnew` | `mbd`; `mbd2` | against the mean | band | class |
|---|---:|---|---:|---:|---|
| minutes a task at equal work | 1.62 | 1.62; 1.65 | −0.9 % | 0.03 | negligible |
| generation tok/s | 29.27 | 29.33; 28.83 | +0.7 % | 0.50 | negligible |
| ms a decode step, all requests | 114.27 | 113.14; 112.81 | +1.1 % | 1.23 | **loss** |
| prompt tok/s | 157.5 | 156.6; 151.9 | +2.1 % | 4.7 | negligible |
| first token median s | 3.14 | 2.46; 2.80 | +19.4 % | 0.51 | negligible |
| first token p90 s | 8.30 | 8.92; 8.34 | −3.8 % | 0.58 | negligible |
| first token on a task's first turn, median s | 4.97 | 4.92; 4.95 | +0.7 % | 0.05 | negligible |
| prompt tokens read a task | 3,314 | 3,333; 2,936 | +5.7 % | 396.6 | negligible |
| reply tokens re-read a task | 0 | 0; 0 | — | 17.92 | negligible |
| longest first-token wait s | 19.45 | 19.55; 19.46 | −0.3 % | 0.195 | negligible |

## How it ran

- **Rig:** nine P106-090 cards at stock clocks. The candidate's run used the control's boot, about three and a half
  hours later. Before it the rig had no llama process, 0 MiB on every card, no Xid line in the kernel log and 21 MiB
  of swap in use; after it the same, with the run's folder removed.
- **Engine:** the candidate's final build, the tree `llama.cpp-20261125-caf27fdae-pascal-p106-v5-cand-b12723`
  (`llama-server` md5 `664f7fecc154b80a90f830ba5e76f378`), the one row 12c checked. The control's tree is
  `llama.cpp-20261124-eee615cdb-pascal-p106-v5-cand-b12674` (`llama-server` md5 `2727faf28b5b34dfe42399a9d431da67`).
- **The preset:** [release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env) at commit
  `6513e440` (131,072 tokens of context, its eighth change four chunks a hop), plus the mailbox for decode hops
  (`GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64`), as in the control's `mbd` and `mbd2`. The preset took
  the mailbox as its ninth change later that day (`38591d18`), so this is the v5 preset's line as it is now.
- **Harness:** [bench/agent_check/preset_agent.sh](../../../bench/agent_check/preset_agent.sh) with one arm, from a
  copy of the repository at `6513e440`. A separate machine was the client, as in the control.
- **The started command** was 1,805 bytes, the dry line byte for byte (md5 `9b1c55c3ebb828cccd032554ed1a5964`). With
  the engine's path replaced by the control's it equals `mbd`'s started command byte for byte (md5
  `11145f5894951e3249e9ddc43badc5d1`, the same as `mbd2`'s).
- **Times:** launched 18:43:14; tasks 18:48:30–19:07:57; the harness's report and end state at 19:08:11, exit 0.

The run, from a copy of the repository at `6513e440`, with `MODELS` the rig's model folder:

```bash
ARMS=mbdnew ENV_mbdnew="GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64" \
  NEW=llama.cpp-20261125-caf27fdae-pascal-p106-v5-cand-b12723 \
  MODEL=$MODELS/flash_next/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  DRAFT=$MODELS/flash_next/mtp-Qwen3.8-Flash-Next-draft.gguf \
  RIG=rig CLIENT=local RIGDIR=<a folder on the rig> OUT=<out> RIG_PORT=8282 RELAY_PORT=8318 PROXY_PORT=18818 \
  CLIENT_DIR=<client bench folder> CLIENT_OUT=<client results folder> PREFIX=<container prefix> AGENT_BY=21:00 \
  STEPS="files agent report" bash bench/agent_check/preset_agent.sh
```

The tables, from the repository's root, with `CONTROL` and `CAND` the two runs' collected `agent/` folders and `T` a
scratch folder (Python 3's standard library only):

```bash
bash docs/data/2026-11-30_c1118_flash_agent_b12723/run/tables.sh $CONTROL $CAND $T
```

## Files

| File | What |
|---|---|
| [class.tsv](class.tsv) | `run/class.py`: the candidate against the control's two runs per measure, the three gaps, the band and the class |
| [agent.tsv](agent.tsv) | `bench/agent_check/agent_tables.py`: the five runs side by side at `mbd`'s work (time, work and card-energy columns) |
| [work.tsv](work.tsv), [work.md](work.md) | `bench/agent_check/report.py work`: prompt tokens read, tokens generated, replies re-read, the longest first-token wait (the three classed runs) |
| [steps.md](steps.md) | ms a decode step by the context at the request's middle, the five runs (R203's `flash_steps.py`) |
| [steps_mix.md](steps_mix.md) | the decode step at one shared mix of contexts: the three classed runs, then all five (C912's `steps_mix.py`) |
| [same_prompts.md](same_prompts.md) | the 13 requests the three classed runs read on the same prompt and cached prefix (C854b's `same_prompts.py`) |
| [clocks.tsv](clocks.tsv) | each card's busy SM clock over each run's tasks (C854b's `busy_clocks.py`), from the windows in [windows.tsv](windows.tsv) |
| [memory.tsv](memory.tsv) | the host's memory each run, from the harness's RAM-watchdog log: swap at the start and its highest, the lowest MemAvailable, the largest swap-out in 10 s |
| [reallocs.tsv](reallocs.tsv) | graph reallocations by prompt size (`scripts/realloc_counts.py`) |
| [grammar.tsv](grammar.tsv) | the tokens each server sampled while the tool-call grammar applied |
| [capped.tsv](capped.tsv) | tasks that ran to the 12-minute or turn cap in a classed run (none) |
| [mbdnew_report_table.md](mbdnew_report_table.md), [mbdnew_compare.md](mbdnew_compare.md), [mbdnew_gonogo.md](mbdnew_gonogo.md) | the harness's own report of the candidate's run; its go/no-go is NO-GO on memory only, as for every Flash-Next run on the 4 GB host |
| `agent/<run>/turns.csv`, `agent/<run>/attempts.csv` | each run's per-turn rows and scored attempts |
| [run/class.py](run/class.py) | the class rule |
| [run/tables.sh](run/tables.sh) | builds every table here from the two runs' collected folders |

The tasks are the agent check's 12 coding tasks ([bench/agent_check](../../../bench/agent_check/)). The tables are
this repository's licence; raw server logs, card logs and transcripts are not published.
