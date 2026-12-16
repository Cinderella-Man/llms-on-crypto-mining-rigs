# R279: Ornith's coding agent on upstream b13338 merged into v5, on a P106 rig (2026-12-16)

The backward check of the merge of upstream llama.cpp's tag b13338 into the v5 engine
([Q2003](../../../quants/experiments.md)) on Ornith-1.5-122B Pascal N2P GGUF (`valid1`), measured where the project
measures speed: on the coding agent. R269's deep lane ([2026-12-16_r269_b13338_rig1](../2026-12-16_r269_b13338_rig1/README.md))
found Ornith's decode step 2.48 % faster on the candidate and its prompt read 1.26 % to 2.18 % slower, with the same
replies. Ornith gets no new work but is checked at every engine landing: its preset must load, give the same replies
and lose no speed beyond the spread. This run measures the net on agent tasks. Four runs of Ornith's v5 preset
alternated on nine P106-090 cards (rig 1, one boot, stock clocks), each run with its own `llama-server`:

- `ref`, `ref2`: the base, `pascal-p106-v5` `357ead6d8` (`llama-server` md5 `a02269b09dbb7773cf8b04386a4f1be7`);
- `new`, `new2`: the candidate, `pascal-p106-v5-b13338` `9db04e32e` (`llama-server` md5 `49ef0138eef84e2695c780626f4f5f52`).

**In plain words:** Ornith finishes a coding task as fast on the candidate as on today's engine. It writes its replies
3 % faster but reads long prompts 2 to 3 % slower, and the faster writing wins: a task at equal work is 1.2 % shorter,
inside the runs' spread. On long reads the first token comes a few tenths of a second later. Every card holds 40 to
42 MiB more, which still leaves 318 MiB free on the fullest card. All 48 tasks passed. **Ornith passes the backward
rule on the measure that decides, the time a task takes.** The first token on long prompts is a little later: a loss
on that diagnostic, outweighed inside every task.

## The result

All four runs passed 12 of 12 tasks with no task at a cap ([agent/classes.tsv](agent/classes.tsv),
[agent/agent.tsv](agent/agent.tsv), [agent/capped.tsv](agent/capped.tsv)). Each value is one run, given by value; the
class is the release check's rule (a gain or a loss only where the difference of the two arms' means is beyond the
larger of their spreads):

| Measure (each run by value) | `new`, `new2` | `ref`, `ref2` | new − ref | class |
|---|---|---|---:|---|
| **minutes a task at equal work** (`ref`'s work) | 2.05, 2.02 | 2.06, 2.06 | −0.025 (−1.2 %) | **negligible** |
| generation tok/s | 18.90, 19.17 | 18.45, 18.46 | +0.58 (+3.1 %) | gain |
| **ms a decode step at the runs' shared mix of contexts** ([decode_steps.md](agent/decode_steps.md)) | 52.45, 52.68 | 54.21, 54.23 | −1.65 (−3.05 %) | **gain** |
| **the 21 turns all four runs read alike, prompt s** ([same_prompts.tsv](agent/same_prompts.tsv)) | 208.32, 209.54 | 204.82, 204.62 | +4.21 (+2.1 %) | **loss** |
| prompt tok/s over the session | 93.7, 96.1 | 98.0, 98.3 | −3.25 (−3.3 %) | loss |
| first token, median s | 5.17, 5.24 | 5.73, 6.38 | −0.85 (−14.0 %) | gain, the runs' paths (below) |
| first token, p90 s | 10.38, 10.71 | 10.17, 10.18 | +0.37 (+3.6 %) | loss |
| first token on a task's first turn, median s | 8.20, 8.24 | 8.23, 8.23 | −0.01 (−0.1 %) | negligible |
| longest first-token wait s (Python `affine-cipher`'s first turn in all four) | 27.87, 28.02 | 27.72, 27.78 | +0.20 (+0.7 %) | loss |
| prompt tokens read a task | 3,023, 3,022 | 3,039, 3,001 | +2.5 (+0.1 %) | negligible |
| card joules a task at equal work | 43,051, 42,248 | 43,181, 43,219 | −551 (−1.3 %) | negligible |

- **The decode step is shorter at every context** ([agent/decode_steps.md](agent/decode_steps.md); Ornith has no
  draft, so a step is one generated token, each request in the bucket of its middle context): under 3,000 tokens
  50.41 and 50.24 ms against 52.18 and 52.16 (−3.54 %); 3,000 to 4,500 51.03 and 51.34 against 52.90 and 53.15
  (−3.47 %); 4,500 to 6,000 51.87 and 52.32 against 53.72 and 53.84 (−3.14 %); 6,000 to 8,000 53.11 and 53.02 against
  54.75 and 54.84 (−3.15 %); 8,000 and over 54.90 and 55.13 against 56.45 and 55.88 (−2.05 %). Every one a gain. The
  deep lane measured −2.48 %.
- **The prompt read is slower on long reads, the same on short ones** ([agent/prompt_buckets.tsv](agent/prompt_buckets.tsv),
  ms a new prompt token per request size): 1 to 64 tokens 39.725 and 39.062 against 39.368 and 39.399 (negligible);
  65 to 600 18.662 and 17.849 against 18.293 and 17.845 (negligible); 601 to 1,400 9.803 and 9.573 against 9.527 and
  9.879 (negligible); **1,401 to 4,096 6.780 and 6.807 against 6.604 and 6.614 (+2.8 %, a loss)**, the same nine
  requests of 17,735 tokens in every run: eight tasks' second turns (the file the agent reads) and Python
  `affine-cipher`'s first turn (2,742 tokens, the longest wait in every run). The second turns' first token came at
  10.35 and 10.44 s against 10.14 and 10.16 at the median (1,452 new tokens; the report's per-turn table,
  [agent/compare.md](agent/compare.md)), where the first-token p90 sits. The 21 turns all four runs read alike (every
  task's first turn and nine more) took 2.1 % longer. The deep lane measured +1.26 % on an 8,128-token read.
- **The net on a task:** at `ref`'s work a task spends about 31 s reading prompts and 91 s decoding (the report's
  prefill and decode means). The prompt loss costs about 1 s of that and the decode gain saves about 3 s, so a task at
  equal work comes out 1.5 s shorter (2.05 and 2.02 minutes against 2.06 and 2.06), within the candidate's spread of
  0.03 minutes: negligible, and not slower.
- **The session prompt tok/s and the first-token median also carry the runs' paths.** The model samples at
  temperature 0.6, so the runs read other prompts after the first turns: the candidate's runs read 52 requests of 1 to
  64 tokens against 45, and their third turns read 262 and 228 new tokens at the median against 316 and 316. More short
  reads lower the session's tok/s and the median wait alike; held to size above, only the long reads are slower.
- **Minutes in all** (32.5 and 23.6 against 24.7 and 25.6) and **card joules a task** (57,179 and 41,516 against 43,389
  and 45,029) follow the work: `new` generated 28,971 tokens against 19,249, 20,047 and 21,133 in the other runs, most
  of the difference in JavaScript `variable-length-quantity` (8.5 minutes and 12 turns against 1.5, 3.8 and 2.0).
- **Health** ([agent/gonogo.md](agent/gonogo.md), [agent/reallocs.tsv](agent/reallocs.tsv)): 0 malformed of 265 tool
  calls (2, 2, 1 and 3 failed calls in `ref`, `new`, `ref2`, `new2`: the agent's own, answered by the tools), 0 graph reallocations, no NaN, no
  watchdog stop, no reply read again, 11 checkpoints restored in each run, no full re-processing; median cache hit from
  turn 2 98.4 %. The go/no-go is NO-GO on the host's memory only (swap 29 to 357 MiB during the load), as every Ornith
  run of this preset.
- **Card memory** ([agent/mem_cards.tsv](agent/mem_cards.tsv), [agent/mem_cards_diff.tsv](agent/mem_cards_diff.tsv)):
  after the load the candidate holds 40 MiB more on cards 0 and 2 and 42 MiB more on the others (5,676 5,664 5,622
  5,664 5,316 5,424 5,586 5,630 5,080 against 5,636 5,622 5,582 5,622 5,274 5,382 5,544 5,588 5,038), the same in both
  runs of each arm, and 42 MiB more on every card at the peak: the compute buffer the build machine measured (Q2022).
  The fullest card, card 0, peaked at 5,826 and 5,804 MiB against 5,784 and 5,762: 318 MiB free of the 6,144
  nvidia-smi gives the card, against 360. A loss by the rule, with room to spare at the preset's 49,152 tokens.
- **The host** ([agent/host_mem.tsv](agent/host_mem.tsv)): MemAvailable after the load 1,401 and 1,401 MiB against
  1,485 and 1,490, its lowest during the tasks 1,112 and 1,110 against 1,182 and 1,172 (about 70 MiB less on the
  candidate, a loss by the rule; the watchdog stops a server under 400). Swap the same: at most 353 and 355 MiB during
  the load against 352 and 357, and no growth during the tasks (337 and 343 against 339 and 343).
- **Clocks** ([agent/clocks.tsv](agent/clocks.tsv)): every card's busy SM clock median the same in all four runs
  (1,847 1,835 1,885 1,885 1,860 1,911 1,873 1,911 1,873 MHz, mean 1,875.6), so the decode gain is not the clocks.

**For the merge:** with R269's verdicts (Flash-Next's coding agent negligible, Flint negligible with the same replies),
Ornith's coding agent is not slower on the candidate, so all three release models support moving `pascal-p106-v5` to
`9db04e32e` on agentic speed. What remains is a diagnostic: long prompt reads 2 to 3 % slower and about 42 MiB more a
card (plus about 70 MiB less free host memory), which Q2022 (where the merge's extra graph nodes come from) may explain.
The move is the owner's word.

## How it ran

- **Rig 1:** nine P106-090 at stock clocks (1,911 MHz core and 4,004 MHz memory at most, 75 W), booted at 09:16 that
  morning, after R269. Before the first run: no llama process, 0 MiB on every card (P8), 3,194 MiB available, 29 MiB in
  swap, 0 Xid lines in the kernel log. Nothing else ran on the rig during the runs.
- **The builds:** the two trees R269 unpacked on the rig, md5-checked before the runs (above).
- **The check** ([run/launch_agent.sh](run/launch_agent.sh)): R269's launcher with Ornith's settings from C1118's
  ([2026-11-30_c1118_ornith_agent_b12723/run/ornith_preset.sh](../2026-11-30_c1118_ornith_agent_b12723/run/ornith_preset.sh)).
  `preset_agent.sh` needs an MTP draft and a line that begins with the harness's temperature 1.0, so each run called
  the release check (`docs/data/2026-11-03_flash_next_mtp/run/release_check_s12.sh`) itself, as C1118 did: the
  harness's line, then the preset's own arguments after it (the later `--temp 0.6` wins), the preset's environment,
  the makers' sampling on every request (temperature 0.6, top-p 0.95, top-k 20, min-p 0), 49,152 tokens, the 12 bugfix
  tasks of [bench/agent_check](../../../bench/agent_check/README.md), a 12-minute cap a task, a 50-minute budget a run,
  the RAM watchdog at its defaults. The launcher stops if `release/ornith-v5/settings.env` no longer holds the
  environment and arguments it was written for. The dry run wrote the same line for all four runs but the binary
  ([run/dry_lines.txt](run/dry_lines.txt)).
- **The runs** (the laptop as the client): `ref` 13:55:28-14:31:42, `new` 14:31:54-15:15:56, `ref2`
  15:16:08-15:53:24, `new2` 15:53:36-16:28:51; each server answered 671, 671, 672 and 671 s after its start.
- **After (16:29):** no llama process, 0 MiB on every card, 0 Xid lines, 35 MiB in swap and 3,116 MiB available, the
  run folder removed.

The run, from the repository's root on a machine that runs only ssh and Docker (`B` the builds' folder on the rig,
`MODEL` Ornith's file there):

```bash
# WORK: a local folder with repo/, a git archive of this repository
WORK=<work> RIG=<rig> MODEL=<Ornith-1.5-122B-N2P-N3P-valid1-headQ5_0.gguf> BUILDS=$B DRY=1 \
  bash docs/data/2026-12-16_r279_ornith_agent_rig1/run/launch_agent.sh
setsid -f nohup env WORK=<work> RIG=<rig> MODEL=<Ornith-1.5-122B-N2P-N3P-valid1-headQ5_0.gguf> BUILDS=$B \
  bash docs/data/2026-12-16_r279_ornith_agent_rig1/run/launch_agent.sh >> <run.log> 2>&1 < /dev/null
```

The tables (Python 3's standard library only):

```bash
bash docs/data/2026-12-16_r279_ornith_agent_rig1/run/tables_agent.sh <work>/agent-r279/out/agent \
  docs/data/2026-12-16_r279_ornith_agent_rig1/agent
```

## Files

| File | What |
|---|---|
| [agent/classes.tsv](agent/classes.tsv), [agent/agent.tsv](agent/agent.tsv) | every run's agent figures and the candidate's class against the base |
| [agent/classes_ref_new.tsv](agent/classes_ref_new.tsv), [agent/agent_ref_new.tsv](agent/agent_ref_new.tsv) | the same with the candidate's work held fixed |
| [agent/decode_steps.md](agent/decode_steps.md) | ms a decode step by the request's middle context, per run, at the shared mix, and the class |
| [agent/same_prompts.tsv](agent/same_prompts.tsv) | the turns all four runs read alike, their prompt seconds and class |
| [agent/prompt_buckets.tsv](agent/prompt_buckets.tsv) | prompt reading by request size, per run, and the class per size |
| [agent/prompt_by_task.tsv](agent/prompt_by_task.tsv) | prompt tokens and turns per task and run |
| [agent/mem_cards.tsv](agent/mem_cards.tsv), [agent/mem_cards_diff.tsv](agent/mem_cards_diff.tsv) | each card's MiB after the load and at the peak, per run, and the difference |
| [agent/host_mem.tsv](agent/host_mem.tsv) | the host's MemAvailable and swap per run: at the start, after the load, the lowest and highest |
| [agent/clocks.tsv](agent/clocks.tsv) | each card's busy SM clock per run |
| [agent/reallocs.tsv](agent/reallocs.tsv), [agent/capped.tsv](agent/capped.tsv) | graph reallocations per run and prompt size; tasks at a cap (none) |
| [agent/compare.md](agent/compare.md), [agent/gonogo.md](agent/gonogo.md), [agent/report_table.md](agent/report_table.md) | the agent check's own report |
| [run/launch_agent.sh](run/launch_agent.sh), [run/dry_lines.txt](run/dry_lines.txt) | the launcher (committed before the runs) and its dry lines |
| [run/tables_agent.sh](run/tables_agent.sh), [run/decode_steps.py](run/decode_steps.py), [run/host_mem.py](run/host_mem.py) | the tables (R269's with Ornith's decode step, the host's memory and the clocks) |

The tasks are the agent check's bugfix set (Exercism's python and javascript tracks, MIT licence), rebuilt by
[bench/agent_check](../../../bench/agent_check/README.md); no task text or recorded session is in this folder.
