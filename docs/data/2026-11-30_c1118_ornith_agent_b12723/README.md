# Ornith on the upstream b12723 candidate: one coding-agent run against the control (C1118 gate 26, Q1851; 2026-11-30)

**In plain words.** The v5 engine's candidate merge of upstream llama.cpp's tag b12723 (`pascal-p106-v5-cand-b12723`
`caf27fdae`) has to show, before `pascal-p106-v5` moves to it, that it runs each release model's coding-agent sessions
as well as the current engine. This folder is Ornith-1.5-122B Pascal N2P GGUF's run, a backward-compatibility check:
one coding-agent run of Ornith's v5 preset on the candidate, then one run of the same command on the control build,
back to back on one boot of the second rig at stock clocks.

**The verdict: the gate passes.** Both runs passed 12 of 12 tasks with no server error, and no measure is a loss
([class.tsv](class.tsv)). Ornith's agent sessions run on b12723 as on the current engine:
- **Prompts, like for like:** the 21 requests both runs read on the same prompt and cached prefix took 204.77 s on the
  candidate against 204.65 s on the control; their 12 first turns 111.21 s against 111.21 s
  ([same_prompts.md](same_prompts.md)).
- **Decoding, like for like:** a decode step at the two runs' shared mix of contexts took 54.59 ms against 54.39 ms
  (+0.4 %, negligible: the band is 0.54 ms) ([decode.md](decode.md)). The candidate's step is the longer one in each of
  the five context buckets, by 0.18 to 0.31 ms. On Flash-Next the same question was settled with repeated loads of both
  builds on the deep lane, negligible ([2026-11-30_r257_b12723_step](../2026-11-30_r257_b12723_step/README.md)).
- **Classed as gains, but not by the engine:**
  - generation 18.52 tok/s against 18.25: the control's run ran one task to its 12-minute cap (below) and generated
    15,905 of its 33,491 tokens at 8,000 tokens of context or more, where every token is slower, against the
    candidate's 3,525 of 22,717;
  - a task at equal work 1.96 minutes against 1.98: the difference, 0.02, clears the band (0.0198) by 0.0002, less
    than the table's rounding to two decimals, and it carries the session generation rate above;
  - prompt tokens read a task, 2,990 against 3,157: what the agent did, not the engine;
  - the longest first-token wait, 26.50 s against 26.95: the same request in both runs (Python `affine-cipher`'s first
    turn, 2,742 prompt tokens with nothing cached), whose prompt took 25.43 s against 25.91. It is one request; the
    other 20 same-prompt requests differ by at most 0.22 s either way.
- **Negligible:** prompt tok/s (101.1 against 100.3), the first token's median (6.09 against 6.55 s), p90 (9.69 against
  9.67 s) and on a task's first turn (8.08 against 8.05 s), the decode step; no reply was read again in either run.
- **Without the capped task** (both runs' other 11 tasks, [class_nocap.tsv](class_nocap.tsv)): every time measure is
  negligible: a task at equal work 1.92 minutes against 1.91, generation 18.51 against 18.57 tok/s, a decode step at the
  shared mix 54.12 against 53.79 ms (+0.6 %, band 0.54), prompts 102.2 against 101.9 tok/s. The prompt tokens read and
  the longest first-token wait stay gains, as above.

## The runs

| Run | Arm | Engine | `llama-server` md5 | tasks run (rig's local time) |
|---|---|---|---|---|
| 1 | **`o5new`** | the candidate `caf27fdae` (`pascal-p106-v5` `2d839da1d` with upstream b12723 merged), final build | `664f7fecc154b80a90f830ba5e76f378` | 19:04:39–19:31:39 |
| 2 | **`o5ref`** | the control `eee615cdb` (`pascal-p106-v5-cand-b12674`) | `2727faf28b5b34dfe42399a9d431da67` | 19:42:19–20:19:58 |

Both through [run/ornith_preset.sh](run/ornith_preset.sh): Ornith's v5 preset as it stands
([release/ornith-v5/settings.env](../../../release/ornith-v5/settings.env): the Q8_0 attention cache and pull request
9's three attention switches), the 12 bug-fix tasks of [bench/agent_check](../../../bench/agent_check/README.md) (Python
and JavaScript alternating, a 12-minute cap a task, a 50-minute budget a run) at 49,152 tokens on nine P106-090 cards.

| | **`o5new`** (candidate) | **`o5ref`** (control) |
|---|---|---|
| passed | 12/12 | 12/12 (hidden tests too, test files untouched) |
| server errors | none | none (the same warning lines, plus one cancelled request at the capped task's end) |
| minutes a task at equal work (`v3ka`'s work); without the capped task | 1.96; 1.92 | 1.98; 1.91 |
| minutes, all 12 tasks; a task's median; turns | 26.8; 1.63; 63 | 37.5; 1.85; 66 |
| generation tok/s, session; without the capped task | 18.52; 18.51 | 18.25; 18.57 |
| ms a decode step at the two runs' shared mix; without the capped task | 54.59; 54.12 | 54.39; 53.79 |
| prompt tok/s, session | 101.1 | 100.3 |
| the 21 same-prompt requests, prompt s; of them the 12 first turns | 204.77; 111.21 | 204.65; 111.21 |
| first token median; p90; a task's first turn median, s | 6.09; 9.69; 8.08 | 6.55; 9.67; 8.05 |
| longest first-token wait s (task, turn) | 26.50 (Python `affine-cipher`, 1) | 26.95 (the same) |
| prompt tokens read (a task) | 35,874 (2,990) | 37,888 (3,157) |
| tokens generated (a task) | 22,717 (1,893) | 33,491 (2,791) |
| reply tokens re-read | 0 | 0 |
| tool calls / failed / malformed | 63 / 2 / 0 | 66 / 1 / 0 |
| checkpoints restored; full re-processing; graph reallocations | 11; 0; 0 of 63 requests | 11; 0; 0 of 65 requests |
| card peak MiB, cards 0–8 | 5,784 5,756 5,730 5,756 5,408 5,516 5,678 5,706 5,156 | the same on every card |
| lowest MemAvailable MiB; swap MiB during the load | 1,174; 26 → 359 | 1,177; 38 → 352 |
| busy SM clock medians, cards 0–8, MHz (mean) | 1860 1885 1885 1873 1911 1898 1873 1898 1898 (1,886.8) | 1873 1885 1885 1873 1911 1898 1873 1898 1898 (1,888.2) |
| GPU Xid | 0 | 0 |
| server start to model loaded, s | 549.4 | 619.4 |

- **The capped task** ([capped.tsv](capped.tsv)): in the control's run JavaScript `variable-length-quantity` passed
  (its hidden tests too) but the agent kept working until the 12-minute cap, 9 turns and 11,792 generated tokens. It
  passed in the candidate's run in 2.9 minutes. The control's one cancelled request is that task's last, stopped by the
  cap.
- **The failed calls** are the agent's own, answered by the tools, and its next call went through: in the candidate's
  run an `edit` in Python `affine-cipher` whose old text did not match the file (as in every run of this preset) and a
  shell command in Python `pig-latin` that imported a module that does not exist; in the control's an `edit` in Python
  `scale-generator` whose old text did not match.
- **The report's gates** ([o5new_gonogo.md](o5new_gonogo.md), [o5ref_gonogo.md](o5ref_gonogo.md)): all GO except
  memory (NO-GO on the swap growth during the load, as for every Ornith run of this preset). In both runs every later
  turn found the previous prompt and reply in the cache (median cache hit from turn 2 97.2 % and 96.7 %).
- **The load time** differs with where each engine's tree is, not with the engine: the candidate's tree is on the rig's
  SSD, the control's on a slow USB stick, and the model file on the same stick for both.
- **Clocks:** both runs at stock (no offsets, the 75 W power limit); the busy SM clock medians are the same on eight
  cards and one 12.5 MHz step apart on card 0. No sample stayed above 80 W for 5 s ([cards.md](cards.md),
  [clocks.tsv](clocks.tsv)).
- **Beside C1102's runs of the same command** (context, not a class: another boot, the cards at their overclock
  profile): `o5kdpa` and `o5kdpb` on `eee615cdb` took 1.79 and 1.80 minutes a task at equal work, with 20.50 and 20.37
  tok/s generation and 107.5 and 106.9 tok/s prompts.

## Why the control is `eee615cdb`

`pascal-p106-v5` is `2d839da1d`, the candidate's merge base, but no rig holds a build of it made the way the candidate
was (that tarball is on the build machine only). `eee615cdb` is on the rig, is the engine C1102's runs of this preset
used, and rows 12c and 12d of the same gate took it as the control. `2d839da1d`'s seven merges on top of it change no
model graph and no kernel a release file runs with their switches unset (log flushing, a test seed, host profile
anchors, a test's tie rule, a test fault's factor, the 64-row tile behind `GGML_CUDA_MMQ_J64_I64`, an NVML probe at
start). The latest earlier runs of this preset on the same rig (C1102's) ran at the cards' overclock profile on another
boot, so this check ran its own control on the same boot.

## The class rule (fixed before the candidate's tasks ended)

[run/class.py](run/class.py): one run of each engine on the same rig and boot gives neither a spread of its own, so the
band per measure is the larger of the gap between C1102's two runs of this same started command on `eee615cdb`
(`o5kdpa`, `o5kdpb`: one rig, one boot) and 1 % of the control's value. A measure is a gain or a loss only where the
candidate differs from the control by more than the band, else negligible. Measures: minutes a task at equal work
(`v3ka`'s work), generation tok/s, ms a decode step at the two runs' shared mix of contexts, prompt tok/s, first token
median, p90 and on a task's first turn, prompt tokens read a task, reply tokens re-read a task, the longest first-token
wait. On C1102's own tables the rule classes `o5kdpb` against `o5kdpa` negligible on every measure.

**The gate passes** when the candidate passes all 12 tasks with no server error and no measure is a loss. The view
without the capped task (C912's and row 12d's second view) was added after the runs; the gate is the class over all
12 tasks.

## How it ran

- **The rig:** the second rig, nine P106-090, booted at 13:21, at stock: no clock offsets, the 75 W power limit, the
  clock kit's watchdog not running. Before and after each run: no load process, every card 0 MiB, 0 Xid. Nothing else
  ran on the rig between the candidate's start (18:55:27) and the control's end (20:20:13).
- **The engines:** the candidate's rig tarball `llama.cpp-20261125-caf27fdae-pascal-p106-v5-cand-b12723.tar.gz`
  (md5 `779a6b2473045c77a643a9871ffbc96f`, 1,630,376,772 B, the same at both ends of the copy), unpacked onto the rig's
  SSD; the control's tree was on the rig already. Each `llama-server` md5 was read before and after its run.
- **The started commands** (692 bytes each with the newline) are the launcher's dry lines byte for byte, and differ only
  in the engine's path; the control's is C1102's `o5kdpa` byte for byte (md5 `cbdbedbdb37819fa1414dd96f59258ef`). Both
  servers logged `switches: 11 set`, the preset's eleven:

  ```
  GGML_CUDA_KEEPALIVE=decode GGML_CUDA_KEEPALIVE_EAGER=1 LLAMA_SERVER_YIELD=2 LLAMA_SAMPLING_TOP_K_ROWS=1 GGML_CUDA_HOP_STAGED=1 GGML_CUDA_GRAPHS_FORCE=1 GGML_CUDA_MMID_GLU_UNFUSE=2 LLAMA_SERVER_TEXT_REUSE=1 GGML_CUDA_FATTN_TILE_PASCAL_MIN=1 GGML_CUDA_FATTN_DEC_PASCAL=4 GGML_CUDA_FATTN_TILE_PASCAL_KDP=1 <engine>/bin/llama-server -ngl 99 -fa on -c 49152 -np 1 -bs --ctx-checkpoints 4 --cache-ram 0 --jinja --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --metrics --no-webui --temp 0.6 -b 4096 -ub 512 -ts 6,6,6,6,5,5,5,5,6 -fit off --ctx-checkpoints-vram 4 --ctx-checkpoints-incall -ctk q8_0 -ctv q8_0
  ```

- **The commands**, from the repository root on the machine that drives the rig, the same for both runs but `NAME`
  and `BIN` (the rig's alias, client and paths are the caller's):

  ```bash
  RIG=<rig> CLIENT=local NAME=o5new BIN=<candidate's tree>/bin/llama-server \
    MODEL=<models>/Ornith-1.5-122B-N2P-N3P-valid1-headQ5_0.gguf RIG_LOGDIR=<rig folder> \
    CLIENT_DIR=<bench files> CLIENT_OUT=<results folder> OUT=<local folder> \
    bash docs/data/2026-11-30_c1118_ornith_agent_b12723/run/ornith_preset.sh
  # then the same with STEPS="report collect"; then the control with NAME=o5ref BIN=<control's tree>/bin/llama-server
  bash docs/data/2026-11-30_c1118_ornith_agent_b12723/run/tables.sh <tables folder> o5new o5ref
  ```

## Files

| File | What |
|---|---|
| [class.tsv](class.tsv), [class_nocap.tsv](class_nocap.tsv) | `run/class.py`: the candidate against the control per measure, C1102's gap, the band and the class; all 12 tasks, and without the capped task |
| [agent.tsv](agent.tsv), [agent_nocap.tsv](agent_nocap.tsv) | `bench/agent_check/agent_tables.py`: each run's measures and minutes at equal work (`v3ka`'s work), with and without the capped task |
| [work.md](work.md), [work.tsv](work.tsv), [work_nocap.md](work_nocap.md), [work_nocap.tsv](work_nocap.tsv) | `report.py work`: prompt tokens read, reply tokens read again, the longest first-token wait |
| [same_prompts.md](same_prompts.md) | the requests both runs read on the same prompt and cached prefix, prompt ms each |
| [decode.md](decode.md), [decode_nocap.md](decode_nocap.md) | generation by context bucket, and a decode step at the runs' shared mix |
| [capped.tsv](capped.tsv) | the tasks that ran to a cap |
| [host.tsv](host.tsv), [cards.md](cards.md), [clocks.tsv](clocks.tsv) | host memory and swap, each card's peak MiB, power and busy clocks over the tasks |
| [reallocs.tsv](reallocs.tsv), `o5new_requests_reallocs.tsv`, `o5ref_requests_reallocs.tsv` | graph reallocations and reused graphs by prompt size |
| `o5new_report_table.md`, `o5ref_report_table.md`, `*_compare.md`, `*_gonogo.md` | the harness's report of each run |
| `agent/o5new/`, `agent/o5ref/` | each run's per-request (`turns.csv`) and per-task (`attempts.csv`) rows |
| [run/ornith_preset.sh](run/ornith_preset.sh) | one run of Ornith's v5 preset on the engine `BIN` (arm `NAME`) |
| [run/class.py](run/class.py) | the class rule |
| [run/tables.sh](run/tables.sh) | this folder's tables from the runs' collected logs |

## Provenance and licence

Measured on the project's own rig on 2026-11-30 with the repository's own scripts and Miner Llama's v5 engine and its
b12723 candidate (MIT, like llama.cpp, with pull request 9's kernels under the same licence); the agent check's tasks
are [bench/agent_check](../../../bench/agent_check/README.md)'s (their task IDs are in `agent/<arm>/attempts.csv`); the
tables hold times, counts and task ids, no text. The tables and scripts here are under the repository's licence.
