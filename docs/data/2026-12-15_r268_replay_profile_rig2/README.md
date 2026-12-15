# Where the replay's step time went: Flash-Next's verify pass profiled with and without it (R268; Q1999; 2026-12-15)

What this measured: where the time of Qwen3.8-Flash-Next's four-token verify pass goes with upstream's replay rollback
(`LLAMA_RS_REPLAY=1`, llama.cpp #31669) and without it, kernel by kernel, on nine P106-090 cards. Without the switch,
Miner Llama rolls a rejected draft back from four snapshots of the recurrent state, one per verified token. With it,
the pass keeps one state and the inputs of its last tokens, and the next pass runs the kept tokens again first. The
November step map put a snapshot at 2.10 ms of a four-token pass
([R121](../2026-11-17_r121_flash_step_map/README.md)), so the replay was estimated at 4 to 6 ms shorter a step. On the
coding agent R267 measured 0.59 ms ([2026-12-15_r267_rs_replay_agent](../2026-12-15_r267_rs_replay_agent/README.md)).
This run finds where the rest went. Registry row Q1999 in [quants/experiments.md](../../../quants/experiments.md);
the switch is Q1852's.

Setup:
- the fork's branch `pascal-p106-v5-rs-replay` at `5a1238905`: C1119's three commits on the b12723 candidate, the
  switch off by default ([2026-12-15_c1119_rs_replay](../2026-12-15_c1119_rs_replay/README.md));
- Swift GSQ-RCO Q2_0 with its MTP draft, the v5 preset
  ([release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env)) unchanged, plus the switch and the
  profilers' own variables;
- the second rig at stock clocks (75 W, 1,911 MHz), one boot.

R121's method: one detached [deep-lane](../../../bench/deep_lane/README.md) run at depths 0 and 4,096 tokens. Each
request is the whole prompt at temperature 0 with 256 tokens out, then the same request again, then one request with
the preset's sampler. Thirteen loads, alternated by pairs:
- a warm-up;
- two loads of each arm with no profiler (`pre`, the preset; `rsr`, the preset with the replay);
- two loads of each arm with the host profile and the step trace (`hpre`, `hrsr`; S37's step split);
- two loads of each arm with the group profile (`gpre`, `grsr`; every launch group timed, R49's verify pass by part).

Each value is one load. Two values in a cell are the arm's two loads; "rsr − pre" is the difference of the arms' means.
**Class:** gain or loss when that difference passes the spread (the larger of the two arms' ranges), negligible
otherwise.

## Result

**The replay does cut the delta-net kernel by 3.13 ms a pass, but upstream's graph around it costs about as much.**
Upstream's graph handles the replay's conv history and kept inputs with generic gathers, copies and an unfused
convolution: 2.84 ms more GPU time a pass and 359 more launch groups. Their gaps cost est. 0.48 ms more. Net, the
verify pass's GPU time is 0.19 ms longer with the replay at depth 0 (host profile). The step without a profiler is
0.22 and 0.18 ms longer on the first two requests at depth 0 (a loss by the rule) and negligible on the other four.
Every load of every arm wrote the same token ids, with the same drafted and accepted counts.

### The step

The step without a profiler, ms (generation time over the reply's steps; [compare.md](compare.md) §2):

| Request | pre1, pre2 | rsr1, rsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---|
| depth 0, first | 103.39, 103.36 | 103.66, 103.53 | +0.22 | 0.13 | loss |
| depth 0, repeated | 98.70, 98.65 | 98.89, 98.82 | +0.18 | 0.07 | loss |
| depth 0, sampler | 101.55, 107.17 | 101.65, 101.37 | −2.84 | 5.62 | negligible |
| 4,096, first | 115.69, 126.96 | 116.60, 116.77 | −4.64 | 11.26 | negligible |
| 4,096, repeated | 107.68, 108.91 | 109.02, 109.50 | +0.97 | 1.23 | negligible |
| 4,096, sampler | 110.33, 121.21 | 110.71, 110.83 | −5.00 | 10.88 | negligible |

`pre2`'s sampler request at depth 0 and its first and sampler requests at 4,096 tokens ran 5.62, 11.27 and 10.88 ms a
step slower than `pre1`'s. Its replies and draft counts match the other loads and its start was checked quiet, so
these are one load's slow requests, not the arm.

The step split (host profile, the mean of each request's steps from step 3 on, ms; [compare.md](compare.md) §3),
depth 0, the repeated request:

| Part | hpre1, hpre2 | hrsr1, hrsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---|
| the step | 100.03, 100.08 | 100.09, 100.10 | +0.05 | 0.05 | negligible |
| verify pass: GPU time of the nine cards | 84.01, 84.02 | 84.06, 84.08 | +0.05 | 0.02 | loss |
| verify pass: the rest of its span | 3.53, 3.51 | 3.51, 3.52 | −0.00 | 0.02 | negligible |
| the draft's part | 12.49, 12.55 | 12.52, 12.51 | −0.01 | 0.06 | negligible |

The verify pass's GPU time is 0.19, 0.05, 0.18, 0.20, 0.11 and 0.27 ms longer with the replay on the six requests
(first, repeated and sampler at depth 0, then at 4,096): a loss on five, negligible on the repeated request at 4,096.
The draft's part and the host's part of the verify pass do not move beyond their spread, except a 0.59 ms shorter
draft's part on the first request at depth 0 and 0.01 ms more of the host's part on the repeated request at 4,096.

### The verify pass by kernel kind

A typical four-token verify pass, every card, ms (group profile; [compare.md](compare.md) §7, by
[run/pass_table.py](run/pass_table.py)'s groups), depth 0, the first request:

| Kind | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---|
| `GATED_DELTA_NET` (the recurrence, with the copies fused into it) | 8.89, 8.89 | 5.77, 5.76 | −3.13 | 0.01 | gain |
| the short convolution and its conv-state write | 0.75, 0.77 | 1.22, 1.23 | +0.47 | 0.01 | loss |
| upstream's q and k normalization | 0.00, 0.00 | 0.16, 0.17 | +0.17 | 0.01 | loss |
| the recurrent state's other rows (the snapshot pick, the PLE conv history) | 0.07, 0.07 | 0.01, 0.01 | −0.07 | 0.00 | gain |
| everything else | 73.51, 73.41 | 75.75, 75.71 | +2.27 | 0.09 | loss |
| **the pass** | **83.23, 83.14** | **82.91, 82.88** | **−0.29** | 0.08 | gain |
| launch groups | 2,385, 2,385 | 2,744, 2,744 | +359 | | |

"Everything else" holds the replay's gathers and concatenations ([compare.md](compare.md) §5, the mean of each arm's
two loads, launch groups a pass in parentheses):

| Launch group | pre | rsr | rsr − pre |
|---|---:|---:|---:|
| `GET_ROWS` | 0.099 (22) | 2.081 (203) | +1.983 |
| `CONCAT` | 0.140 (13) | 0.914 (49) | +0.774 |
| every other launch group in "everything else" | | | −0.48 |

The other launch groups do the same work in both arms. The largest of their moves: the `ssm_alpha` product −0.110, the
`ADD`s −0.108, the hop copy −0.103 and the `MUL` gate −0.060 ms. The other five requests give the same picture: the
`GATED_DELTA_NET` kind −3.13, −3.05, −3.00, −2.99 and −2.85 ms, everything else +2.28, +2.16, +2.25, +2.24 and +2.18,
the pass −0.25, −0.29, −0.22, −0.20 and −0.10 (repeated and sampler at depth 0, then first, repeated and sampler at
4,096).

The group profile sums launch-group times only. The host profile's GPU time also holds the gaps between launches.
The replay arm's group-profile pass is 0.29, 0.25, 0.29, 0.22, 0.20 and 0.10 ms shorter, but its host-profile verify
GPU time is 0.19, 0.05, 0.18, 0.20, 0.11 and 0.27 ms longer. Est.: the 359 more launch groups' gaps cost 0.48, 0.30,
0.47, 0.42, 0.31 and 0.37 ms a pass.

### What each arm runs in a delta-net layer

In launch order, card 0, one verify pass ([the graph code](https://github.com/Cinderella-Man/miner-llama/blob/5a1238905/src/models/delta-net-base.cpp)):

- **Snapshots (`pre`):** the `attn_qkv` product, then `GDN_CONV+CPY` (the fork's fused short convolution: it reads
  the conv history in place, applies SiLU and the q and k normalization, and writes the history back), the gate and beta operations, then `GATED_DELTA_NET+CPY` (the
  recurrence over the four tokens, a state copy written after each).
- **Replay (`rsr`):** two `GET_ROWS` (the cell's conv history, then the window after the kept tokens), the `attn_qkv`
  product, `CONCAT` (the window and the new tokens), `CPY` of the tail into the conv history, three `GET_ROWS` (the
  kept tokens' k, v, gates and betas), `CONT conv_input` (the window transposed), `SSM_CONV+SILU`, two
  `RMS_NORM+SCALE` (the q and k normalization), the gate and beta operations, then `GATED_DELTA_NET` with five copies
  fused in (the kept tokens run again, the state written once, the new tokens' inputs stored as pending).

That is twelve launch groups a layer against two, 360 more over the 36 layers. The PLE conv's history (two more),
the snapshot pick (two fewer) and one `SCALE` fewer make the 359. The
ssm state is read in place in both arms (C1119 allowed the fork's in-place read for the replay). The fork's
`GDN_CONV` (Q438) and its in-place reads are not used for the conv history and the pending inputs.

### The snapshot's cost and the replay's cost

The `GATED_DELTA_NET` kind by the kept tokens a pass replays (the step trace's count from the step before: 1 plus the
accepted drafts; [compare.md](compare.md) §6), ms a pass, depth 0, the first request, both loads of each arm:

| Replayed tokens | steps | pre | rsr |
|---:|---:|---:|---:|
| 1 | 76 | 8.88 | 5.40 |
| 2 | 46 | 8.89 | 5.62 |
| 3 | 22 | 8.89 | 5.95 |
| 4 | 66 | 8.90 | 6.23 |

Least-squares lines over each load's steps, ms a replayed token: `pre` 0.008 and 0.006 (flat, as it should be), `rsr`
0.281 and 0.283, with 5.10 and 5.09 ms at no kept tokens (est.: below the data, which starts at one). On the other
requests: 0.287 and 0.284, 0.284 and 0.283, 0.299 and 0.302, 0.287 and 0.286 (the first request at 4,096 tokens:
its group and host traces cut into different step counts, so it has no line). The mean kept tokens a pass: 2.37, 2.39,
2.68, 2.87, 2.88 and 3.37 on the six requests.

- **The snapshot copies:** est. 3.79 ms a pass (8.89 against the replay's 5.10 at no kept tokens). The snapshot arm
  writes four states a pass and the replay arm one, so est. 1.26 ms a state copy over the 36 layers (113 MiB).
- **The replay:** 0.28 ms a kept token (the delta-net update of a token without its output), so 0.67 ms at the mean
  2.37 kept tokens of the first request at depth 0.
- **Why the estimate was 4 to 6 ms:** R121's 2.10 ms a snapshot was the growth from four to five tokens, which holds a
  fifth token's whole recurrence besides its copy. Measured here, the kernel's saving is 3.13 ms a pass (est. 3.79 −
  0.67), and upstream's graph around it gives back 2.84 ms on the GPU and est. 0.48 ms in launch gaps.

### What it decides

- **The replay belongs in the fork's own kernels.** The conv history, its window after the kept tokens and the tail
  write fit the fork's fused `GDN_CONV` (one launch, the history read in place). The kept tokens' k, v, gates and betas
  can be read in place by `GATED_DELTA_NET`, as the state already is. Then the pass keeps the kernel's −3.13 ms and
  drops the +2.84 ms and the 359 launches. Est. −3.1 ms a verify pass, about 3 % of the 103.39 ms step of the first
  request at depth 0 (Q2001).
- **Recorded-input state for long chains (Q686) is worth code after that.** A kept token replays for 0.28 ms where a
  state copy costs est. 1.26 ms, so at 16 to 32 drafted tokens the replay is the only form that fits and the cheaper
  one. It builds on Q2001's kernels; on its own it would pay the same generic-graph cost.

## Files

| File | What it holds |
|---|---|
| [compare.md](compare.md), [compare.tsv](compare.tsv) | the comparison: replies, the step, the step split, the verify pass by part, the launch groups that differ, by replayed tokens, by kernel kind; the TSV holds every value |
| [table.md](table.md), [classes.tsv](classes.tsv) | the deep lane's own table (every arm against `gpre1`; the classes there are against the profiled control, so read [compare.md](compare.md) for the arms) |
| [requests.csv](requests.csv), [loads.tsv](loads.tsv) | every request (tokens, times, md5s of the text and token ids, draft counts) and every load (its server line, start, load time) |
| [build.txt](build.txt) | the server's version line |
| [split/](split/) | S37's step split per host-profile load (`<load>.tsv`, every request) and per request (`<load>-<request>.md`) |
| [verify/](verify/) | R49's verify pass per group-profile load and request: `accounting.tsv`, `labels.tsv`, `parts.tsv`, `by_op.tsv`, `per_card.tsv`, `passes.tsv`, `report.md` |
| [passes/](passes/) | every main pass by kernel kind, per group-profile load and request (pass_table.py) |
| [traces/](traces/) | the host profiles (`hp-*.csv.gz`) and step traces (`st-*.jsonl.gz`), the inputs of §3 and §6 |
| [run/](run/) | `r268.sh` (the run), `tables.sh` (the tables), `pass_table.py`, `compare.py` |

The group profiles (89,424,900, 89,422,459, 100,953,898 and 100,952,793 bytes) are not published. Their md5s: `gp-gpre1.csv`
`25f1aaab249d7f14379af762638e2338`, `gp-gpre2.csv` `6131ee217ba7505f06b924c4cd81018e`, `gp-grsr1.csv`
`ced176b5cb725a81a9cb4926a5cb4c39`, `gp-grsr2.csv` `bd003e8d9117c3268c1aedb25de887bd`.

## Commands

```bash
# from the repository root (v5 at cfb0f52f) on a machine that runs only ssh and tar; the rig's paths in the environment
RIG=<rig alias> WORK=<run folder on the rig> BIN=<C1119's build on the rig>/bin/llama-server \
  MODEL=<models>/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  MODEL_DRAFT=<models>/mtp-Qwen3.8-Flash-Next-draft.gguf \
  TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz> STEP=start \
  bash docs/data/2026-12-15_r268_replay_profile_rig2/run/r268.sh
RIG=<rig alias> WORK=<same> STEP=wait bash docs/data/2026-12-15_r268_replay_profile_rig2/run/r268.sh   # 1 h 21 min
RIG=<rig alias> WORK=<same> OUT=<folder> STEP=collect bash docs/data/2026-12-15_r268_replay_profile_rig2/run/r268.sh

# the tables, on any machine with Python 3 (about 9 minutes): S this repository, OUT the run's results, RES the tables
S=$PWD OUT=<folder> RES=<tables> bash docs/data/2026-12-15_r268_replay_profile_rig2/run/tables.sh
```

`tables.sh` reads the group profiles, so a rerun from this folder alone can rebuild §2, §3 and §6's host columns:
unpack `traces/` into `OUT` beside `requests.csv`.

The run's rig was checked quiet before every load. It ran 12:28 to 13:49, and the rig was left with no llama process,
0 MiB on every card and stock clocks.

## Provenance and licence

Code: Miner Llama (MIT, like llama.cpp), branch `pascal-p106-v5-rs-replay` `5a1238905`. Model: Swift-1.5 GSQ-RCO
Qwen3.8-Flash-Next Q2_0 ([ukisai](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), Swift Open
License 1.0 and qwen-community-1.0) with its MTP draft file. The prompts are the deep lane's recorded agent text
([bench/deep_lane](../../../bench/deep_lane/README.md)), the same file as R121's. The tables hold times, counts, kernel
labels and md5s, no text. Measured on a Manli M-P106L9-N6G (nine P106-090).
