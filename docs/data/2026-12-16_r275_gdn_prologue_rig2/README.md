# Upstream's fused delta-net prologue against the fork's gates block on Flash-Next, nine P106 cards (R275; Q2016; 2026-12-16)

What this measured: whether upstream llama.cpp b13338's fused delta-net prologue (#33868, #34076) runs on
Qwen3.8-Flash-Next's v5 preset on nine P106-090 cards, and whether it is faster than the fork's own way of running
the same nodes.
- **Upstream's prologue:** each delta-net layer runs the RMS norms and scale of q and k, beta's sigmoid and the gate
  (softplus of alpha plus `dt`, times `a`) inside the delta-net kernel. Graph optimization first gathers those nine
  nodes in front of the delta-net node so that they can be fused. Upstream turns it on by default; the
  upstream-b13338 candidate of Miner Llama keeps it off unless `GGML_CUDA_GDN_PROLOGUE=1`
  ([2026-12-16_c1251_b13338](../2026-12-16_c1251_b13338/README.md)).
- **The fork's way:** the v5 preset runs each layer's beta and alpha products with their gates in one launch
  (`GGML_CUDA_GDN_AB=1`) and the state update on the fork's floor kernel (`GGML_CUDA_GDN_FLOOR=1`;
  [R266](../2026-12-15_r266_gdn_floor_rig2/README.md)).

Registry row Q2016 in [quants/experiments.md](../../../quants/experiments.md); the switch is in
[docs/switches.md](../../switches.md).

Setup:
- the fork's candidate branch `pascal-p106-v5-b13338` at `9db04e32e`, which `pascal-p106-v5` now is, every load on
  this one build (the same tree as [R271](../2026-12-16_r271_kv_rows_rig2/README.md) and
  [R273](../2026-12-16_r273_fast_host_input_rig2/README.md));
- Swift GSQ-RCO Q2_0 with its MTP draft, the v5 preset
  ([release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env)) with each arm's words added
  after its own, so the later value of a name wins;
- the second rig at stock clocks (75 W, 1,911 MHz), 4 GB of host RAM as sold, one boot for every load.

## Where the prologue can run

The prologue fires only when all of these hold (the candidate's code, linked under Commands):

1. **The q and k norms are nodes of the graph.** By default the fork's fused convolution (C20, `LLAMA_GDN_FUSE`, on
   unless set to 0) L2-normalizes q and k inside its own op, so there are no RMS_NORM and SCALE nodes to fuse. The
   model builds them only with `LLAMA_GDN_FUSE=0` or with upstream's replay rollback (`LLAMA_RS_REPLAY=1`), which
   turns the fused convolution off.
2. **The gates come after the norms in the graph.** The gathering looks for its nine nodes in the order q norm,
   k norm, gates, sigmoid. With `GGML_CUDA_GDN_AB=1` the model builds the beta and gate nodes before the q/k norms, so
   that the gates block finds its products and gates side by side. The search fails, nothing is moved, and the gates
   block runs as before.
3. **The delta-net keeps one state, or replays.** With the MTP draft on, the target's delta-net keeps
   `n_rs_seq + 1` = 4 state snapshots for rollback (`-lv 4` shows `n_rs_seq = 3` for the target in every draft-on load).
   The prologue's support check refuses more than one snapshot, but takes upstream's replay form.
4. **The update then runs on upstream's delta-net kernel.** The fork's floor kernel does not take a prologue, so
   with it the update leaves the floor kernel.

**On the v5 preset none of 1 to 3 holds, so the prologue never runs.** Turning the gates block off (`pro0`) is not
enough. It runs only with the gates block off and the norms as nodes:
- replay and `GGML_CUDA_GDN_AB=0` with the draft on (4-token verify passes);
- `LLAMA_GDN_FUSE=0` and `GGML_CUDA_GDN_AB=0` with the draft off (one-token passes).

The first lane showed conditions 1 and 2 on the rig: `grpro` (replay, gates block on) and `dnfpro` (fused
convolution off, gates block on) ran no prologue. A second lane then ran the two configurations above.

## Result

**Upstream's prologue never runs on Flash-Next's v5 preset, and where it can run it is slower than the fork's
path.**

- **On the preset, `GGML_CUDA_GDN_PROLOGUE=1` changes nothing.** It gives the same launch groups and kernels (2,187 a
  4-token step), the same greedy token ids and draft counts, and the same MiB on every card. Upstream's default (on)
  would not block landing the candidate.
- **With the gates block off as well (`pro0`), the prologue still does not run:** only the gates block is lost. Its
  one launch becomes six, 180 more launch groups a step. The profiled GPU time a step is 99,926.46 µs against the
  preset's 98,151.86 and 98,225.30 (est. +369.88 µs without the profiler's own cost).
- **Where it runs, the 4-token verify step is slower than the fork's path under the same replay.**
  - The prologue's launch and the two products it leaves on their own take 8,013.10 and 8,020.24 µs a step.
  - The fork's gates block, q/k norms and floor update take 6,390.28 and 6,399.61 µs a step (+1,621.73 µs, 25 %).
  - The whole step's GPU time is 97,983.12 and 97,992.06 µs against 96,159.79 and 96,267.99: +1,773.70 µs, +1.84 %
    (est. +2,047.30 without the profiler's cost). That is beyond the replay's spread of 108.20 µs: **a loss**.
  - In `grpro0` a layer's prologue launch takes 194.54 µs and the two products it leaves 28.04, 222.59 in all. In
    `grp` the fork's floor update, q/k norms and gates block (products included) take 129.53, 20.44 and 27.54 µs,
    177.51 in all: the prologue's update runs on upstream's kernel, not the floor kernel.
- **At one token, where it runs, it is slower than the preset.** The step is 66,463.69 µs of GPU time against 65,752.39
  (est. +164.10 µs), one load each. It beats the same graph with the fused convolution off (67,001.79), but not the
  fused convolution, which already holds the q/k norms.
- **Replies and memory:** every arm wrote the preset's greedy token ids, with the draft on (`0d1121be…`, 269 drafted,
  164 accepted) and with it off (`30870817…`). The prologue never changed a card's MiB against its control.

**Verdict:**
- **The switch on the preset: negligible.** The same kernels run, so nothing it touches runs, and the replies and
  memory are the same.
- **The prologue where it runs: a loss** of 1.84 % of a 4-token step's GPU time against the fork's gates block and
  floor kernel. It is quality-neutral (the same token ids).
- **No coding-agent check ran,** since no prologue arm gained.
- **`GGML_CUDA_GDN_PROLOGUE` stays off in the candidate and out of the preset.** Upstream's default (on) does not
  block landing: on the v5 preset it is inert.

**Seen on the way: the replay rollback with this preset.** With the floor kernel and the gates block now in the
preset, upstream's replay (`grp`, `grp2`: the preset plus `LLAMA_RS_REPLAY=1`) took 96,159.79 and 96,267.99 µs of
GPU time a 4-token step against the preset's 98,151.86 and 98,225.30.
- That is −1,974.69 µs (est. −3,327.49 without the profiler's cost), beyond both spreads.
- The update writes one state instead of four snapshots: 129.53 µs a launch against 241.61.
- It replies the same and holds 10 to 46 MiB less a card.
- R267's coding-agent check of the replay ([2026-12-15_r267_rs_replay_agent](../2026-12-15_r267_rs_replay_agent/README.md),
  negligible) ran before the floor kernel and the gates block were in the preset.
- The replay in the v5 preset is a new row: [Q2029](../../../quants/experiments.md) (R280).

## 1. Replies and memory

Five deep-lane loads with `-lv 4`, no warm-up, each answering depth 0 twice, 256 tokens at temperature 0
([load/](load/), [run/r275_load.sh](run/r275_load.sh)), 16:48 to 17:09:

| Arm | Words added to the preset |
|---|---|
| `ref` | none |
| `pro` | `GGML_CUDA_GDN_PROLOGUE=1` |
| `pro0` | `GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1` |
| `rp` | `LLAMA_RS_REPLAY=1` |
| `rpro` | `LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_PROLOGUE=1` |

- **Replies:** the same greedy token ids on both requests in all five loads (`0d1121be…`, the preset's depth-0 reply in
  R271 and R273), 269 drafted and 164 accepted tokens, 2.783 tokens a step.
- **What the servers read** ([load/decision_lines.txt](load/decision_lines.txt)): every server's switches line lists the
  words its arm added; the target's context has `n_rs_seq = 3` and the draft's 0; `rs_replay = true` only in `rp` and
  `rpro`.
- **Cards:** `pro` and `pro0` held the preset's MiB on every card, after the load (5,083, 5,311, 5,019, 5,327, 4,283,
  5,035, 4,597, 5,047 and 5,933) and at the peak (5,194, 5,420, 5,130, 5,436, 4,392, 5,146, 4,702, 5,158 and 6,042).
  `rpro` held `rp`'s on every card (after the load 5,037, 5,275, 4,973, 5,291, 4,247, 4,989, 4,571, 5,001 and 5,923;
  peak 5,152, 5,386, 5,088, 5,402, 4,356, 5,104, 4,678, 5,116 and 6,032), the replay's own 10 to 46 MiB less a card
  ([load/mem_cards.tsv](load/mem_cards.tsv)).
- **Host:** lowest MemAvailable 299 (`ref`), 288 (`pro`), 293 (`pro0`), 293 (`rp`) and 284 MiB (`rpro`), at most
  21 MiB of swap in use; the RAM watchdog stopped nothing ([load/host_mem.tsv](load/host_mem.tsv)).
- **Step, unprofiled, ms:** `ref` 103.97 and 96.67 on the two requests, `pro` 104.95 and 96.66, `pro0` 102.51 and 97.02,
  `rp` 99.99 and 94.87, `rpro` 99.11 and 93.59 ([load/steps.md](load/steps.md)). With one load an arm these have no
  class (the class column in `steps.md` uses a spread of 0); the first request of a fresh load varies by up to
  9.65 ms between loads of one arm (R271). `rpro` runs `rp`'s graph (the profile below), so their difference is
  load-to-load variation.

## 2. The profile of the step

The deep lane with every launch group timed (`GGML_CUDA_PROFILE_MODE=group`, `PAUSE=4`), depth 0, 256 tokens at
temperature 0 twice a load ([run/r275_lane.sh](run/r275_lane.sh)), one load an arm:
- **Lane a, 17:10 to 17:55** ([lane/](lane/)): `gref1`, `gpro`, `gpro0`, `grp`, `grpro`, `gref2` with the draft on
  (verify passes of 4 tokens), then `dref1`, `dpro`, `dnf`, `dnfpro` with it off (one-token passes).
- **Lane b, 17:57 to 18:15** ([lane_b/](lane_b/)): `grpro0`, `grp2`, `grpro02` with the draft on, `dnfpro0` with it off.

Arms: `g*` and `d*` add the profiler and the words below. `gref2`, `grp2` and `grpro02` repeat `gref1`, `grp` and
`grpro0` for a spread.

| Arm | Words | Draft |
|---|---|---|
| `gref1`, `gref2`, `dref1` | none | on, on, off |
| `gpro`, `dpro` | `GGML_CUDA_GDN_PROLOGUE=1` | on, off |
| `gpro0` | `GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1` | on |
| `grp`, `grp2` | `LLAMA_RS_REPLAY=1` | on |
| `grpro` | `LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_PROLOGUE=1` | on |
| `grpro0`, `grpro02` | `LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1` | on |
| `dnf` | `LLAMA_GDN_FUSE=0` | off |
| `dnfpro` | `LLAMA_GDN_FUSE=0 GGML_CUDA_GDN_PROLOGUE=1` | off |
| `dnfpro0` | `LLAMA_GDN_FUSE=0 GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1` | off |

R266's [gdn_profile.py](../2026-12-15_r266_gdn_floor_rig2/run/gdn_profile.py) finds the target's pass on each card,
averages its launch groups and sums the nine cards. A step is one such pass on every card, and its figure is GPU
microseconds. The profiler adds about 7.6 µs to every launch group (C140), so the "est." figures take that off for
each group an arm adds or removes. [run/changed_sigs.py](run/changed_sigs.py) lists the launch groups whose count
changes between arms, by their ops and first node or weight names. Upstream's prologue is the group
`RMS_NORM+SCALE+RMS_NORM+SCALE+ADD+SOFTPLUS+MUL+SIGMOID+GATED_DELTA_NET+…`, and the fork's gates block is
`MUL_MAT+SIGMOID+MUL_MAT+ADD+SOFTPLUS+MUL ssm_beta ssm_alpha`.

### Four-token verify passes

The delta-net's launch groups a step, µs (36 launches each, one a recurrent layer, unless noted), and the whole
step ([lane/changed_sigs_verify4.tsv](lane/changed_sigs_verify4.tsv),
[lane_b/changed_sigs_prologue4.tsv](lane_b/changed_sigs_prologue4.tsv), [lane/steps_verify4.tsv](lane/steps_verify4.tsv),
[lane_b/steps_prologue4.tsv](lane_b/steps_prologue4.tsv)):

| Load | Gates | q/k norms | Update | Convolution | Prologue's launch | Launch groups a step | GPU µs a step |
|---|---|---|---:|---|---:|---:|---:|
| `gref1` | block 801.21 | in the convolution | 8,697.82 | 1,067.29 (fused) | — | 2,187 | 98,151.86 |
| `gref2` | block 801.47 | in the convolution | 8,718.47 | 1,061.41 (fused) | — | 2,187 | 98,225.30 |
| `gpro` | block 803.26 | in the convolution | 8,709.78 | 1,058.33 (fused) | — | 2,187 | 98,274.25 |
| `gpro0` | 2,524.99 in 216 launches | in the convolution | 8,704.73 | 1,036.21 (fused) | — | 2,367 | 99,926.46 |
| `grp` | block 991.60 | 735.73 in 72 | 4,662.95 | 922.33 | — | 2,365 | 96,159.79 |
| `grp2` | block 990.74 | 733.70 in 72 | 4,675.17 | 911.84 | — | 2,365 | 96,267.99 |
| `grpro` | block 1,007.27 | 741.74 in 72 | 4,673.86 | 923.78 | — | 2,365 | 96,162.39 |
| `grpro0` | products 1,009.61 in 72 | in the prologue | in the prologue | 858.74 | 7,003.49 | 2,329 | 97,983.12 |
| `grpro02` | products 1,016.59 in 72 | in the prologue | in the prologue | 863.51 | 7,003.65 | 2,329 | 97,992.06 |

- **The prologue runs only in `grpro0` and `grpro02`.** In `gpro`, `gpro0` and `grpro` the launch groups are those of
  the same configuration without the switch.
- **`gpro` is the preset's graph:** 98,274.25 µs against 98,151.86 and 98,225.30. The difference from their mean
  (+85.67 µs) is a little more than the 73.44 µs between the preset's two loads, which the deep lane's rule would call
  a loss. With the same kernels in the same order it is a third load's variation, not the switch: two loads give too
  narrow a band for a 0.09 % difference. The update takes 241.94 µs a launch against 241.61 and 242.18.
- **`gpro0` loses only the gates block:**
  - The gates' six launches a layer (the two products, the sigmoid, the add of `dt`, the softplus, the multiply by
    `a`) take 2,524.99 µs a step, against the block's 801.21 and 801.47: 2,126.19 in the five kinds only these
    nodes have, and 398.80 in 36 more `ADD` launches.
  - The step is +1,737.88 µs on the preset's mean (est. +369.88).
  - R266 measured the block's saving as est. 446.52 µs a step.
- **The prologue against the fork's path, both with the replay (`grpro0`, `grpro02` against `grp`, `grp2`):**
  - The delta-net's norms, gates and update take 8,013.10 and 8,020.24 µs against 6,390.28 and 6,399.61: 222.69 µs a
    layer against 177.64.
  - The whole step: 97,983.12 and 97,992.06 against 96,159.79 and 96,267.99, +1,773.70 µs (+1.84 %; spread 108.20
    and 8.94), est. +2,047.30. **A loss.**
  - In the prologue's launch (194.54 µs a layer) the update runs on upstream's kernel. The fork's floor kernel takes
    129.53 µs for it, and the norms and the gates block add 20.44 and 27.54 µs a layer.
- **The replay itself (`grp`, `grp2` against `gref1`, `gref2`):**
  - The update takes 4,662.95 and 4,675.17 µs against 8,697.82 and 8,718.47: it writes one state, not four
    snapshots.
  - The replay's graph adds 178 launch groups: the unfused convolution, the q/k norms, and the gathers of the kept
    tokens (`GET_ROWS`, 1,835.11 and 1,844.95 µs against 270.85 and 284.14).
  - The whole step is −1,974.69 µs (est. −3,327.49), beyond both spreads (108.20 and 73.44).
  - Upstream's whole path (`grpro0`) gives back most of that: −200.99 µs (est. −1,280.19) against the preset.
- **Profiled wall step:** with the profiler each step takes about 125 ms (97 ms without), mostly the profiler's own
  synchronization, so the GPU time is the measure here. The second request's step was 125.50 and 126.23 ms in
  `grpro0` and `grpro02` against 125.93 and 124.42 in `grp` and `grp2`, and 124.91 and 125.38 in `gref1` and `gref2`
  ([lane/steps.md](lane/steps.md), [lane_b/steps.md](lane_b/steps.md)).

### One-token passes (the draft off)

One load an arm. `dref1` and `dpro` ran the same launch groups, and their GPU times (65,752.39 and 65,672.18 µs)
differ by 80.21 µs: the nearest to a spread here ([lane/changed_sigs_one.tsv](lane/changed_sigs_one.tsv),
[lane_b/changed_sigs_prologue1.tsv](lane_b/changed_sigs_prologue1.tsv)).

| Load | Gates | q/k norms | Update | Convolution | Prologue's launch | Launch groups a step | GPU µs a step |
|---|---|---|---:|---|---:|---:|---:|
| `dref1` | block 745.99 | in the convolution | 3,225.22 | 737.65 (fused) | — | 2,177 | 65,752.39 |
| `dpro` | block (the same groups) | in the convolution | 3,224.34 | 708.08 (fused) | — | 2,177 | 65,672.18 |
| `dnf` | block 828.84 | 696.26 in 72 | 3,253.66 | 763.83 | — | 2,285 | 67,001.79 |
| `dnfpro` | block (the same groups as `dnf`) | 701.30 in 72 | 3,244.88 | 816.91 | — | 2,285 | 66,958.30 |
| `dnfpro0` | products 945.15 in 72 | in the prologue | in the prologue | 808.64 | 3,261.08 | 2,249 | 66,463.69 |

- **The prologue runs only in `dnfpro0`.** It takes 90.59 µs a launch; with the two products it leaves on their own,
  the norms, gates and update take 4,206.23 µs.
- **Against `dnf`, the prologue is shorter.** `dnf` has the same unfused convolution with the fork's gates block and
  separate norms, which take 4,778.76 µs. The step is −538.10 µs (est. −264.50).
- **Against the preset it is longer.** The preset's update and gates block take 3,971.21 µs, with the norms inside the
  fused convolution. The step is +711.30 µs (est. +164.10).
- **`LLAMA_GDN_FUSE=0` also changes the output gate's norm,** which the fused convolution's graph order lets run as
  one launch (`RMS_NORM+MUL+SIGMOID+MUL`, 416.90 µs in `dref1`). That is part of `dnf`'s and `dnfpro0`'s difference
  from the preset, not of the prologue's.

### Replies and memory in the lanes

- **Replies:** all eight draft-on loads wrote `0d1121be…` with 269 drafted and 164 accepted, and all five draft-off
  loads wrote `30870817…`, on both requests ([lane/steps.md](lane/steps.md), [lane_b/steps.md](lane_b/steps.md)).
- **Cards** ([lane/mem_cards.tsv](lane/mem_cards.tsv), [lane_b/mem_cards.tsv](lane_b/mem_cards.tsv)):
  - `gpro` and `gpro0` held `gref1`'s and `gref2`'s MiB on every card, after the load and at the peak (card 8 at
    6,040).
  - `grpro`, `grpro0` and `grpro02` held `grp`'s and `grp2`'s (card 8 at 6,032).
  - The draft-off loads held the same after the load, within 2 MiB on card 6. Their peaks differ by at most 2 MiB a
    card between `dref1` and `dpro` and 4 MiB between `dnf` and `dnfpro` (the same graphs), and `dnfpro0`'s by at
    most 6 MiB from `dnf`'s.
- **Host:** lowest MemAvailable 254, 285, 286, 273, 264 and 286 MiB in lane a's draft-on loads (in the order above)
  and 668, 665, 655 and 661 in its draft-off loads; 234, 268 and 255 in lane b's draft-on loads and 674 in `dnfpro0`;
  at most 40 MiB of swap in use. The RAM watchdog stopped nothing ([lane/host_mem.tsv](lane/host_mem.tsv),
  [lane_b/host_mem.tsv](lane_b/host_mem.tsv)).

## Files

| File | What |
|---|---|
| [load/steps.md](load/steps.md), [load/steps.tsv](load/steps.tsv) | step 1: the step per request, tokens a step, drafted and accepted counts, the token ids' md5s (R271's `lane_steps.py`) |
| [load/decision_lines.txt](load/decision_lines.txt) | step 1: per load, the delta-net switches as the server read them, each context's `n_rs_seq` and `rs_replay`, the fused-op probe's lines |
| [load/mem_cards.tsv](load/mem_cards.tsv), `load/mem_diff_*.tsv` | step 1: each card's MiB after each load and at its peak, each arm against its control (R269's `lane_mem.py`) |
| [load/host_mem.tsv](load/host_mem.tsv) | step 1: the lowest MemAvailable and the most swap in use per load |
| `load/lane_*` | step 1: the deep lane's own table, classes, loads and requests |
| [lane/steps_verify4.tsv](lane/steps_verify4.tsv), [lane/steps_one.tsv](lane/steps_one.tsv), [lane_b/steps_prologue4.tsv](lane_b/steps_prologue4.tsv), [lane_b/steps_prologue1.tsv](lane_b/steps_prologue1.tsv) | per profiled load: launch groups and GPU µs a step, the update's groups, µs a step and a launch |
| `lane/gdn_*.tsv`, `lane_b/gdn_*.tsv` (and `.console`) | per arm against the set's first load: the update's difference, the replaced and new launch groups, all groups and µs less, the same without the profiler's cost (est.) |
| `lane/changed_sigs_*.tsv`, `lane_b/changed_sigs_*.tsv` | the launch groups whose count changes between the arms of a set, and the delta-net's own |
| `lane/sigs_*.tsv`, `lane/graphs_*.tsv`, `lane_b/sigs_*.tsv`, `lane_b/graphs_*.tsv` | every launch group's count and µs a step per load; each card's evaluation kinds (`gdn_profile.py`) |
| [lane/steps.md](lane/steps.md), [lane_b/steps.md](lane_b/steps.md), `lane*/steps.tsv` | the profiled loads' wall step, tokens a step, counts and token ids |
| `lane*/mem_cards.tsv`, `lane*/mem_diff_*.tsv`, `lane*/host_mem.tsv`, `lane*/decision_lines.txt`, `lane*/lane_*` | the lanes' memory, host, switches read and the deep lane's own tables |
| [run/r275_load.sh](run/r275_load.sh) | step 1, the five reply loads |
| [run/r275_lane.sh](run/r275_lane.sh) | step 2, the profiled lanes (`LANE=a`, `LANE=b`) |
| [run/tables.sh](run/tables.sh), [run/changed_sigs.py](run/changed_sigs.py) | the tables of both steps |

## Commands

The engine is the rig tarball of `pascal-p106-v5-b13338` at `9db04e32e` (built with
`TESTS=1 scripts/build_llamacpp_docker.sh fork/pascal-p106-v5-b13338`), unpacked in the rig's builds folder.

```bash
# from the repository root on a machine that runs only ssh and tar; the rig's paths in the environment
export RIG=<rig alias> BIN=<the candidate's build on the rig>/bin/llama-server \
  MODEL=<models>/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  MODEL_DRAFT=<models>/mtp-Qwen3.8-Flash-Next-draft.gguf \
  TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz>
D=docs/data/2026-12-16_r275_gdn_prologue_rig2
# step 1, the reply loads
WORK=<run folder a> STEP=dry bash $D/run/r275_load.sh
WORK=<run folder a> STEP=start bash $D/run/r275_load.sh            # 16:48:04 to 17:09:11
WORK=<run folder a> STEP=wait bash $D/run/r275_load.sh
WORK=<run folder a> OUT=<load> STEP=collect bash $D/run/r275_load.sh
WORK=<run folder a> bash $D/run/tables.sh load <a copy of load> $D/load
# step 2, lane a, then lane b on the same boot
WORK=<run folder l> STEP=dry bash $D/run/r275_lane.sh
WORK=<run folder l> STEP=start bash $D/run/r275_lane.sh            # 17:10:20 to 17:55:36
WORK=<run folder l> STEP=wait bash $D/run/r275_lane.sh
WORK=<run folder l> OUT=<lane> STEP=collect bash $D/run/r275_lane.sh
WORK=<run folder l> bash $D/run/tables.sh lane <a copy of lane> $D/lane
LANE=b WORK=<run folder m> STEP=dry bash $D/run/r275_lane.sh
LANE=b WORK=<run folder m> STEP=start bash $D/run/r275_lane.sh     # 17:57:42 to 18:15:51
LANE=b WORK=<run folder m> STEP=wait bash $D/run/r275_lane.sh
LANE=b WORK=<run folder m> OUT=<lane_b> STEP=collect bash $D/run/r275_lane.sh
WORK=<run folder m> REF=<a copy of lane> bash $D/run/tables.sh laneb <a copy of lane_b> $D/lane_b
```

The candidate's code, at [`9db04e32e`](https://github.com/Cinderella-Man/miner-llama/tree/9db04e32e):
- [ggml/src/ggml-cuda/fusion.cu](https://github.com/Cinderella-Man/miner-llama/blob/9db04e32e/ggml/src/ggml-cuda/fusion.cu):
  - `ggml_cuda_try_fuse_gdn_prologue`: the switch, the node pattern, F32, rows of 128, 16-byte alignment, the fused
    stores and the support check.
  - `ggml_cuda_gather_gdn_prologue` (called from `ggml_cuda_fusion_add_alloc_deps`): the gathering, which looks for
    the q norm and scale, the k norm and scale, the gate's add, softplus, multiply and reshape and beta's sigmoid in
    that order, each after the one before, within 128 nodes of the delta-net.
  - `ggml_cuda_try_fuse`: the prologue is tried at an RMS_NORM node, before the gates block (`ggml_cuda_gdn_ab_run`).
- [ggml/src/ggml-cuda/gated_delta_net.cu](https://github.com/Cinderella-Man/miner-llama/blob/9db04e32e/ggml/src/ggml-cuda/gated_delta_net.cu):
  - `ggml_cuda_gated_delta_net_prologue_supported`: one snapshot at most, or the replay with its fused stores.
  - The floor kernel is taken only without a prologue.
- [src/models/qwen4exp.cpp](https://github.com/Cinderella-Man/miner-llama/blob/9db04e32e/src/models/qwen4exp.cpp):
  - `qwen4exp_gdn_fuse_enabled` (`LLAMA_GDN_FUSE`, on unless 0).
  - `build_layer_attn_linear`: the gates built first under `GGML_CUDA_GDN_AB`; the fused convolution off under the
    replay; `build_gdn_l2_norm` (an RMS norm and a scale, `src/models/models.h`) only without it.
- [src/models/delta-net-base.cpp](https://github.com/Cinderella-Man/miner-llama/blob/9db04e32e/src/models/delta-net-base.cpp):
  `build_recurrent_attn`, with K = `n_rs_seq + 1` snapshots, or the replay form.

The rig was checked quiet before each step (no compute process, 0 MiB on every card), and was left with no llama
process, 0 MiB on every card, stock clocks and no run folder.

## Provenance and licence

Code: Miner Llama (MIT, like llama.cpp), branch `pascal-p106-v5-b13338` `9db04e32e`; the prologue is upstream
llama.cpp's (MIT). Model: Swift-1.5 GSQ-RCO Qwen3.8-Flash-Next Q2_0
([ukisai](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), Swift Open License 1.0 and
qwen-community-1.0) with its MTP draft file. The deep lane's prompts are its recorded agent text
([bench/deep_lane](../../../bench/deep_lane/README.md)), the same file as R271's and R273's. The tables hold times,
counts, memory and md5s, no text. Measured on a Manli M-P106L9-N6G (nine P106-090).
