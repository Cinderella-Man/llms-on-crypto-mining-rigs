# Where Flash-Next's 8-bit hyper-connections lose their time on nine P106s (R270, Q2006, 2026-12-15)

What this measured: Qwen3.8-Flash-Next's decode step on its v5 preset with two model files on nine P106-090 cards, on
one build (`eee615cdb`, the build the v5 preset runs on), with every launch group of the step timed. The two files
are UkisAI's Swift-1.5 GSQ-RCO Q2_0 as published, which keeps its hyper-connection projections in BF16 and its router
in F32, and its 8-bit retype (FN17's, rebuilt byte for byte by C1237: the projections in Q8_0, the router in F16;
[2026-12-15_c1237_hc8_kld](../2026-12-15_c1237_hc8_kld/README.md)). On the coding agent the 8-bit file made each
decode step about 10 ms longer while reading prompts 6.7 % faster
([2026-12-15_r263_hc8_agent_rig1](../2026-12-15_r263_hc8_agent_rig1/README.md)). This run finds which products take
those 10 ms. Registry row [Q2006](../../../quants/experiments.md).

**Result: every retyped product is slower at the preset's four-token verify passes, not only the short rows.** The
verify pass is the step the agent runs: the target model checks three drafted tokens and its own. Summed over the nine
cards, the 8-bit file's step takes 10.72 ms more:
- **The up projections** (320 weights a row, the products Q604 is about): +3.41 ms, 96.94 µs a call against 61.91.
- **The down projections** (10,240 weights a row, 320 rows): +3.82 ms, 99.98 µs a call against 60.86.
- **The injects** (4 rows of 10,240): +1.56 ms, 31.41 µs a call against 15.39.
- **The router in F16**: +1.33 ms, 85.70 µs a call against 58.10 in F32.
- Everything else: +0.61 ms, spread over the rest of the pass.

**At one token** (the draft off) the 8-bit down projections are faster: 34.79 µs a call against 53.16, the Pascal
one-token kernel reading their 3.48 MB at about 128 GB/s (est.). The router in F16 is faster there too (42.57 against
46.01). The ups and the injects still lose, and the one-token step is 1.95 ms longer.

**What it decides: Q8_0 only in prompt micro-batches comes first, and C81 alone cannot make the 8-bit file win.**
C81's kernel for short Q8_0 rows (Q604) addresses the up projections, 3.41 of the 10.72 ms. The downs and the injects
lose as much at four tokens on the kernels that take Q8_0 there, and the router loses in F16. An 8-bit decode would
need fast 2–4-token kernels for all three shapes and the router kept in F32: at the one-token down's ~128 GB/s, the
products' halved bytes would save est. ~5.1 ms a step, the ceiling of that kernel work (new row Q2010). Keeping the
maker's BF16 for decode (C54's kernel) and Q8_0 only for prompt micro-batches (new row Q2009) needs no new decode
kernel. It loses nothing on the step and takes the prompt gain R263 measured.

## The decode step at depth 0

The deep lane ([bench/deep_lane](../../../bench/deep_lane/README.md), [run/r270_lane.sh](run/r270_lane.sh)): one
server a load on the preset's line, a 64-token prompt cut from the release check's recorded agent text, then 256
tokens at temperature 0 twice (pass 2 is the same request again). The lane's `ARM_MODEL_<arm>` gives an arm its own
model file, so both files alternate in one run on one boot. Nine loads on one boot, in this order: a warm-up (the
maker's file), `pu1`, `hu1`, `pg`, `hg`, `p1`, `h1`, `hu2`, `pu2`.

| Arm | File | Profiler | Draft | What it gives |
|---|---|---|---|---|
| `pu` (control), `hu` | maker's, 8-bit | none | on | the step and tok/s, two loads each |
| `pg`, `hg` | maker's, 8-bit | `GGML_CUDA_PROFILE`, group mode | on | every launch group of a 4-token verify pass timed |
| `p1`, `h1` | maker's, 8-bit | group mode | off | every launch group of a one-token pass timed |

The dry run checked that every arm's server line is the control's with only its own change: the 8-bit file after
`-m`, the profiler's variables before the binary, and for `p1` and `h1` no draft flags.

### Unprofiled: the step is 12.07 ms longer on pass 1 and 10.43 on pass 2

Each load by value, the 8-bit file (`hu1`, `hu2`) | the maker's (`pu1`, `pu2`), classed by the lane's rule (a gain or
loss only beyond the larger of the two arms' spreads; [lane_table.md](lane_table.md), [lane_classes.tsv](lane_classes.tsv)):

| Measure | 8-bit | Maker's | Difference | Class |
|---|---|---|---:|---|
| ms a step, pass 1 | 115.17, 115.03 | 103.00, 103.07 | +12.07 ms (+11.7 %) | loss |
| ms a step, pass 2 | 109.04, 108.94 | 98.62, 98.51 | +10.43 ms (+10.6 %) | loss |
| generation tok/s | 19.03, 19.05 | 23.40, 23.41 | −18.7 % | loss, partly from another reply (below) |
| draft accepted, pass 1 | 136 of 354 (0.384), both loads | 147 of 321 (0.458), both loads | | |
| steps for 256 tokens, pass 1 | 120, 120 | 109, 109 | | |
| prompt tok/s (64 tokens) | 55.9, 57.5 | 50.9, 52.5 | +9.8 % | gain |

The two files are different weights, so their greedy replies differ: every 8-bit load wrote one reply and every
maker's load another ([lane_requests.csv](lane_requests.csv), `ids_md5`). The 8-bit reply suited the draft less
(0.384 of the drafted tokens accepted against 0.458), so its tok/s falls by more than its step grows. The step's time
is the kernels' share, and the profile below agrees with it. The 64-token prompt reads 9.8 % faster in 8 bits, as
R263's agent prompts did.

### Profiled: every launch group of the step

R264's [hc_profile.py](../2026-12-15_r264_hc_fused_rig1/run/hc_profile.py) reads each group profile, keeps the target
model's passes on each card (not the draft's, not the prompt's), and sums a step over the nine cards. It keys each
launch group by its ops and weight names, not by the weights' types, so each product lines up across the two files
([sigs_verify4.tsv](sigs_verify4.tsv), [sigs_one.tsv](sigs_one.tsv)). [run/hc8_parts.py](run/hc8_parts.py) sums
those by the weights the retype changed ([parts_verify4.tsv](parts_verify4.tsv), [parts_one.tsv](parts_one.tsv)).
Both files run the same 2,385 launch groups a verify step (2,342 a one-token step), so the profiler's own events
(7.6 µs a group on a P106, C140) are the same on both sides and drop out of every difference. One load each, so these
numbers have no spread and no class.

| A step (nine cards) | 4-token verify, maker's (`pg`) | 8-bit (`hg`) | one token, maker's (`p1`) | 8-bit (`h1`) |
|---|---:|---:|---:|---:|
| launch groups | 2,385 | 2,385 | 2,342 | 2,342 |
| GPU µs, all groups | 101,174.63 | 111,899.02 | 66,874.66 | 68,821.89 |
| difference | | +10,724.39 | | +1,947.23 |

Each product by its weights (48 layers each, one call a layer a step; `output_hc_*` once a step). µs a call includes
the profiler's 7.6 µs:

| Weights (shape, maker's type → 8-bit type) | 4-token µs a call, maker's | 8-bit | µs a step, difference | 1-token µs a call, maker's | 8-bit | µs a step, difference |
|---|---:|---:|---:|---:|---:|---:|
| `hc_attn_up` (10,240 rows of 320, BF16 → Q8_0) | 61.91 | 96.94 | +1,681.19 | 50.11 | 81.34 | +1,498.90 |
| `hc_ffn_up` (the same) | 61.73 | 97.04 | +1,694.54 | 48.54 | 80.96 | +1,556.07 |
| `output_hc_up` (the same, once) | 60.98 | 96.01 | +35.03 | 47.22 | 78.71 | +31.49 |
| `hc_attn_down` (320 rows of 10,240, BF16 → Q8_0) | 60.86 | 99.98 | +1,877.99 | 53.16 | 34.79 | −881.53 |
| `hc_ffn_down` (the same) | 60.32 | 99.93 | +1,901.50 | 51.62 | 34.82 | −806.57 |
| `output_hc_down` (the same, once) | 60.67 | 100.04 | +39.37 | 50.28 | 32.26 | −18.02 |
| `hc_attn_inject` (4 rows of 10,240, BF16 → Q8_0) | 15.39 | 31.41 | +768.85 | 11.49 | 17.86 | +306.14 |
| `hc_ffn_inject` (the same) | 15.24 | 31.63 | +786.82 | 11.43 | 17.00 | +267.02 |
| `ffn_gate_inp`, the router (512 rows of 2,560, F32 → F16) | 58.10 | 85.70 | +1,324.47 | 46.01 | 42.57 | −165.33 |
| `ffn_gate_inp_shexp` (1 row of 2,560, F32 → F16) | 12.96 | 13.16 | +9.53 | 10.73 | 10.74 | +0.46 |
| all of the above | | | **+10,119.29** | | | **+1,788.63** |
| every other launch group | | | +605.10 | | | +158.60 |

- **At four tokens all four kinds lose.** The ups take +3,410.76 µs a step, the downs +3,818.86, the injects
  +1,555.67 and the router with the shared expert's gate +1,334.00. That is 10,119.29 of the 10,724.39 µs. The rest
  (+605.10) is spread thinly: the routed experts' products +192.79 and +131.51 µs a step, and no other group moves by
  more than 70 µs a step.
- **The 8-bit up rows stay slow at every token count.** Less the profiler's event, a Q8_0 up call reads its 3.48 MB
  in est. 89.34 µs at four tokens and est. 73.74 at one, about 39 and 47 GB/s. C54's BF16 kernel reads the same rows
  (6.55 MB) in est. 54.31 and 42.51 µs, about 121 and 154 GB/s. Q604's short-row problem (R28: ~18 GB/s on v3) is
  smaller on v5's kernels but still there.
- **The 8-bit down rows are fast at one token and slow at four.** At one token a Q8_0 down call takes est. 27.19 µs
  (~128 GB/s) against BF16's est. 45.56, so the halved bytes pay. At four tokens it takes est. 92.38 µs (~38 GB/s)
  against BF16's est. 53.26. The 320-row product at 2–4 tokens is the case to fix, not the one-token kernel.
- **The injects double.** The four 10,240-weight rows take est. 23.81 µs at four tokens against BF16's est. 7.79: too
  few rows to fill five SMs on the Q8_0 path, where C54's BF16 kernel reads them in est. 7.79 µs.
- **The router in F16 is slower at four tokens and faster at one.** 85.70 against 58.10 µs a call at four tokens
  (+1,324.47 µs a step), 42.57 against 46.01 at one. The preset's decode runs four-token verify passes, so any 8-bit
  form keeps the router in F32.
- **Memory:** after the load the 8-bit file holds 688 MiB less on the nine cards (44,945 against 45,633 MiB). Card 8,
  the fullest, holds 5,897 against 5,931 ([lane_fit.tsv](lane_fit.tsv)).

Which CUDA kernel runs each product is read from the fork's dispatch, not from these traces. The traces time launch
groups and name their ops and weights. With the preset's switches, the Q8_0 products of 1–8 tokens go to the fork's
Pascal matrix-vector kernels (`GGML_CUDA_MMVQ_PASCAL`, with the k-column kernels and `_KCOL_EXACT=1`), and the BF16
products of 1–4 tokens to C54's kernel ([docs/switches.md](../../switches.md)).

### What an 8-bit form needs on v5

- **Prompt micro-batches only (Q2009, first):** the decode keeps the maker's BF16 on C54's kernel and the router in
  F32, so the step is unchanged, and the hyper-connection products of prompt micro-batches run in Q8_0, which R263
  measured 6.7 % faster on the agent's prompts (4.46 s less on 9,971 tokens; est. ~0.11 s a 256-token micro-batch).
  Two forms: a Q8_0 copy made at load beside the BF16 weights (640 million weights, est. 648 MiB over the nine cards,
  about 72 MiB a card; card 8 holds 5,931 MiB after the load here), or one layer's weights cast to Q8_0 into a reused
  buffer at each micro-batch (est. ~2 GB read and written over the nine cards, ~13 ms a micro-batch at ~150 GB/s).
- **A full 8-bit decode (Q2010, after it):** C81's short-row kernel for the ups at 2–4 tokens, a 2–4-token shape for
  the 320-row downs as fast as the one-token kernel, and the injects at least as fast as BF16's. At ~128 GB/s for the
  ups and downs, est. ~27 µs a call against BF16's ~54, about −5.1 ms a verify step (est.). The router stays F32.

## Files

| File | What it holds |
|---|---|
| [lane_table.md](lane_table.md), [lane_classes.tsv](lane_classes.tsv) | the deep lane's tables (`bench/deep_lane/deep_table.py`): generation, the step on each pass, the prompt and the draft per load, and each arm's class against the maker's file |
| [lane_requests.csv](lane_requests.csv), [lane_loads.tsv](lane_loads.tsv) | the lane's requests (with each reply's `ids_md5`) and loads (each load's model file and server line) |
| [lane_fit.tsv](lane_fit.tsv) | each card's used MiB and the host's MemAvailable after each load |
| [parts_verify4.tsv](parts_verify4.tsv), [parts_one.tsv](parts_one.tsv) | the step by the retyped weights (`run/hc8_parts.py`): groups, µs a step and µs a call in each file, the difference, and the same less the profiler's events (est.) |
| [sigs_verify4.tsv](sigs_verify4.tsv), [sigs_one.tsv](sigs_one.tsv) | per launch-group signature: groups and µs a step in each file, and the 8-bit file's difference |
| [steps_verify4.tsv](steps_verify4.tsv), [steps_one.tsv](steps_one.tsv) | per trace: launch groups and GPU µs a step, and the hyper-connection groups' share |
| [graphs_verify4.tsv](graphs_verify4.tsv), [graphs_one.tsv](graphs_one.tsv) | each card's kinds of pass in each trace, and which one is the target's |
| [hc_verify4.tsv](hc_verify4.tsv), [hc_one.tsv](hc_one.tsv), `hc_*.console` | `hc_profile.py`'s own summary (made for a switch that replaces groups; here no group is replaced, so its replaced and new columns are 0) and printout |
| [run/r270_lane.sh](run/r270_lane.sh) | the deep lane's run: arms, files, loads and the dry run's checks |
| [run/lane_tables.sh](run/lane_tables.sh), [run/hc8_parts.py](run/hc8_parts.py) | the tables from the collected output, and the step by retyped weights |

## Commands

The engine is the v5 preset's rig build of `pascal-p106-v5-cand-b12674` at `eee615cdb` (`llama-server` md5
`2727faf28b5b34dfe42399a9d431da67`), unpacked in the rig's `/opt/llama-builds/`. The two files are the ones R263
checked by md5 on the rig. The commands run from a snapshot of this repository at `0bbfe0f2`. The deep lane took 53
minutes for the nine loads.

```bash
export RIG=rig WORK=<the run folder on the rig> \
  BIN=/opt/llama-builds/llama.cpp-20261124-eee615cdb-pascal-p106-v5-cand-b12674/bin/llama-server \
  MODEL=<the maker's first shard on the rig> HC8=<the 8-bit file's first shard on the rig> \
  MODEL_DRAFT=<the MTP draft on the rig> \
  TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz here> OUT=<here, for collect>
STEP=dry bash docs/data/2026-12-15_r270_hc8_profile_rig1/run/r270_lane.sh
STEP=start bash docs/data/2026-12-15_r270_hc8_profile_rig1/run/r270_lane.sh
STEP=wait bash docs/data/2026-12-15_r270_hc8_profile_rig1/run/r270_lane.sh
STEP=collect bash docs/data/2026-12-15_r270_hc8_profile_rig1/run/r270_lane.sh
WORK=<the run folder on the rig> bash docs/data/2026-12-15_r270_hc8_profile_rig1/run/lane_tables.sh $OUT tables
```

The 8-bit file is made from the maker's with FN17's retype
([2026-11-03_retype/run/retype.sh](../2026-11-03_retype/run/retype.sh), rules `hc_=Q8_0@BF16 ffn_gate_inp=F16@F32`).

## Provenance and licence

Measured by this project on its own rig; the tables and scripts are this repository's. The deep lane's prompts are cut
from the release check's recorded agent text. The model is UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with
its MTP draft, under the makers' licences; the 8-bit file is this project's retype of it.
