# Upstream's attention through row lists on Flash-Next, nine P106 cards (R271; Q2012; 2026-12-16)

What this measured: whether upstream llama.cpp b13338's attention through K/V row lists (llama.cpp #33007) makes
Qwen3.8-Flash-Next faster on nine P106-090 cards. With row lists, a QSA layer attends only to the cells its selection
keeps, listed as row numbers, instead of reading an `n_kv`-wide mask. Upstream turns it on by default. The
upstream-b13338 candidate of Miner Llama keeps it off unless `LLAMA_KV_ROWS=1`
([2026-12-16_c1251_b13338](../2026-12-16_c1251_b13338/README.md)). Registry row Q2012 in
[quants/experiments.md](../../../quants/experiments.md); the switch is in [docs/switches.md](../../switches.md).

Setup:
- the fork's candidate branch `pascal-p106-v5-b13338` at `9db04e32e` (upstream b13338 merged into `pascal-p106-v5`);
- Swift GSQ-RCO Q2_0 with its MTP draft, the v5 preset
  ([release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env)) unchanged but for each arm's
  switches;
- the second rig at stock clocks (75 W, 1,911 MHz), one boot, 4 GB of host RAM as sold.

The candidate's QSA graph code runs the row lists only from the host's k-pool inputs: it asserts that the fork's three
k-pool device switches are off (`LLAMA_QSA_KPOOL_DEV`, `LLAMA_QSA_KPOOL_STAGE`, `LLAMA_QSA_POOL_MASK_DEV`, all on in
the preset). So the run had three arms:

| Arm | Switches added to the preset |
|---|---|
| `ref` | none |
| `rows` | `LLAMA_KV_ROWS=1 LLAMA_QSA_KPOOL_DEV=0 LLAMA_QSA_KPOOL_STAGE=0 LLAMA_QSA_POOL_MASK_DEV=0` |
| `kp0` | `LLAMA_QSA_KPOOL_DEV=0 LLAMA_QSA_KPOOL_STAGE=0 LLAMA_QSA_POOL_MASK_DEV=0` |

## Result

**The row lists cannot run on the P106, and the settings they need are a loss.** The candidate's CUDA backend runs
attention through row lists only on cards with Turing's tensor cores (compute 7.5 and later): its kernel chooser
refuses compute 6.1. At start-up the server's fused-op probe finds the row-list attention placed on the CPU and turns
it off, for the model and for the draft, and every load of the `rows` arm logs:

```
W resolve_fused_ops: layer 3 is assigned to device CUDA0 but Flash Attention over K/V rows is assigned to device CPU (usually due to missing support)
W resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled
```

So `rows` runs the same graph as `kp0`: the mask, with the k-pool tables on the host. Both arms wrote the preset's
greedy token ids, with the same drafted and accepted counts, at every depth. Against the preset they are:
- slower on every request, beyond the spread of the preset's two loads;
- 48 MiB fuller on cards 0 to 7 and 14 MiB emptier on card 8;
- short of host memory. At the 8,128-token prompt that primes depth 8,192 the 4 GB host fell under the RAM watchdog's 60 MiB in 3 of the 5
  loads with the tables off, which stopped the server each time. The two that finished swapped up to 1,246 and
  1,081 MiB.

**Upstream's default would stop the v5 preset from loading.** One more load ran the preset as it is, with its k-pool
tables on the cards, plus `LLAMA_KV_ROWS=1` (upstream's default, [run/kpool_on_check.sh](run/kpool_on_check.sh)). The
server stopped before it served, in the same probe: the probe builds a graph with the row lists to test them, and the
QSA graph's assert against the device tables fires there, before the probe can find that the cards have no kernel for
them:

```
src/models/qwen4exp.cpp:1405: GGML_ASSERT(!inp_kpool->dev && !inp_kpool->stage_small && !inp_kpool->mask_dev && "LLAMA_KV_ROWS=1 with the k-pool tables on the devices (LLAMA_QSA_KPOOL_DEV)") failed
```

The backtrace runs through `llama_context::resolve_fused_ops`. The candidate's own default (the switch off) loads, as
every `ref` load did.

The coding-agent check (`bench/agent_check`) and the planned group profile of a decode and a verify step did not run:
on the P106 both would have measured the k-pool tables off, not the row lists. **Verdict: loss** (a slower step and a host that runs out of memory), and nothing of
the row lists themselves runs on Pascal. `LLAMA_KV_ROWS` stays off, as in the candidate.

### The step

The deep lane's step without a profiler, ms: the server's generation time over its steps, 256 tokens at temperature 0,
each depth's prompt read first and then requested twice ([lane_a/steps.md](lane_a/steps.md)). Each value is one load.
The RAM watchdog stopped `rows1` (twice) and `kp02`, so these arms have one finished load each (`rows2`, `kp01`), and
the spread is the preset's own (the larger of the two arms' ranges).

| Depth | Pass | ref1, ref2 | kp0 (kp01) | rows (rows2) | kp0 − ref | rows − ref | spread | class |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 1 | 103.52, 103.63 | 105.05 | 114.34 | +1.47 | +10.77 | 0.11 | loss, loss |
| 0 | 2 | 97.19, 96.94 | 98.22 | 98.32 | +1.15 | +1.26 | 0.26 | loss, loss |
| 8,192 | 1 | 110.55, 111.22 | 126.69 | 153.87 | +15.80 | +42.98 | 0.66 | loss, loss |
| 8,192 | 2 | 107.86, 107.71 | 111.21 | 109.46 | +3.43 | +1.67 | 0.16 | loss, loss |
| 16,384 | 1 | 112.31, 112.07 | 117.21 | 114.94 | +5.02 | +2.75 | 0.24 | loss, loss |
| 16,384 | 2 | 109.47, 109.42 | 112.24 | 112.23 | +2.79 | +2.78 | 0.05 | loss, loss |

The first request at 8,192 tokens follows the prompt that made the host swap: `kp01` and `rows2` had 1,246 and 1,081 MiB
in swap then, and their first-pass steps there (126.69 and 153.87 ms) carry it. On the second pass at 8,192 and both
passes at 16,384, `kp0` is 3.43, 5.02 and 2.79 ms a step slower and `rows` 1.67, 2.75 and 2.78. That is the k-pool
tables' upload and the host mask, which the device tables were made to remove
([C100](../2026-11-11_r74_c100_p106/README.md), [C719](../2026-11-11_r78_c719_p106/README.md),
[C720](../2026-11-11_r80_c720_p106/README.md)).

The three stopped loads finished their two depth-0 requests before the stop, with the same token ids and counts
([lane_a/stopped_requests.tsv](lane_a/stopped_requests.tsv)): `rows1` 114.74 and 99.35 ms a step, `kp02` 105.20 and
98.85, `rows1` again 105.09 and 99.64. With them, the first depth-0 request took 114.34, 114.74 and 105.09 ms a step in
the three `rows` loads and 105.05 and 105.20 in the two `kp0` loads: the same graph, so one load's first request, not
the switch.

### The replies

Every finished load (`ref1`, `kp01`, `rows2`, `ref2`) wrote the same token ids on each request: `0d1121be…` at depth
0, `88143c00…` at 8,192 and `aa1e6568…` at 16,384 (md5 of the ids), with the same drafted and accepted counts:
269/164, 207/186 and 204/187, 216/183 ([lane_a/steps.md](lane_a/steps.md)).

### Memory

Each card's memory after the load and at its peak, MiB ([lane_a/mem_cards.tsv](lane_a/mem_cards.tsv); one load of
`rows` and `kp0`, which held the same to the MiB on every card):

| Card | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref`, after the load (both loads) | 5,083 | 5,311 | 5,019 | 5,327 | 4,283 | 5,035 | 4,597 | 5,047 | 5,933 |
| `rows`, `kp0`, after the load | 5,131 | 5,359 | 5,067 | 5,375 | 4,331 | 5,083 | 4,645 | 5,095 | 5,919 |
| `ref`, peak | 5,264 | 5,472 | 5,188 | 5,488 | 4,444 | 5,204 | 4,742 | 5,216 | 6,074 |
| `rows`, `kp0`, peak | 5,312 | 5,520 | 5,236 | 5,536 | 4,492 | 5,252 | 4,790 | 5,264 | 6,060 |

That is +48 MiB on cards 0 to 7 and −14 MiB on card 8, against a spread of 0. Card 8 (the output head) keeps the
least free at its peak: 70 MiB with the preset, 84 with the tables off.

The host, per load, from the RAM watchdog's samples every half second ([lane_a/host_mem.tsv](lane_a/host_mem.tsv)):

| Load | Lowest MemAvailable, MiB | Most swap in use, MiB | Stopped |
|---|---:|---:|---|
| warm (`ref`, depth 0 only) | 297 | 0 | |
| ref1 | 274 | 542 | |
| rows1 | 53 | 112 | at the 8,128-token prompt |
| kp01 | 87 | 1,246 | |
| kp02 | 17 | 283 | at the 8,128-token prompt |
| rows2 | 173 | 1,081 | |
| ref2 | 265 | 56 | |
| rows1, again | 54 | 279 | at the 8,128-token prompt; the second stop ended the run |

Each stop came right after the two depth-0 requests, while the server read the 8,128-token prompt that
primes depth 8,192. The host's available memory fell from 106, 90 and 92 MiB to 53, 17 and 54 MiB between two half-second
samples.

## Files

| File | What |
|---|---|
| [lane_a/steps.md](lane_a/steps.md), [lane_a/steps.tsv](lane_a/steps.tsv) | the step per load, depth and pass, the classes, tokens a step, drafted and accepted counts, the token ids' md5s (`run/lane_steps.py`) |
| [lane_a/mem_cards.tsv](lane_a/mem_cards.tsv) | each card's MiB after each load and at its peak (R269's `lane_mem.py`); the stopped loads' lines are empty |
| [lane_a/mem_diff_rows_ref.tsv](lane_a/mem_diff_rows_ref.tsv), [lane_a/mem_diff_kp0_ref.tsv](lane_a/mem_diff_kp0_ref.tsv), [lane_a/mem_diff_rows_kp0.tsv](lane_a/mem_diff_rows_kp0.tsv) | the arms' difference per card and its class |
| [lane_a/host_mem.tsv](lane_a/host_mem.tsv) | per load: the lowest MemAvailable, the most swap in use and swapped out in 10 s, the watchdog's stop |
| [lane_a/stopped_requests.tsv](lane_a/stopped_requests.tsv) | the requests the stopped loads finished: step, tokens a step, counts, token ids |
| [lane_a/switch_lines.txt](lane_a/switch_lines.txt) | per load: the row-list and k-pool switches as the server read them, and the fused-op probe's warnings |
| [lane_a/lane_loads.tsv](lane_a/lane_loads.tsv), [lane_a/lane_requests.csv](lane_a/lane_requests.csv) | the deep lane's own load list (stops included) and requests |
| [kpool_on/abort.txt](kpool_on/abort.txt) | the preset with `LLAMA_KV_ROWS=1`: the switches the server read, its assert and the backtrace's functions |
| [run/r271_lane.sh](run/r271_lane.sh) | the deep lane's arms and loads (`LANE=a` ran) |
| [run/lane_tables.sh](run/lane_tables.sh), [run/lane_steps.py](run/lane_steps.py) | the tables above |
| [run/kpool_on_check.sh](run/kpool_on_check.sh) | one load of the preset with `LLAMA_KV_ROWS=1` and the k-pool tables on the cards |
| [run/launch_agent.sh](run/launch_agent.sh), [run/tables_agent.sh](run/tables_agent.sh) | the coding-agent check's launcher and tables for these arms, ready but not run (see Result) |

## Commands

```bash
# from the repository root (v5 at dfab1380) on a machine that runs only ssh and tar; the rig's paths in the environment
export RIG=<rig alias> BIN=<the candidate's build on the rig>/bin/llama-server \
  MODEL=<models>/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  MODEL_DRAFT=<models>/mtp-Qwen3.8-Flash-Next-draft.gguf \
  TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz>
WORK=<run folder on the rig> LANE=a STEP=dry bash docs/data/2026-12-16_r271_kv_rows_rig2/run/r271_lane.sh
WORK=<same> LANE=a STEP=start bash docs/data/2026-12-16_r271_kv_rows_rig2/run/r271_lane.sh
WORK=<same> STEP=wait bash docs/data/2026-12-16_r271_kv_rows_rig2/run/r271_lane.sh      # 10:12 to 10:56
WORK=<same> OUT=<folder> STEP=collect bash docs/data/2026-12-16_r271_kv_rows_rig2/run/r271_lane.sh
# the preset with LLAMA_KV_ROWS=1 and the k-pool tables on the cards
WORK=<another run folder> STEP=start bash docs/data/2026-12-16_r271_kv_rows_rig2/run/kpool_on_check.sh
WORK=<same> STEP=wait bash docs/data/2026-12-16_r271_kv_rows_rig2/run/kpool_on_check.sh
WORK=<same> OUT=<folder> STEP=collect bash docs/data/2026-12-16_r271_kv_rows_rig2/run/kpool_on_check.sh

# the tables, on any machine with Python 3
WORK_A=<the lane's run folder> bash docs/data/2026-12-16_r271_kv_rows_rig2/run/lane_tables.sh <folder> <tables> <check folder>
```

The candidate's code that decides it: the kernel chooser `ggml_cuda_get_best_fattn_kernel` in
[ggml/src/ggml-cuda/fattn.cu](https://github.com/Cinderella-Man/miner-llama/blob/9db04e32e/ggml/src/ggml-cuda/fattn.cu)
(with row lists and no bias, only Turing's MMA kernel or the vector kernel, and only where `turing_mma_available`),
`resolve_fused_ops` in [src/llama-context.cpp](https://github.com/Cinderella-Man/miner-llama/blob/9db04e32e/src/llama-context.cpp),
and `build_qsa_sel` in [src/models/qwen4exp.cpp](https://github.com/Cinderella-Man/miner-llama/blob/9db04e32e/src/models/qwen4exp.cpp)
(the assert against the k-pool device tables).

The rig was checked quiet before every load, and was left with no llama process, 0 MiB on every card and stock clocks.

## Provenance and licence

Code: Miner Llama (MIT, like llama.cpp), branch `pascal-p106-v5-b13338` `9db04e32e`. Model: Swift-1.5 GSQ-RCO
Qwen3.8-Flash-Next Q2_0 ([ukisai](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), Swift Open
License 1.0 and qwen-community-1.0) with its MTP draft file. The prompts are the deep lane's recorded agent text
([bench/deep_lane](../../../bench/deep_lane/README.md)), the same file as R121's and R268's. The tables hold times,
counts, memory and md5s, no text. Measured on a Manli M-P106L9-N6G (nine P106-090).
