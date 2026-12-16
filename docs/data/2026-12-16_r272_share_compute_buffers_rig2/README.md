# Upstream's shared compute buffers on Flash-Next, nine P106 cards (R272; Q2013; 2026-12-16)

What this measured: whether upstream llama.cpp b13338's compute-buffer sharing (llama.cpp #34202) applies to
Qwen3.8-Flash-Next's v5 preset on nine P106-090 cards, and what it does to each card's memory. With sharing, a draft
context (here Flash-Next's MTP draft) allocates its graphs in its target's compute buffers instead of its own, since
the two never compute at the same time upstream. Upstream turns it on unless `LLAMA_SHARE_COMPUTE_BUFFERS=0`. The
upstream-b13338 candidate of Miner Llama keeps it off unless `LLAMA_SHARE_COMPUTE_BUFFERS=1`, because the fork's
drafting may run beside the target's evaluation ([2026-12-16_c1251_b13338](../2026-12-16_c1251_b13338/README.md)).
Registry row Q2013 in [quants/experiments.md](../../../quants/experiments.md); the switch is in
[docs/switches.md](../../switches.md).

Setup:
- the fork's candidate branch `pascal-p106-v5-b13338` at `9db04e32e` (upstream b13338 merged into `pascal-p106-v5`);
- Swift GSQ-RCO Q2_0 with its MTP draft, the v5 preset
  ([release/flash-next-v5/settings.env](../../../release/flash-next-v5/settings.env)) unchanged but for `-lv 4` in
  both loads and the switch in one;
- the second rig at stock clocks (75 W, 1,911 MHz), 4 GB of host RAM as sold.

Two loads with the deep lane ([bench/deep_lane](../../../bench/deep_lane/README.md)), no warm-up, each answering depth
0 twice, 256 tokens at temperature 0:

| Load | Arm | Added to the preset |
|---|---|---|
| `pre1` | `pre` | `-lv 4` |
| `sh1` | `sh` | `-lv 4`, `LLAMA_SHARE_COMPUTE_BUFFERS=1` |

`-lv 4` makes the server print llama.cpp's own info lines, which it hides at the default `-lv 3`: whether each context
runs with pipeline parallelism, each context's compute buffers per card, and the draft context's decision.

## Result

**The switch does not apply to the v5 preset: the draft keeps its own compute buffers, and nothing changes.** The
candidate shares only when neither context runs with pipeline parallelism (`sched_shared_parent` in
`src/llama-context.cpp`). On nine cards both do. llama.cpp plans a context with pipeline parallelism when its model
spans several devices, every layer is offloaded, layers are split across the cards, the K/V cache is offloaded, no
tensor override is given, no MoE cache is used and every card can compute asynchronously with events. The preset
meets every one of these for the target (`-ngl 99`, the layer split `-ts 6,6,6,6,5,6,5,6,3`). It meets them for the
MTP draft too, whose token table sits on its layer's card (`LLAMA_DRAFT_EMBD_DEV=layer`) with no `-otd` rule. The
two fallbacks that turn it off later do not fire: `LLAMA_PP_MULTI_SPLIT` is not in the preset, and no compute buffer
failed to allocate. Both loads log "pipeline parallelism enabled" for the target and again for the draft, and with the
switch the draft context then logs:

```
I sched_shared_parent: the parent context uses other backends, not sharing its compute buffers
```

The message names other backends, but the line stands for every refused case. Here the pipeline-parallelism test fails
first, so the comparison of devices and buffer types never runs ([load/decision_lines.txt](load/decision_lines.txt)).

The two loads match on every measure:

- **Compute buffers**, the same in both loads: the target 207.35 MiB on card 0, 175.85 on cards 1, 3 and 6, 175.47 on
  cards 2, 4, 5, 7 and 8, and 40.16 MiB of pinned host memory; the draft 396.20 MiB on card 8 and 92.66 MiB of
  pinned host memory.
- **Card memory**: the same MiB on all nine cards after the load, and the same peak to the MiB on cards 0 to 7. Card 8
  peaked at 6,042 and 6,040 MiB, two readings of the card log taken half a second apart, so the 2 MiB gap is sampling,
  not the switch.
- **Replies**: the same greedy token ids on both requests (`0d1121be…`, the same md5 as the preset's depth-0 reply in
  [R271](../2026-12-16_r271_kv_rows_rig2/README.md)), 269 drafted and 164 accepted tokens, 2.783 tokens a step.
- **Host**: lowest MemAvailable 293 and 280 MiB, at most 24 MiB of swap in use in both loads.

So the coding-agent check did not run: with the switch, the server runs the same graphs in the same buffers as
without it. **Verdict: does not apply on the v5 preset.** The switch stays off, as in the candidate. Upstream's
default (on) would change nothing for this preset on nine cards: it loads, gives the same replies and uses the same
memory.

| Card | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| after the load, `pre1` and `sh1`, MiB | 5,083 | 5,311 | 5,019 | 5,327 | 4,283 | 5,035 | 4,597 | 5,047 | 5,933 |
| peak, `pre1`, MiB | 5,194 | 5,420 | 5,130 | 5,436 | 4,392 | 5,146 | 4,702 | 5,158 | 6,042 |
| peak, `sh1`, MiB | 5,194 | 5,420 | 5,130 | 5,436 | 4,392 | 5,146 | 4,702 | 5,158 | 6,040 |
| free at the peak, `pre1`, MiB | 950 | 724 | 1,014 | 708 | 1,752 | 998 | 1,442 | 986 | 102 |

The step, from the server's generation time over its steps ([load/steps.md](load/steps.md)): 103.49 and 96.84 ms on
the two requests of `pre1`, 102.06 and 96.84 on those of `sh1`. With one load an arm there is no spread to class them
by, and the graphs are the same. The first request of a fresh load varies from load to load: in R271 it took
114.34, 114.74 and 105.09 ms a step in three loads of one arm.

### Where sharing would apply, and what it would free

The candidate would share for a target planned without pipeline parallelism, which needs one of the following:
- a tensor override (`-ot`);
- another split mode;
- a MoE cache;
- fewer offloaded layers than the model has;
- a single card.

The v5 preset uses none of them. If the draft could share the target's buffers on nine cards, each shared buffer would
grow to the larger of the two contexts' needs. That would free est. 175.47 MiB on card 8, the smaller of the target's
175.47 and the draft's 396.20 there, and est. 40.16 MiB of pinned host memory. Card 8 holds the output head and the
draft, and it keeps the least memory free at its peak: 102 MiB here, at 131,072 tokens of context. But upstream's sharing
waits for the other context to finish before either one uses or grows the buffers. The fork does draft work during the
target's evaluation:
- it prepares and allocates the verify pass while the last drafting pass runs (`LLAMA_VERIFY_PREPARE=2`);
- it runs the draft's catch-up while the next prompt call starts (`LLAMA_MTP_CATCHUP_OVERLAP=1`).

Both are measured gains in the preset. A fork share that keeps pipeline parallelism would wait at those points too.
That idea is Q2026, parked: it reopens when card 8's room limits a longer context or the micro-batch, with a share that
waits only on card 8's own work.

## Files

| File | What |
|---|---|
| [load/decision_lines.txt](load/decision_lines.txt) | per load: the switch as the server read it, then in the log's order each context's pipeline parallelism, the draft's sharing decision and each context's compute buffers per card |
| [load/mem_cards.tsv](load/mem_cards.tsv) | each card's MiB after each load and at its peak, and what the peak left free (R269's `lane_mem.py`) |
| [load/mem_diff_sh_pre.tsv](load/mem_diff_sh_pre.tsv) | `sh` against `pre` per card (one load each, so no spread) |
| [load/steps.md](load/steps.md), [load/steps.tsv](load/steps.tsv) | the step per request, tokens a step, drafted and accepted counts, the token ids' md5s (R271's `lane_steps.py`) |
| [load/host_mem.tsv](load/host_mem.tsv) | per load: the lowest MemAvailable and the most swap in use (the RAM watchdog's samples every half second) |
| [load/lane_table.md](load/lane_table.md), [load/lane_classes.tsv](load/lane_classes.tsv), [load/lane_loads.tsv](load/lane_loads.tsv), [load/lane_requests.csv](load/lane_requests.csv) | the deep lane's own tables, loads and requests |
| [run/r272_load.sh](run/r272_load.sh) | the two loads |
| [run/load_tables.sh](run/load_tables.sh) | the tables above |

## Commands

```bash
# from the repository root (v5 at 010f461d) on a machine that runs only ssh and tar; the rig's paths in the environment
export RIG=<rig alias> WORK=<run folder on the rig> BIN=<the candidate's build on the rig>/bin/llama-server \
  MODEL=<models>/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf \
  MODEL_DRAFT=<models>/mtp-Qwen3.8-Flash-Next-draft.gguf \
  TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz>
STEP=dry bash docs/data/2026-12-16_r272_share_compute_buffers_rig2/run/r272_load.sh
STEP=start bash docs/data/2026-12-16_r272_share_compute_buffers_rig2/run/r272_load.sh   # 11:20:55 to 11:29:22
STEP=wait bash docs/data/2026-12-16_r272_share_compute_buffers_rig2/run/r272_load.sh
OUT=<folder> STEP=collect bash docs/data/2026-12-16_r272_share_compute_buffers_rig2/run/r272_load.sh

# the tables, on any machine with Python 3
WORK=<the run folder> bash docs/data/2026-12-16_r272_share_compute_buffers_rig2/run/load_tables.sh <folder> <tables>
```

The candidate's code that decides it, in
[src/llama-context.cpp](https://github.com/Cinderella-Man/miner-llama/blob/9db04e32e/src/llama-context.cpp):
- `sched_shared_parent`: the switch, then pipeline parallelism, then the devices and buffer types;
- the constructor's `pipeline_parallel` test;
- `sched_reserve`: the `LLAMA_PP_MULTI_SPLIT` fallback and the fallback after a failed allocation;
- `sched_new`: where the draft becomes the target's child.

The draft context gets its target as `ctx_other` in `common_speculative_init_result`
([common/speculative.cpp](https://github.com/Cinderella-Man/miner-llama/blob/9db04e32e/common/speculative.cpp)).

The rig was checked quiet before each load, and was left with no llama process, 0 MiB on every card and stock clocks.

## Provenance and licence

Code: Miner Llama (MIT, like llama.cpp), branch `pascal-p106-v5-b13338` `9db04e32e`. Model: Swift-1.5 GSQ-RCO
Qwen3.8-Flash-Next Q2_0 ([ukisai](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), Swift Open
License 1.0 and qwen-community-1.0) with its MTP draft file. The prompt is the deep lane's recorded agent text
([bench/deep_lane](../../../bench/deep_lane/README.md)), the same file as R271's. The tables hold times, counts, memory
and md5s, no text. Measured on a Manli M-P106L9-N6G (nine P106-090).
