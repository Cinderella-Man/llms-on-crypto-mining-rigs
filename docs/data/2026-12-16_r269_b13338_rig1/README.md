# R269: upstream b13338 merged into v5, on a P106 rig (2026-12-16)

The rig check of the merge of upstream llama.cpp's tag b13338 into the v5 engine ([Q2003](../../../quants/experiments.md)),
the last gate before `pascal-p106-v5` moves to it. On the build machine the merge
([2026-12-16_c1251_b13338](../2026-12-16_c1251_b13338/README.md)) passed every check, gave Flint Q8 and Ornith their
greedy tokens unchanged, and parted Flash-Next's at two near ties with no measurable KLD change. It also took
Ornith 42 MiB more on every card (a larger compute buffer) and Flash-Next 62 MiB more on its last card while decoding.
This run puts the candidate beside the engine it would replace on nine P106-090 cards (rig 1, one boot, stock clocks),
each model on its v5 preset as it is, each arm with its own `llama-server`:

- `ref`: the base, `pascal-p106-v5` `357ead6d8` (`llama-server` md5 `a02269b09dbb7773cf8b04386a4f1be7`);
- `new`: the candidate, `pascal-p106-v5-b13338` `9db04e32e` (`llama-server` md5 `49ef0138eef84e2695c780626f4f5f52`).

**In plain words:** on the rig, the candidate is as fast as today's engine on Flash-Next's coding agent and on Flint,
with the same replies on Flint and Ornith. On Ornith it decodes 2.5 % faster but reads prompts 1 to 2 % slower, and it
takes about 42 MiB more on every card, which still leaves 338 MiB free on the fullest card. No model failed to load at its
preset's context. Each value below is one run or one load, given by value.

- **Swift Qwen3.8-Flash-Next Pascal Q2 GGUF, the coding agent (the measure that decides): negligible.** A task at equal
  work 1.72 and 1.68 minutes on the candidate against 1.70 and 1.66 (+1.2 %), 12 of 12 tasks in all four runs. The
  decode step is a gain (112.74 and 112.43 ms against 113.88 and 114.07, −1.2 %), and so are the turns all four runs
  read alike (69.43 and 69.61 s against 70.87 and 71.28, −2.2 %). Card memory is the same: the fullest card, card 8,
  peaked at 6,072 MiB in both candidate runs and at 6,068 and 6,072 on the base.
- **Flint Pascal Q8 GGUF (`p065`), the deep lane: negligible.** The same greedy and sampler replies; the step over every
  greedy request 20.25 and 20.81 ms against 20.51 and 20.50 (+0.14 %), generation −0.1 %. The steady repeated request
  is a little slower (+0.41 % at depth 0, +0.85 % at 8,192, and +1.35 % on the sampler request at 8,192: losses by the
  rule), the pattern R260 found on the previous merge (Q1976). Every card +2 MiB.
- **Ornith-1.5-122B Pascal N2P GGUF (`valid1`), the deep lane: a decode gain and a prompt-read loss.** The same greedy
  and sampler replies. The step over every greedy request 52.94 and 53.48 ms against 54.14 and 54.97 (−2.48 %) and
  generation 18.89 and 18.70 tok/s against 18.47 and 18.19 (+2.5 %): gains. The prompt read is slower: the 8,128-token
  prime 4.42 and 4.45 ms a token against 4.36 and 4.40 (+1.26 %), the 64-token tails +2.18 % and +1.10 %: losses. On an
  agent task, at the split of Ornith's last agent run (about 30 s of prompt reading and 102 s of decoding a task,
  C1118), that nets to est. −2 s a task, not measured. Every card holds 40 to 42 MiB more, as on the build machine.

**For the merge:** Flash-Next and Flint support moving `pascal-p106-v5` to the candidate. On Ornith the backward rule
("no speed loss beyond the spread") meets a prompt-read loss beyond the spread on the deep lane, a diagnostic, beside
a larger decode gain. Ornith's coding agent on both builds (R279) would measure the net. Whether that runs before the
move is the owner's call.

## Swift Qwen3.8-Flash-Next Pascal Q2 GGUF: the coding agent

**Negligible: the candidate is as fast on the coding agent, and faster per decode step.** Four runs of the agent check
([bench/agent_check](../../../bench/agent_check/README.md), the 12 bugfix tasks), alternated `ref`, `new`, `ref2`,
`new2`, with `release/flash-next-v5/settings.env` (131,072 tokens, the MTP draft). All four passed 12 of 12, no task ran
to a cap ([flash_agent/classes.tsv](flash_agent/classes.tsv), [flash_agent/agent.tsv](flash_agent/agent.tsv)):

| Measure (each run by value) | `new`, `new2` | `ref`, `ref2` | new − ref | class |
|---|---|---|---:|---|
| minutes a task at equal work (`ref`'s work) | 1.72, 1.68 | 1.70, 1.66 | +0.02 (+1.2 %) | negligible |
| generation tok/s | 27.55, 28.48 | 27.95, 28.59 | −0.26 (−0.9 %) | negligible |
| **ms a decode step, all requests** ([steps.md](flash_agent/steps.md)) | 112.74, 112.43 | 113.88, 114.07 | −1.39 (−1.2 %) | **gain** |
| ms a step, middle context 4,000 to 7,999 cells | 112.26, 112.14 | 113.88, 113.36 | −1.42 (−1.2 %) | gain |
| ms a step, middle context 8,000 to 15,999 cells | 113.34, 112.65 | 113.56, 114.48 | −1.02 (−0.9 %) | gain |
| ms a step, middle context 0 to 3,999 cells | 112.54, 114.32 | 114.19, 121.98 | −4.66 (−3.9 %) | negligible |
| **the 12 turns all four runs read alike, prompt s** ([same_prompts.tsv](flash_agent/same_prompts.tsv)) | 69.43, 69.61 | 70.87, 71.28 | −1.56 (−2.2 %) | **gain** |
| prompt tok/s over the session | 154.4, 151.4 | 154.9, 158.0 | −3.55 (−2.3 %) | loss, the mix (below) |
| first token, median s | 3.07, 2.37 | 2.35, 2.39 | +0.35 | negligible |
| first token, p90 s | 8.02, 7.97 | 8.23, 8.39 | −0.32 (−3.8 %) | gain |
| first token on a task's first turn, median s | 4.94, 4.81 | 5.02, 4.92 | −0.10 | negligible |
| longest first-token wait s | 19.81, 19.61 | 20.16, 20.07 | −0.41 (−2.0 %) | gain |
| card joules a task at equal work | 35,366, 34,666 | 34,908, 34,258 | +433 (+1.3 %) | negligible |
| prompt tokens read a task | 3,214, 3,013 | 3,310, 3,319 | −201 | negligible |

- **The prompt tok/s "loss" is the runs' mix of request sizes, not the engine.** At temperature 1.0 the runs take other
  paths, and a short request reads at about 31 tokens a second where a long one reads at about 200. Held to the same
  size ([prompt_buckets.tsv](flash_agent/prompt_buckets.tsv)), the candidate is never slower: 1 to 64 new tokens
  32.607 and 31.772 ms a token against 30.817 and 31.871 (negligible); 65 to 600 8.221 and 8.582 against 8.436 and
  8.584 (negligible); 601 to 1,400 6.127 and 6.122 against 6.186 and 6.179 (a gain); 1,401 to 4,096 4.777 and 4.915
  against 4.984 and 4.871 (negligible). Its runs read 60 requests of 65 to 600 tokens against 49, and 16 of 1,401 to
  4,096 against 20. The turns read alike in all four runs (every task's first turn) are 2.2 % faster on the candidate.
- **Card joules a task (+28.9 %) and minutes in all** (22.3 and 24.5 against 20.4 and 15.6) follow the work: the
  candidate's runs generated 29,184 and 34,232 tokens against 26,174 and 18,672, two of its replies running to 8,595
  and 9,377 tokens. Per generated token the candidate drew 15.77 and 14.74 J against 16.11 and 17.51; at equal work the
  energy is negligible.
- **The draft** accepted 0.701 and 0.732 of its tokens on the candidate against 0.725 and 0.751 on the base. Acceptance
  follows the text the model sampled, so it is the runs', not the engine's; generation is negligible.
- **Health** ([compare.md](flash_agent/compare.md), [gonogo.md](flash_agent/gonogo.md)): 0 graph reallocations in 272
  requests, 0 malformed of 252 tool calls, no NaN, no watchdog stop, no full re-processing; 11, 13, 11 and 11
  checkpoints restored (`new2` 13); one run (`new2`) read a reply again on 2 turns (330 tokens, 0.41 s a task). The
  go/no-go is NO-GO on the host's memory only (lowest MemAvailable 233 MB, up to 976 MB in swap), as every Flash-Next
  run of this preset.
- **Card memory** ([mem_cards.tsv](flash_agent/mem_cards.tsv), [mem_cards_diff.tsv](flash_agent/mem_cards_diff.tsv)):
  after the load cards 0 to 7 held the same MiB in all four runs (5,158 5,386 5,094 5,402 4,358 5,110 4,672 5,122), and
  card 8, the output head's, 6,008 and 6,008 on the candidate against 6,006 and 5,836 on the base (`ref2`'s first
  sample came before the card's buffers filled). At the peak the candidate's two runs held the same MiB on every card
  (5,264 5,472 5,188 5,490 4,444 5,204 4,742 5,216 6,072), `ref2` the same but 2 MiB more on card 0 (5,266), and `ref`
  4 to 16 MiB less. **Card 8 peaked at
  6,072 MiB in both candidate runs and in `ref2`, 6,068 in `ref`**: 72 MiB free of the 6,144 nvidia-smi gives the card,
  so the candidate comes no closer to the limit. The build machine's +62 MiB on the last card did not appear here.
- **Replies:** the candidate's greedy replies part from the base's at two near ties on the build machine; the agent
  samples at temperature 1.0, so this check judges speed, not identity.

## Flint Pascal Q8 GGUF (`p065`): the deep lane

**Negligible: the same replies and the same speed overall, with the steady repeated request slightly slower, as R260
found on the previous merge.** R260's deep-lane method as it is
([2026-12-15_r260_flint_b12723](../2026-12-15_r260_flint_b12723/README.md)), `release/flint-v5/settings.env`
(262,144 tokens, `-ub 128`, `--pipe-depth 4`, no draft file), loads `warm` (`ref`, untimed), `ref1`, `new1`, `ref2`,
`new2`; depths 0 and 8,192, 256 tokens at temperature 0 twice a depth, then once with the preset's sampler and a fixed
seed ([flint_lane/lane.md](flint_lane/lane.md)). A step is one generated token.

| Request (ms a step, each load by value) | `ref1`, `ref2` | `new1`, `new2` | new − ref | spread | class |
|---|---|---|---:|---:|---|
| every greedy decode request (pooled) | 20.51, 20.50 | 20.25, 20.81 | +0.03 (+0.14 %) | 0.56 | negligible |
| with the sampler request too | 20.54, 20.61 | 20.43, 20.86 | +0.07 (+0.32 %) | 0.43 | negligible |
| depth 0, pass 1 | 21.80, 22.48 | 21.15, 23.13 | +0.00 | 1.98 | negligible |
| depth 0, pass 2 (repeated) | 18.23, 18.21 | 18.33, 18.26 | +0.07 (+0.41 %) | 0.07 | loss |
| depth 0, sampler | 18.02, 18.48 | 18.04, 18.39 | −0.03 | 0.46 | negligible |
| depth 8,192, pass 1 | 22.40, 21.77 | 21.78, 22.14 | −0.12 | 0.64 | negligible |
| depth 8,192, pass 2 (repeated) | 19.59, 19.55 | 19.76, 19.72 | +0.17 (+0.85 %) | 0.04 | loss |
| depth 8,192, sampler | 23.22, 23.18 | 23.54, 23.49 | +0.31 (+1.35 %) | 0.04 | loss |

- **Generation** (the lane's own classes, [flint_lane/classes.tsv](flint_lane/classes.tsv)): 49.37 and 48.05 tok/s over
  both depths on the candidate against 48.77 and 48.78 (−0.1 %, spread 1.33), negligible; at depth 0 50.66 and 48.32
  against 49.96 and 49.15, at 8,192 48.15 and 47.78 against 47.63 and 48.41, both negligible.
- **The prompt read** is negligible at every point: the 8,128-token prime 1.69 and 1.77 ms a token against 1.70 and 1.68
  (593.5 and 565.3 tok/s against 588.7 and 594.7), the 64-token tails 11.09 and 11.16 against 11.10 and 11.11 at depth
  0 and 10.44 and 10.42 against 10.55 and 10.38 at 8,192.
- **The same work:** the same greedy reply on every pass and load at both depths, the same sampler reply at both depths
  in all four loads, no graph reallocation ([flint_lane/table.md](flint_lane/table.md)).
- **Card memory** ([flint_lane/mem_cards.tsv](flint_lane/mem_cards.tsv),
  [flint_lane/mem_diff.tsv](flint_lane/mem_diff.tsv)): the candidate holds 2 MiB more on every card after the load
  (5,385 5,925 5,083 5,593 5,925 5,083 5,547 5,295 4,795 against 5,383 5,923 5,081 5,591 5,923 5,081 5,545 5,293
  4,793), the same in both loads of each arm. At the peak +2 MiB on cards 0 to 5 and 7, the same on card 6, 4 MiB less
  on card 8. The fullest card, card 1, peaked at 6,052 MiB against 6,050: 92 MiB free of 6,144 against 94. Every load
  started at the preset's context.
- **Clocks** ([flint_lane/clocks.tsv](flint_lane/clocks.tsv)): every card's busy SM clock median was the same in all
  four loads (1,882.7 MHz, the mean of the nine), so the repeated request's losses are not the clocks (R260's b12723
  loads ran one step lower on two cards).
- **The host** ([flint_lane/memory.tsv](flint_lane/memory.tsv)): 306 to 312 MiB in swap with each server up and 0 MiB
  written to swap during any decode request.
- **The repeated-request pattern:** R260 found the steady repeated request 0.80 % and 0.49 % slower on b12723 than on
  b12674 at depths 0 and 8,192, and R257 the same on Flash-Next. Here the candidate is 0.41 % and 0.85 % slower on it
  again, and 1.35 % on the sampler request at 8,192, while the first request at each depth and the pooled step are
  negligible. It stays a note in Q1976 (the per-kernel timing of the repeated request).

## Ornith-1.5-122B Pascal N2P GGUF (`valid1`): the deep lane

**A decode gain and a prompt-read loss, with the same replies and 42 MiB more on every card.** The same lane as
Flint's with `release/ornith-v5/settings.env` (49,152 tokens, `-ub 512`, the 8-bit attention cache, no draft file)
([ornith_lane/lane.md](ornith_lane/lane.md)).

| Request (ms a step, each load by value) | `ref1`, `ref2` | `new1`, `new2` | new − ref | spread | class |
|---|---|---|---:|---:|---|
| every greedy decode request (pooled) | 54.14, 54.97 | 52.94, 53.48 | −1.35 (−2.48 %) | 0.83 | **gain** |
| with the sampler request too | 54.71, 55.00 | 53.50, 53.47 | −1.37 (−2.50 %) | 0.28 | **gain** |
| depth 0, pass 1 | 54.69, 55.42 | 53.42, 55.46 | −0.61 (−1.11 %) | 2.04 | negligible |
| depth 0, pass 2 (repeated) | 50.06, 50.11 | 48.65, 48.69 | −1.41 (−2.83 %) | 0.05 | gain |
| depth 0, sampler | 56.41, 54.80 | 55.58, 53.26 | −1.19 (−2.14 %) | 2.33 | negligible |
| depth 8,192, pass 1 | 56.95, 59.47 | 56.15, 56.22 | −2.02 (−3.47 %) | 2.52 | negligible |
| depth 8,192, pass 2 (repeated) | 54.88, 54.90 | 53.51, 53.54 | −1.36 (−2.48 %) | 0.02 | gain |
| depth 8,192, sampler | 55.29, 55.28 | 53.65, 53.67 | −1.62 (−2.93 %) | 0.01 | gain |

| The prompt read (ms a prompt token, each load by value) | `ref1`, `ref2` | `new1`, `new2` | new − ref | spread | class |
|---|---|---|---:|---:|---|
| depth 8,192, the prime, 8,128 tokens | 4.36, 4.40 | 4.42, 4.45 | +0.06 (+1.26 %) | 0.04 | **loss** |
| depth 0, tail (decode pass 1), 64 tokens | 24.89, 24.81 | 25.34, 25.44 | +0.54 (+2.18 %) | 0.09 | **loss** |
| depth 8,192, tail (decode pass 1), 64 tokens | 28.18, 28.05 | 28.40, 28.46 | +0.31 (+1.10 %) | 0.13 | **loss** |

- **Generation** ([ornith_lane/classes.tsv](ornith_lane/classes.tsv)): 18.89 and 18.70 tok/s over both depths against
  18.47 and 18.19 (+2.5 %, spread 0.28), a gain; at depth 0 19.59 and 19.20 against 19.09 and 18.95 (+2.0 %,
  negligible); at 8,192 18.24 and 18.22 against 17.89 and 17.49 (+3.1 %, a gain). Prompt tok/s at depth 0 39.5 and
  39.3 against 40.2 and 40.3 (−2.1 %), at 8,192 226.3 and 224.8 against 229.4 and 227.4 (−1.2 %): losses.
- **What it nets to on an agent task** (est., not measured): Ornith's last coding-agent run on its v5 preset (C1118,
  [2026-11-30_c1118_ornith_agent_b12723](../2026-11-30_c1118_ornith_agent_b12723/README.md)) spent about 30 s a task
  reading prompts and 102 s decoding. At +1.26 % to +2.18 % on the first and −2.5 % on the second, a task is est. 2 s
  shorter. The agent's turns are mostly short prompts, where the loss is the larger +2.18 %.
- **The same work:** the same greedy reply on every pass and load at both depths, the same sampler reply at both depths
  in all four loads, no graph reallocation ([ornith_lane/table.md](ornith_lane/table.md)).
- **Card memory** ([ornith_lane/mem_cards.tsv](ornith_lane/mem_cards.tsv),
  [ornith_lane/mem_diff.tsv](ornith_lane/mem_diff.tsv)): after the load the candidate holds 42 MiB more on cards 1 and
  3 to 8 and 40 MiB more on cards 0 and 2 (5,601 5,589 5,547 5,589 5,241 5,349 5,511 5,555 5,005 against 5,561 5,547
  5,507 5,547 5,199 5,307 5,469 5,513 4,963), and 42 MiB more on every card at the peak; the same in both loads of each
  arm. The build machine measured the same: a compute buffer 40.91 MiB larger on every card, from 218 more graph nodes
  (row 3k, Q2022). The fullest card, card 0, peaked at 5,806 MiB against 5,764: 338 MiB free of 6,144 against 380.
  Every load started at the preset's context.
- **Clocks** ([ornith_lane/clocks.tsv](ornith_lane/clocks.tsv)): every card's busy SM clock median the same in all four
  loads (1,876.9 MHz, the mean of the nine) but card 1 in `new2`, one step lower (1,835 against 1,847; 1,875.6 mean).
  The decode gain is not the clocks.
- **The host** ([ornith_lane/memory.tsv](ornith_lane/memory.tsv)): 342 to 346 MiB in swap with each server up, 0 MiB
  written to swap during any decode request.

## How it ran

- **Rig 1:** nine P106-090 at stock clocks (1,911 MHz core and 4,004 MHz memory at most, 75 W), booted at 09:16 that
  morning. Before the first run: no llama process, 0 MiB on every card, 0 MiB of swap, 3,185 MiB available, no Xid line
  in the kernel log. Nothing else ran on the rig during the three runs; the deep lanes had one waiting ssh call each.
- **The builds:** both rig tarballs from the build machine (`TESTS=1`, sm_61 plus PTX), md5-checked on the way and on
  the rig: base `llama.cpp-20261215-357ead6d8-pascal-p106-v5-land-batch4.tar.gz` (1,920,165,317 B, md5
  `c6c3c45b68b3e117a1c495815d9c70c7`), candidate `llama.cpp-20261216-9db04e32e-pascal-p106-v5-b13338.tar.gz`
  (2,176,104,077 B, md5 `df24864cde66c3ef53f3b154680533fd`); the unpacked `llama-server` and `test-backend-ops` match
  the build machine's md5s. Neither had run on a rig before.
- **Flash-Next's agent check** ([run/launch_agent.sh](run/launch_agent.sh)): R263's launcher with one model and two
  binaries; `preset_agent.sh` takes one binary a call, so each run was its own call into one output folder, then one
  report over the four. The dry run wrote the same line for the two arms but the binary
  ([run/dry_lines.txt](run/dry_lines.txt)). Runs 09:34:41-10:00:56 (`ref`), -10:28:51 (`new`), -10:50:03 (`ref2`),
  -11:20:03 (`new2`); each server answered 315 to 317 s after its start.
- **Flint's and Ornith's deep lanes** ([run/r269_lane.sh](run/r269_lane.sh), R260's `r260.sh` with the preset a
  variable): the recorded agent text (sessions tagged `t1swift`), the RAM watchdog at its defaults, the card log every
  0.5 s. Each dry run printed two lines, the same but for the binary. Flint 11:20:50-12:13:47, the servers loaded in
  580, 581, 580, 580 and 581 s. Ornith 12:14:21-13:20:37, the servers loaded in 671, 671, 671, 672 and 672 s.
- **After (13:21):** no llama process, 0 MiB on every card (P8), 0 Xid lines, 34 MiB in swap and 3,191 MiB available,
  the run folders removed; both builds stay unpacked on the rig.

The runs, from the repository's root on a machine that runs only ssh (`B` the builds' folder on the rig, `MODELS` the
models' folder there):

```bash
# Flash-Next's agent check (WORK: a local folder with repo/, a git archive of this repository)
WORK=<work> RIG=<rig> MODELS=<models>/flash_next BUILDS=$B DRY=1 bash docs/data/2026-12-16_r269_b13338_rig1/run/launch_agent.sh
setsid -f nohup env WORK=<work> RIG=<rig> MODELS=<models>/flash_next BUILDS=$B \
  bash docs/data/2026-12-16_r269_b13338_rig1/run/launch_agent.sh >> <run.log> 2>&1 < /dev/null
# Flint, then Ornith (PRESET=release/ornith-v5/settings.env, MODEL=<Ornith-1.5-122B-N2P-N3P-valid1-headQ5_0.gguf>)
RIG=<rig> WORK=<a folder on the rig> OUT=<out> SSH="timeout 900 ssh" PRESET=release/flint-v5/settings.env \
  MODEL=<flint-near-q8-p065.gguf> TEXT_LOCAL=<proxy.jsonl.bodies.gz> \
  REF_BIN=$B/llama.cpp-20261215-357ead6d8-pascal-p106-v5-land-batch4/bin/llama-server \
  NEW_BIN=$B/llama.cpp-20261216-9db04e32e-pascal-p106-v5-b13338/bin/llama-server \
  STEP=start bash docs/data/2026-12-16_r269_b13338_rig1/run/r269_lane.sh
# then STEP=wait (SSH="timeout 10800 ssh") and STEP=collect with the same settings
```

The tables (Python 3's standard library only):

```bash
D=docs/data/2026-12-16_r269_b13338_rig1
bash $D/run/tables_agent.sh <work>/agent-b13338/out/agent $D/flash_agent
python3 -I $D/run/prompt_buckets.py <work>/agent-b13338/out/agent/res/turns.csv new,new2 ref,ref2 > $D/flash_agent/prompt_buckets.tsv
python3 -I $D/run/lane_tables.py <out-flint> --out-dir $D/flint_lane --model Flint
python3 -I $D/run/lane_mem.py <out-flint> --out-dir $D/flint_lane
python3 -I $D/run/lane_clocks.py <out-flint> --out-dir $D/flint_lane
# the same three for Ornith into $D/ornith_lane (--model Ornith); table.md and classes.tsv are the lanes' own output
```

## Files

| File | What |
|---|---|
| [flash_agent/classes.tsv](flash_agent/classes.tsv), [flash_agent/agent.tsv](flash_agent/agent.tsv) | Flash-Next: every run's agent figures and the class of the candidate against the base |
| [flash_agent/classes_ref_new.tsv](flash_agent/classes_ref_new.tsv), [flash_agent/agent_ref_new.tsv](flash_agent/agent_ref_new.tsv) | the same with the candidate's work held fixed |
| [flash_agent/steps.md](flash_agent/steps.md), [flash_agent/classes_steps.tsv](flash_agent/classes_steps.tsv) | ms a decode step by the request's middle context, per run, and the class |
| [flash_agent/same_prompts.tsv](flash_agent/same_prompts.tsv) | the turns all four runs read alike, their prompt seconds and class |
| [flash_agent/prompt_buckets.tsv](flash_agent/prompt_buckets.tsv) | prompt reading by request size, per run, and the class per size |
| [flash_agent/prompt_by_task.tsv](flash_agent/prompt_by_task.tsv) | prompt tokens and turns per task and run |
| [flash_agent/mem_cards.tsv](flash_agent/mem_cards.tsv), [flash_agent/mem_cards_diff.tsv](flash_agent/mem_cards_diff.tsv) | each card's MiB after the load and at the peak, per run, and the difference |
| [flash_agent/capped.tsv](flash_agent/capped.tsv) | tasks at a cap (none) |
| [flash_agent/compare.md](flash_agent/compare.md), [flash_agent/gonogo.md](flash_agent/gonogo.md), [flash_agent/report_table.md](flash_agent/report_table.md) | the agent check's own report |
| [flint_lane/lane.md](flint_lane/lane.md), [flint_lane/classes_step.tsv](flint_lane/classes_step.tsv) | Flint: the step per depth and request and the prompt read, each load by value, with the class; the host's memory |
| [flint_lane/steps.tsv](flint_lane/steps.tsv), [flint_lane/prompts.tsv](flint_lane/prompts.tsv), [flint_lane/memory.tsv](flint_lane/memory.tsv) | every timed request's step, every prompt read, the host per load |
| [flint_lane/mem_cards.tsv](flint_lane/mem_cards.tsv), [flint_lane/mem_diff.tsv](flint_lane/mem_diff.tsv) | each card's MiB after the load and at the peak, per load, and the difference |
| [flint_lane/clocks.tsv](flint_lane/clocks.tsv) | the cards' busy SM clocks per load |
| [flint_lane/table.md](flint_lane/table.md), [flint_lane/classes.tsv](flint_lane/classes.tsv), [flint_lane/requests.csv](flint_lane/requests.csv) | the deep lane's own tables, classes and requests (no recorded text) |
| [ornith_lane/](ornith_lane/) | Ornith: the same files as `flint_lane/` |
| [run/launch_agent.sh](run/launch_agent.sh), [run/tables_agent.sh](run/tables_agent.sh), [run/prompt_buckets.py](run/prompt_buckets.py), [run/dry_lines.txt](run/dry_lines.txt) | the agent check's launcher, tables and dry lines |
| [run/r269_lane.sh](run/r269_lane.sh), [run/lane_tables.py](run/lane_tables.py), [run/lane_mem.py](run/lane_mem.py), [run/lane_clocks.py](run/lane_clocks.py) | the deep lane's run and tables (the run scripts committed before the runs) |
