# Why one sampled reply did not repeat between two loads (C1196, Q1937, 2026-11-30)

In R245's deep lane ([data](../../data/2026-11-26_r245_flash_ratio2/README.md)) Qwen3.8-Flash-Next with the MTP draft
wrote one sampled reply that did not repeat. Load `r49a`'s sampled request at 3,328 tokens (the preset's sampler:
temperature 1.0, top-p 0.95, top-k 20, seed 1002) parted from load `r49b`'s after 19 equal tokens, although both loads
ran the same build, the same settings and the same kernels at that depth. Every greedy reply and every prime repeated.
If sampled replies can differ between loads of one setting, a lane's sampled figures and an agent check's turns do not
always compare the same text.

This note is the reading half of registry row [Q1937](../../../quants/experiments.md): the fork at
[`eee615cdb`](https://github.com/Cinderella-Man/miner-llama/tree/eee615cdb) (R245's build) read for everything in a
sampled request with the MTP draft that can depend on timing or on state left by an earlier request. Nothing was built
or run. The rig replay that tests the candidates is R258 (below; its result in "The replay's result").

**Result of the reading:** the random draws are seeded afresh by every request, and every earlier request of the two
loads was the same, so the parting needs something that varies from run to run. One such mechanism is in this build
and was off in R245: the card's top-k hands its candidates over in an order that changes from call to call
(`GGML_CUDA_TOP_K_SORT=1` fixes it, C985). At top-p 0.95 the order is sorted again before the draw, so it can part two
runs only where two candidates have exactly the same logit. The reading found no race in the overlapped steps and no
sum whose order varies, but cannot rule out either. The replay compares the numbers of every step between loads, so it
tells the three apart even if no reply parts.

## What the two loads had in common

From R245's records ([requests.csv](../../data/2026-11-26_r245_flash_ratio2/requests.csv) and the server logs):
- **The same history.** Every request before the parting one had the same token ids, the same cached and re-read
  tokens and the same draft counts in both loads (and in `ca`, `cb` and `r45a`, which ran the same kernels there). The
  parting request itself restored the same checkpoint in both loads: 3,324 tokens cached, 4 read. Its draft counts
  then differ (175 of 240 accepted against 177 of 233) because its reply differs.
- **The same server log, apart from timing.** With the numbers masked, the logs of `r49a` and `r49b` differ only in
  timings and in the keep-alive's counts of blocks ended by their timeout. The keep-alive's other counters (evaluations
  run kernel by kernel, stops) are equal in `ca`, `cb`, `r49a` and `r49b` through the seventh request and first differ
  at the eighth, the parting one, as a reply with other steps makes them.

So the parting came from something that differs between two runs of the same request with the same history.

## How a sampled step draws

With `-bs` (sampling on the cards), `--spec-type draft-mtp --spec-draft-n-max 3` and
`--spec-draft-sampling probabilistic`:
1. **The draft.** The draft's head gives each pass its logits; the card takes their top 10 (the draft context's own
   chain, `common/speculative.cpp:2488-2501`); the host sorts those by logit and draws one with temperature 1.0 from
   the draft's own generator (`common/speculative.cpp:3322`, chain `top-k 10 -> temperature -> dist`, built by
   `spec_retune` at `:485-520`). The draft's probabilities of the 10 go with the token.
2. **The verify pass.** On the cards each output row runs the target's chain `top-k 20 -> top-p 0.95 -> temperature
   -> dist`. The top-k (`src/llama-sampler.cpp:1586`) returns 20 candidates; top-p sorts them by logit (an argsort,
   `:1795`); dist draws one with a uniform number the host sets for the row (`:1350-1374`).
3. **The acceptance** on the host (`common/sampling.cpp:950-1072`): a drafted token stays when its target probability
   p is at least its draft probability q, or when a uniform from the sampler's own generator falls below p/q (`:1013`);
   otherwise a token is drawn from what p has above q (`:1041`), and the step ends.

## The candidates, ranked

| Rank | Candidate | Where (`eee615cdb`) | Could it part two loads after 19 equal tokens? | What the replay shows |
|---:|---|---|---|---|
| 1 | **The order of the card's top-k at exact ties** | `ggml/src/ggml-cuda/top-k.cu:211`: the radix top-k writes each candidate above its threshold at the slot an `atomicAdd` hands out, so their order follows the order the warps reach that counter; `:323-388`: `GGML_CUDA_TOP_K_SORT=1` (C985, Q1718, off by default, not in R245's line) sorts them, ties by column | Yes, but only at a tie. The vocabulary rows go to the radix path (`top_k_pick`, `:408`: CUDA 12's CUB predates the DeviceTopK version the fork accepts, and rows over 4,096 columns take no argsort path). Both chains sort before the draw: the target's top-p argsort and the draft's host top-k (`src/llama-sampler.cpp:335`). Neither orders equal logits by anything but the order they arrive in, so where two candidates have exactly the same logit their order is the top-k's, and the uniform maps to one or the other. A run of 19 equal tokens and then another token fits a tie met at step 19 | The step dumps carry no differing number; the first step whose tokens differ has two equal probabilities among its candidates, and the token drawn is one of them. The arm with `GGML_CUDA_TOP_K_SORT=1` never parts. The dumps also count how often two candidates tie |
| 2 | **A race where host work or one card's work overlaps another's** | `LLAMA_VERIFY_PREPARE=2` (`src/llama-context.cpp:4897-4905`: the verify pass's inputs prepared and uploaded while the last drafting pass runs, the late token ids set before the inputs that read them); `LLAMA_MTP_CATCHUP_OVERLAP=1` (`common/speculative.cpp:2429-2433`: the draft reads the target's hidden rows from the half of a buffer the target's next call does not write); `GGML_CUDA_HOP_STAGED=1`'s pinned host ring between cards; `LLAMA_QSA_KPOOL_STAGE=1`'s uploads | Yes, if one ever reads before the write it waits for: one step would compute on stale inputs. The reading found every such read ordered after its write. In R245 all 90 greedy requests repeated their reply and draft counts between the two loads of each arm, so such a race is rare if it exists | Some step's numbers differ between loads (and between repeats in one load) with equal tokens and an equal draft; the arm with the four overlapping host switches off stays equal |
| 3 | **State a load starts with** | Card memory a kernel reads before anything writes it (C1158, Q1891: 4,122 such reads in `mul_mat_vec_q`, `mul_mat_q` and the k-column kernel, est. padding that reaches no output) | Only if such memory reached an output: it differs between loads and stays the same within one, so the numbers would differ between loads from some step on, greedy ones included | Numbers differ between loads but never between repeats in one load |

**Ruled out by reading:**
- **The random draws and their seeds.** Every request builds its target sampler from the request's seed
  (`tools/server/server-context.cpp:3473`); the acceptance's generator is seeded from it (`common/sampling.cpp:470`);
  the card's draws restart from the sampler's own generator at each verify pass (`src/llama-sampler.cpp:1443`). The
  draft's sampler is rebuilt for a new temperature or seed (`common/speculative.cpp:504-519`) and reset at each
  request's start (`:2820-2822`). The same seed and the same history give the same draws.
- **`LLAMA_DRAFT_PREFETCH=1`** only asks the kernel to read pages ahead (`madvise`); the n-gram rows read are the same
  bytes (`src/llama-draft-prefetch.h:3-13`).
- **`LLAMA_SERVER_YIELD=2`** only changes when the server's worker thread may answer reads; the work runs on the
  server's own thread either way and no completion is taken during a yield (`tools/server/server-context.cpp:2114-2127`).
- **The keep-alive** (`GGML_CUDA_KEEPALIVE`, `_EAGER`): a block that polls a word on its own low-priority stream; it
  changes clocks and timing, never data (`ggml/src/ggml-cuda/keepalive-policy.h:1-11`).
- **Sums whose order varies:** the CUDA backend has no floating-point `atomicAdd`; the sparse attention lists the kept
  cells in cache order and merges its splits in split order, an atomic only choosing which block merges
  (`fattn-sparse-pascal-impl.cuh:11-12`, `:476-490`); the QSA indexer's top-k only builds a mask, so its order does not
  matter (`src/models/qwen4exp.cpp:1276-1288`). The persistent MoE kernel is built for Flint's shapes only.
- **The draft's shortlist and the cache:** both follow the history, which was the same in both loads.

## What this means for checks now

- **Greedy replies repeat** between loads of one setting: an argmax does not depend on the candidates' order. R245's
  greedy replies and draft counts did.
- **A sampled reply that parts once stays parted for the rest of the load.** The draft's shortlist
  (`LLAMA_DRAFT_SHORTLIST`) gains the tokens of every reply (`common/speculative.cpp:2937-2945`, `:3190`), and with
  probabilistic acceptance the reply for a fixed seed depends on what the draft proposes. That is the likely reason
  `r49a`'s reply at 3,584 tokens parted too (after 139 equal tokens). In an agent check, one parted turn changes every
  later turn's text.
- **The same sampled request twice in one load is not a clean repeat**, even if nothing varies between runs: the first
  run's new tokens join the shortlist, so the second drafts from another head and can write another reply for the same
  seed. Repeats are compared between loads with the same history, or at equal drafts.

## The replay: R258 (rig 1 row 8e)

About 30 minutes on either rig with R245's build (fork `eee615cdb`, `llama-server` md5
`2727faf28b5b34dfe42399a9d431da67`, on rig 2 since R245) and R245's preset file (public `602ba0cf`, `_NSM=10`,
`_MIN_RATIO=0.5`). It uses the deep lane ([bench/deep_lane](../../../bench/deep_lane/README.md)) unchanged, from a
snapshot of public `v5`, as R245's `run/r245.sh` did:
- **Requests:** `DEPTHS="0 3328 3328 3328 3328 3328"`. Each load repeats R245's history up to its parting request
  (the warm-up, depth 0's two greedy passes and its sampled request with seed 1001, then 3,328 tokens' prime and two
  greedy passes), then that request (seed 1002), then four more rounds at 3,328 tokens (prime, two greedy passes and a
  sampled request with seeds 1003 to 1006).
- **The step dump on every load:** `LLAMA_SPEC_DUMP` writes one line per verify step: the draft's tokens and its
  candidates' probabilities, the tokens taken and the target's 8 most probable tokens with their probabilities at
  temperature 1 (to 1e-5). Fetching those rows adds a host copy to each step, so the row measures text, not speed.
- **Arms:** `c`, R245's control; `t`, the control with `GGML_CUDA_TOP_K_SORT=1` (candidate 1 off); `s`, the control
  with the four host switches that overlap work set to 0 (candidate 2's host part off). Each server log shows the
  switch: `t`'s prints `GGML_CUDA_TOP_K_SORT=1`, `s`'s prints none of `LLAMA_VERIFY_PREPARE=2`,
  `LLAMA_MTP_CATCHUP_OVERLAP`, `LLAMA_SERVER_YIELD=2` and `LLAMA_DRAFT_PREFETCH`.
- **Loads:** `ca ta sa cb`, no warm-up load. R245's loads took 224 s to start and about 3 minutes of requests, so four
  take about 29 minutes.

```bash
# from the root of a snapshot of public v5, on the machine that drives the rig; RIG, BIN, MODEL, MODEL_DRAFT and
# TEXT_LOCAL as in R245's run/r245.sh (TEXT_LOCAL: the same recorded agent text, so the prompts are R245's)
git show 602ba0cf:release/flash-next-v5/settings.env > settings_r245.env
export RIG WORK=${WORK:-/tmp/r258} BIN MODEL MODEL_DRAFT TEXT_LOCAL PRESET=$PWD/settings_r245.env DRAFT=on \
  TAG='^t1swift/' SAMPLER_PASS=1 N_PREDICT=256 KEEP_REPLY=1 DEPTHS="0 3328 3328 3328 3328 3328" WARM=0 \
  ENV_ADD="LLAMA_SPEC_DUMP_NGRAM=0" ARMS="c t s" \
  ARM_ENV_c="LLAMA_SPEC_DUMP=$WORK/out/dump_c.jsonl" \
  ARM_ENV_t="GGML_CUDA_TOP_K_SORT=1 LLAMA_SPEC_DUMP=$WORK/out/dump_t.jsonl" \
  ARM_ENV_s="LLAMA_VERIFY_PREPARE=0 LLAMA_MTP_CATCHUP_OVERLAP=0 LLAMA_SERVER_YIELD=0 LLAMA_DRAFT_PREFETCH=0 LLAMA_SPEC_DUMP=$WORK/out/dump_s.jsonl" \
  LOADS="ca:c ta:t sa:s cb:c"
DRY=1 bash bench/deep_lane/remote.sh start   # four server lines: c's is R245's control line plus the two dump settings
bash bench/deep_lane/remote.sh start && bash bench/deep_lane/remote.sh wait
OUT=<folder> bash bench/deep_lane/remote.sh collect
```

An arm's settings follow the preset's in the server's environment, so its `=0` values win; every one of the four
switches reads 0 as off.

**Checks before reading:** the prompts are R245's (`prompt_md5` at depth 0 `5ffc9d085fa9255c8e0e0fa63559482a`, the
3,328-token prime `7d5c1ea6048644b6249f0ae9851e0cf6`, the 3,328-token requests `a371e296b437905fe44b74dc52097e0d`); the
first sampled request at 3,328 tokens is R245's parting one, whose reply was `8b620a4c` (ids md5) in `ca`, `cb`, `r45a`,
`r45b` and `r49b` and `7f751ff9` in `r49a`.

**Reading** (table scripts on the laptop):
- **Replies:** pair the k-th request of each load (kind, pass, ids md5, draft counts) from `requests.csv`.
- **Numbers:** a small script walks two loads' dump lines in order, pairs the steps with the same position, last
  token and draft, and reports the first pair whose probabilities differ and the first whose tokens differ. It also
  counts the rows where two of the target's 8 probabilities, or two of the draft's candidates' probabilities, are equal.
  Within one load, the greedy second passes of the five rounds at 3,328 tokens read the same prompt, so their steps
  with equal drafts pair up the same way.
- **Verdict:**
  - numbers equal everywhere and a reply parts at a tie (and never in `t`): candidate 1;
  - numbers differ between loads and between rounds in one load: candidate 2, and `s` staying equal names the host
    switches;
  - numbers differ between loads but never within one: candidate 3;
  - numbers and ties equal and a reply still parts: the draws differ after all, against this reading;
  - nothing parts and no step differs: R245's parting did not recur in 4 loads with 6 sampled requests each. The
    tie count then says how often candidate 1 could strike.

## The replay's result (R258, 2026-11-30)

Rig 1 at stock clocks, 20:08–20:36, four loads `ca ta sa cb`
([data](../../data/2026-11-30_r258_sampled_replay/README.md)). The prompts were R245's (all three md5s above).

- **Nothing parted, and nothing varied.** Every reply was the same in all four loads; the parting request wrote
  `8b620a4c`, as five of R245's six loads on these kernels did. The four step dumps are the same apart from the
  server's start time: 550 verify steps each, the same drafts, tokens and probabilities to 1e-5, greedy and sampled.
  So no arm had anything to stop, and the run cannot rank the three candidates against each other. By the verdict
  rules above it is the last case: the parting did not recur in 4 loads, here with 2 sampled requests each.
- **R245's parting token had no tie.** The step that wrote token 19 drafted ` a` with the draft's probability 0.62363
  and the target's 0.70404 (0.709 after top-p), so the target kept it for certain. `r49a`'s ` broken` had 0.36811 and
  0.28876. For `r49a` to take it, its draft drew ` broken` or a probability there differed far beyond rounding; two
  equal logits swapping places (candidate 1) cannot do that here, because both chains sort their candidates by logit
  on the host and these two logits are far apart. `GGML_CUDA_TOP_K_SORT=1` would not have prevented this parting, so
  no preset change follows.
- **Ties are rare and small.** Among the target's 8 most probable tokens, 4 of 1,557 output rows have two probabilities
  equal to 1e-5 at 0.001 or more, none at 0.01 or more, and in no row is the token taken one of an equal pair; among
  the draft's candidates 5 of 1,645 positions have an equal pair at 0.01 or more. Candidate 1 can strike, but seldom.
- **The design's four extra rounds did not run.** `bench/deep_lane/deep_client.py` keeps each depth once (it sorts the
  depths as a set), so each load sent R245's 8 requests up to and including the parting one. The comparison between
  loads ran in full; the one within a load (candidate 3 against 2) did not.
- **A fourth candidate.** R245 ran on the other rig with its tuned clock profile; this replay ran at stock. A rare wrong
  result from an overclocked card would differ between loads and within one, at random, and would show in a dump as
  one step whose numbers differ. At that request the parting is rare (1 of R245's 6 loads, none of these 4), so a
  replay under R245's conditions needs more loads: R261 (rig row, Q1937) repeats this run's control on R245's rig with
  its clock profile, about eight loads with the dump on.

**For checks now:** in four loads of one setting every sampled reply, draft and probability repeated, so a lane's
sampled figures and an agent check's turns compared the same text. R245's parting stays rare and unexplained.
