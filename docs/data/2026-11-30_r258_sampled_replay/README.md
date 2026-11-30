# Does a sampled Flash-Next reply repeat between loads? (R258, Q1937, 2026-11-30)

What this measured: whether Qwen3.8-Flash-Next with its MTP draft writes the same sampled reply for the same request
and seed in two loads of the same settings, and if not, why. Registry row [Q1937](../../../quants/experiments.md), the
rig half of C1196's reading ([note](../../research/notes/sampled_repeat.md)).

In R245's lane ([data](../2026-11-26_r245_flash_ratio2/README.md)) one sampled request at 3,328 tokens (temperature
1.0, top-p 0.95, top-k 20, seed 1002) parted between two loads after 19 equal tokens, although both loads had the same
history. C1196's reading ranks three causes:
1. **the card's top-k order at an exact tie:** the card's top-k hands over its candidates in an order that changes
   from call to call, so two candidates with exactly the same logit can swap places, and the draw then lands on the
   other one (`GGML_CUDA_TOP_K_SORT=1` sorts them; off in R245 and in the preset);
2. **a race where host work overlaps the cards' work** (four host switches overlap work);
3. **card memory read before anything writes it** (it would differ between loads, never within one).

**Result: R245's parting did not recur, and nothing varied between the four loads.** Every reply was the same in
every load, R245's parting request included: all four wrote `8b620a4c`, the reply five of R245's six loads on these
kernels wrote. The step dumps of the four loads are the same apart from the server's start time: 550 verify steps
each, the same drafts, tokens and probabilities (to 1e-5) at every step, greedy and sampled
([steps_cmp.tsv](steps_cmp.tsv)). So neither arm had anything to stop, and the replay does not tell the three causes
apart. Two things it does show:
- **At R245's parting token there is no tie** ([parting_step.md](parting_step.md)). The loads took ` a` (the target's
  probability 0.70404, the draft's 0.62363); R245's `r49a` took ` broken` (0.28876 and 0.36811). The draft proposed
  ` a` and the target had to keep it, so `r49a` parted because its draft drew another token or its numbers differed at
  or before that step, not because two equal logits swapped places (cause 1).
- **Ties are rare and small** ([ties.tsv](ties.tsv)). Among the target's 8 most probable tokens, 4 of 1,557 output rows
  have two equal probabilities (to 1e-5) at 0.001 or more, none at 0.01 or more, and in no row is the token taken one
  of an equal pair. Among the draft's candidates, 5 of 1,645 positions have an equal pair at 0.01 or more.

The parting is rare: at that request 1 of R245's 6 loads parted and none of these 4. The replay ran at stock clocks on
rig 1; R245 ran on the other rig with its clock profile. Whether the parting needs that profile (a rare wrong result
from an overclocked card, a fourth cause) is the next rig row, R260 (Q1937): this run's control on R245's rig with
its clock profile, about eight loads with the dump on.

The four extra rounds at 3,328 tokens did not run: the deep lane's client keeps each depth once
(`bench/deep_lane/deep_client.py` sorts the depths as a set), so every load sent the 8 requests of R245's history up to
and including the parting request, 2 of them sampled. The comparison within one load needs those rounds; the comparison
between loads, which is the one that decides, ran in full.

**What this means for checks now:** in 4 loads of one setting every sampled reply, every draft and every probability
repeated, so a lane's sampled figures and an agent check's turns compared the same text here. R245's one parting stays
unexplained and rare; `GGML_CUDA_TOP_K_SORT=1` would not have prevented it (no tie at that token), so no preset change
follows from this row.

## How it ran

Rig 1 at stock clocks, 2026-11-30 20:08–20:36, R245's build (fork
[`eee615cdb`](https://github.com/Cinderella-Man/miner-llama/tree/eee615cdb), `llama-server` md5
`2727faf28b5b34dfe42399a9d431da67`) and R245's preset file (public `602ba0cf`, `_NSM=10`, `_MIN_RATIO=0.5`) on nine
P106-090 cards. R245 ran on the other rig with its clock profile; the replay compares text, not speed, so the clocks do
not enter it. The deep lane ([bench/deep_lane](../../../bench/deep_lane/README.md)) ran unchanged:
- **Requests per load** (`DEPTHS="0 3328 3328 3328 3328 3328"`, 256 tokens each, end of text ignored): the client's
  warm-up; at depth 0 two greedy passes and a sampled request (seed 1001); then five rounds at 3,328 tokens, each a
  prime, two greedy passes and a sampled request (seeds 1002 to 1006). The first round is R245's parting request at
  R245's history.
- **The step dump** (`LLAMA_SPEC_DUMP`) on every load: one line per verify step with the draft's tokens and its
  candidates' probabilities, the tokens taken and the target's 8 most probable tokens with their probabilities at
  temperature 1, rounded to 1e-5. It adds a host copy a step, so this run's timings are not speed figures.
- **Arms:** `c`, R245's control; `t`, `c` with `GGML_CUDA_TOP_K_SORT=1` (cause 1 off); `s`, `c` with
  `LLAMA_VERIFY_PREPARE`, `LLAMA_MTP_CATCHUP_OVERLAP`, `LLAMA_SERVER_YIELD` and `LLAMA_DRAFT_PREFETCH` at 0 (the host
  part of cause 2 off). Loads `ca ta sa cb`, no warm-up load.

## Files

| File | What it holds |
|---|---|
| [requests.csv](requests.csv) | the deep lane's requests, every load (the timings carry the dump's host copy: not speed figures) |
| [replies.tsv](replies.tsv) | each load's k-th reply against `ca`'s (`run/replies_k.py`): ids md5, first differing token, draft counts |
| [steps_cmp.tsv](steps_cmp.tsv) | `run/dump_cmp.py` for `ca` against `cb`, `ta` and `sa`: steps paired, compared, first differing numbers and tokens |
| [ties.tsv](ties.tsv) | rows of load `ca`'s dump with two equal probabilities, by the size of the equal value |
| [parting_step.md](parting_step.md) | the two verify steps around R245's parting token, with the draft's and the target's probabilities |
| [run/r258.sh](run/r258.sh) | the run: the deep lane with the arms and the step dump (its header plans five rounds at 3,328 tokens; the client ran that depth once) |
| [run/dump_cmp.py](run/dump_cmp.py) | pairs two loads' verify steps (same position, last token and draft): the first differing numbers and tokens, ties |
| [run/replies_k.py](run/replies_k.py) | each load's k-th request against the control load's k-th (for depths that repeat, where R69's `replies.py` pairs by depth) |

## Commands

```bash
# from the root of a snapshot of public v5, on the machine that drives the rig
git show 602ba0cf:release/flash-next-v5/settings.env > settings_r245.env
export RIG=rig WORK=/var/tmp/r258 PRESET=$PWD/settings_r245.env BIN=<R245's llama-server on the rig> \
  MODEL=<Swift GSQ-RCO Q2_0's first shard on the rig> MODEL_DRAFT=<the MTP draft on the rig> \
  TEXT_LOCAL=<the release check's proxy.jsonl.bodies.gz>
STEP=dry bash docs/data/2026-11-30_r258_sampled_replay/run/r258.sh
STEP=start bash docs/data/2026-11-30_r258_sampled_replay/run/r258.sh
STEP=wait bash docs/data/2026-11-30_r258_sampled_replay/run/r258.sh
STEP=collect OUT=<folder> bash docs/data/2026-11-30_r258_sampled_replay/run/r258.sh
# the tables, where OUT is
python3 -I docs/data/2026-11-30_r258_sampled_replay/run/replies_k.py OUT --control-load ca --loads ca,ta,sa,cb > replies.tsv
python3 -I docs/data/2026-11-30_r258_sampled_replay/run/dump_cmp.py OUT/dump_c.jsonl@0 OUT/dump_c.jsonl@1 \
  --labels OUT/requests.csv:ca OUT/requests.csv:cb --tsv cmp_ca_cb.tsv
python3 -I docs/data/2026-11-30_r258_sampled_replay/run/dump_cmp.py OUT/dump_c.jsonl@0 OUT/dump_t.jsonl \
  --labels OUT/requests.csv:ca OUT/requests.csv:ta --tsv cmp_ca_ta.tsv
python3 -I docs/data/2026-11-30_r258_sampled_replay/run/dump_cmp.py OUT/dump_c.jsonl@0 OUT/dump_s.jsonl \
  --labels OUT/requests.csv:ca OUT/requests.csv:sa --tsv cmp_ca_sa.tsv
# steps_cmp.tsv: the three cmp_*.tsv with a first column naming the pair; ties.tsv: dump_cmp.py's tie counts by size
# (the "ties in A" line), from load ca's dump; parting_step.md: load ca's steps at tokens 17 and 19 of request 6
```

## Provenance and licence

Measured by this project on its own rig; the tables and scripts are this repository's. The prompts are cut from this
project's own recorded agent sessions (the v3.0 release check), sent as token ids; their text is not reproduced here.
The model is UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, under the makers' licences.
