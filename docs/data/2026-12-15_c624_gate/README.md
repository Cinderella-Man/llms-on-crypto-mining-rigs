# Two draft windows in flight: how often the next window could start early (C624's gate, 2026-12-15)

Registry row [Q1109](../../../quants/experiments.md) (C624: window lookahead for the MTP draft), the offline gate that
decides whether the code is written. CPU only, on data already recorded; no model was loaded and no card was used.

Flash-Next decodes on nine cards split by layers, and with the MTP draft each step is one window: the last token plus
three drafted tokens, passed through the cards one after another. While the last cards work on a window, the first
cards wait. With two windows in flight, the first card starts the next window on a guess as soon as it is done with
the current one. The guess is that all three drafts are kept and that the main model's own next token (the bonus
token) equals the draft's fourth token, which the draft can chain past its window. If the guess fails, the started
window is thrown away. This folder counts how often the guess would have held, on recorded agent text, per request,
over whole agent sessions and by context depth. The gate's rule (Q1109): 10 % or more of steps opens the code row;
below it, the row is parked with that number.

## Result

- **The guess would hold on 52.74 % of steps** (2,301 of 4,363 verify steps, 66 requests): FN80's load drafting 4
  tokens on the 66 recorded requests of one agent session, where n_acc ≥ 4 is the event itself (the first three drafts
  kept and the fourth kept under the same acceptance test, so it is the 3-token window's bonus token). **The gate
  passes: C624's code row opens.** No request of the 66 is below 10 %:

  | Load | Drafts | Requests | Verify steps | All three kept | The event | Its share |
  |---|---:|---:|---:|---:|---:|---:|
  | fn80-d4 | 4 | 66 | 4,363 | 2,714 | 2,301 | **52.74 %** |
  | fn80-d5 | 5 | 66 | 4,487 | 2,720 | 2,346 | 52.28 % |
  | fn80-d6 | 6 | 66 | 3,537 | 2,180 | 1,842 | 52.08 % |
  | fn80-d7 | 7 | 66 | 3,278 | 1,862 | 1,554 | 47.41 % |

  Per request (fn80-d4, the 65 requests with 10 or more steps): minimum 15.79 %, lower quartile 46.15 %, median
  57.89 %, upper quartile 69.23 %, maximum 94.12 %. The 7-token load's text is harder for the draft (FN80 found the
  same: cut to 3 tokens on its own steps it keeps fewer).
- **Over whole agent sessions on the v5 line the estimate is 53.93 %** (156 task sessions, 121,504 verify steps). The
  agent check's counters give only "all three drafts kept" per task: 77,197 of 121,504 steps, 63.53 %. Times the
  fourth draft's conditional rate from FN80's loads drafting 4 to 7 tokens, P(fourth kept | first three kept) =
  8,043 / 9,476 = 0.8488, that is est. 53.93 %. Per task session (est.): minimum 39.74 %, lower quartile 51.97 %, median
  56.95 %, upper quartile 59.96 %, maximum 70.35 %; none below 10 %. Per arm:

  | Arm (agent check, 12 bug-fix tasks) | Verify steps | All three kept | Share | The event, est. |
  |---|---:|---:|---:|---:|
  | R247 `pre` | 9,746 | 6,050 | 62.08 % | 52.69 % |
  | R247 `c05` | 9,749 | 6,330 | 64.93 % | 55.11 % |
  | R247 `pre2` | 12,835 | 7,953 | 61.96 % | 52.59 % |
  | R247 `c052` | 12,898 | 7,911 | 61.34 % | 52.06 % |
  | hop speed-up `c4` | 9,138 | 6,051 | 66.22 % | 56.20 % |
  | hop speed-up `c42` | 10,100 | 6,604 | 65.39 % | 55.50 % |
  | hop speed-up `pre` (ring) | 6,637 | 4,211 | 63.45 % | 53.85 % |
  | hop speed-up `pre2` (ring) | 8,105 | 5,115 | 63.11 % | 53.57 % |
  | hop speed-up `mbd` | 7,787 | 5,198 | 66.75 % | 56.66 % |
  | hop speed-up `mbd2` | 5,718 | 3,626 | 63.41 % | 53.82 % |
  | hop speed-up `pre` (mailbox) | 14,547 | 8,718 | 59.93 % | 50.87 % |
  | hop speed-up `pre2` (mailbox) | 6,571 | 4,238 | 64.50 % | 54.74 % |
  | C1118 `mbdnew` | 7,673 | 5,192 | 67.67 % | 57.43 % |
  | all | 121,504 | 77,197 | 63.53 % | 53.93 % |

- **By context depth the share barely moves** (fn80-d4): 56.74 % of 631 steps below 4,096 tokens, 51.75 % of 3,349
  steps at 4,096-8,191, 54.83 % of 383 steps at 8,192-16,383. The recorded session never passes 16,384 tokens.
- **On the deep lane's short replies it is lower, est. 39.04 %** (R258, the v5 preset on nine P106s, prompts cut from
  recorded agent text at 0 and 3,328 tokens, 256-token replies): all three kept on 253 of 550 steps, 46.00 % (44.83 %
  of 377 greedy steps, 48.55 % of 173 sampled ones), times 0.8488.
- **A wrong guess is almost as common as a right one when every window is guessed**, which is what sank Q550's
  one-token form (Q593: ~372 ms a wrong guess, 1.6× slower). On fn80-d4, guessing on every step holds on 52.74 % and
  throws a window away on 46.89 %. Guessing only when the draft's own probability of its chain of four tokens reaches a
  floor trades held windows for fewer misses:

  | Floor | Tried | Held | Missed | Held of tried | Guessing pays if a miss costs less than this many hits' savings |
  |---:|---:|---:|---:|---:|---:|
  | 0 | 99.63 % | 52.74 % | 46.89 % | 52.93 % | 1.1246 |
  | 0.05 | 82.90 % | 50.93 % | 31.97 % | 61.43 % | 1.5928 |
  | 0.1 | 76.97 % | 49.39 % | 27.57 % | 64.18 % | 1.7914 |
  | 0.2 | 69.88 % | 47.60 % | 22.28 % | 68.12 % | 2.1368 |
  | 0.3 | 64.20 % | 45.73 % | 18.47 % | 71.22 % | 2.4752 |
  | 0.5 | 55.03 % | 42.15 % | 12.88 % | 76.59 % | 3.2722 |

  The last column is held over missed steps. So C624 pays only where a thrown-away window costs the token's path little:
  its work runs on cards that would otherwise wait, and it is dropped at the next card rather than finished, or held
  back by a floor.
- **Strata's 7 % and 14 % counted something narrower.** In the Strata study its two windows in flight tried a guess on
  only 8 of 55 and 16 of 51 windows (its own confidence gate, theta 0.20, on its test text), and 4 and 7 of them held,
  about half of those tried. Here every window counts, on agent text with the fork's MTP draft, and about half of all
  guesses hold as well.

The full tables (per load, per temperature, per request, by depth, the chain by draft position, the floors and the
sessions) are in [tables.md](tables.md).

## Files

| File | What it holds |
|---|---|
| [tables.md](tables.md) | every table, as the script printed it |
| [loads.tsv](loads.tsv) | per load: drafts, requests, verify steps, steps cut short at a reply's end, temperatures, all-three-kept steps, event steps and shares |
| [requests.tsv](requests.tsv) | per request: its prompt length, first position, steps, all-three-kept and event steps |
| [depth.tsv](depth.tsv) | per load and context-depth band |
| [position.tsv](position.tsv) | per load and draft position j: steps keeping at least j drafts, and the conditional rate on j − 1 |
| [floors.tsv](floors.tsv) | per load drafting 4 or more and floor: tried, held and missed steps |
| [sessions.tsv](sessions.tsv) | per agent-check task: turns, generated tokens, success, verify steps, drafted tokens, kept at positions 1 to 3 |
| [steps/](steps/) | the six dumps cut to the fields the script reads (drafted tokens, kept count, position, request, the drafter's probability of each drafted token), gzip, ~0.5 MB |
| [run/c624_gate.py](run/c624_gate.py) | the count (Python 3 standard library) |
| [run/run.sh](run/run.sh) | the command that ran it, sources from the environment |

## Commands

Run on recorded data with `python3 -I` (standard library only):

```bash
FN80=<FN80's dump folder> R258=<R258's dump_t.jsonl.gz> R247=<R247's agent/res> HOP=<the hop speed-up run folder> \
  C1118=<C1118's agent/res> OUT=docs/data/2026-12-15_c624_gate SLIM=docs/data/2026-12-15_c624_gate/steps \
  bash docs/data/2026-12-15_c624_gate/run/run.sh
```

From the published step files instead of the raw dumps (the agent-check folders are still needed for the sessions
table); it gives the same tables:

```bash
SLIM_IN=docs/data/2026-12-15_c624_gate/steps R247=... HOP=... C1118=... OUT=/tmp/c624 \
  bash docs/data/2026-12-15_c624_gate/run/run.sh
```

The event's definition in the script: in a dump drafting 4 or more tokens, a step with n_acc ≥ 4. In a dump drafting 3
tokens and in the agent check's counters (`spec_decode_num_accepted_tokens_per_pos_total{position="2"}` over
`spec_decode_num_drafts_total`, after minus before each task), all three kept is the event's upper bound, and the
estimate multiplies it by the conditional rate of the loads given with `--cond`. Steps whose draft was cut short at a
reply's end count as steps without the event. The floor's chain probability multiplies the drafter's probability of
each of its first four drafted tokens; a drafted token outside the dump's top 3 takes the third candidate's
probability, an upper bound.

## Provenance and licence

- **FN80** ([data](../2026-11-11_fn80_fn81_draft_yield/README.md)): `pascal-p106-v4` `08634ce00`, the v3 release
  preset's line with probabilistic verification (temperature 1.0, top-p 0.95, top-k 20, the MTP draft with its
  vocabulary shortlist: the v5 preset's draft and sampling settings), drafts of 3 to 7 tokens, on three newer cards of a
  build machine (acceptance does not depend on the card). The 66 requests are the v3 release check's recording of one
  agent-check session (`t1swift`). Each length ran two loads that wrote the same replies and the same counts; the
  first load of each length is used here, and the second gives the same counts in every table.
- **R258** ([data](../2026-11-30_r258_sampled_replay/README.md)): `eee615cdb` (the v5 b12674 candidate), R245's v5
  preset file on nine P106-090s, the deep lane; arm `t`, one of four loads with the same 550 steps.
- **The agent checks**, nine P106-090s, the 12 bug-fix tasks of [bench/agent_check](../../../bench/agent_check/README.md):
  R247 ([data](../2026-11-30_r247_flash_ratio045_agent/README.md), `eee615cdb`, the v5 preset against a sparse-attention
  ratio of 0.45), the hop speed-up's ring and mailbox pairs ([data](../2026-11-28_hop_speedup/README.md)) and C1118's
  `mbdnew` on the b12723 candidate `caf27fdae` ([data](../2026-11-30_c1118_flash_agent_b12723/README.md)). Every arm
  drafts 3 tokens with the same draft and sampling settings; the arms differ in hops and attention kernels only.
- The model is UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next with its MTP draft, under the makers' licences.
  The agent check's tasks are from Exercism's tracks under the MIT licence. The step files hold token ids, counts and
  probabilities, no text. Raw dumps and server logs are not published. The tables and scripts are this repository's,
  under its licence.
