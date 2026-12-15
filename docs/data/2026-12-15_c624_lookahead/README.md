# Two draft windows in one call: the MTP lookahead for Flash-Next (C624)

Registry: [Q1109](../../../quants/experiments.md) (its offline gate: [2026-12-15_c624_gate](../2026-12-15_c624_gate/README.md)).
Date: 2026-12-15. Builds and checks on a build machine with three RTX 3090 cards. Correctness and counts only: nothing
here is timed.

**Miner Llama can now verify the next draft window before the current one has been judged, behind
`LLAMA_SPEC_LOOKAHEAD` (off by default).** The new state flag that makes a missed guess cheap passes its test on the 14
models that roll back by snapshots or by replay in the recurrent memory (DeepSeek V4's cache keeps its own rollback and
is left out). On Flash-Next's v5 preset (three RTX 3090 cards, the P106's
code paths forced) both greedy replies are the same 256 token ids with the switch as without, with replay unset and set.
With the default floor (0.2), 47 of the coding reply's 53 steps verified a guessed second window and 28 of those
guesses held; the reply took 53 passes through the cards instead of 79. The prose reply took 74 instead of 90, with 18
of 53 guesses held. Whether that is faster on nine P106s depends on what the second window adds to a call, which only a
rig can measure: est. it pays on the coding reply if the second window adds less than ~55 ms to a call, and on the
prose one only below ~19 ms (R265).

## How it works

Flash-Next decodes on nine cards split by layers. With the MTP draft each step verifies one window: the last token plus
three drafted tokens, passed through the cards one after another, so while the last cards work the first ones wait.
The offline gate found that on 52.74 % of steps all three drafts are kept and the main model's next token (the bonus
token) is the draft's own fourth token. On those steps the next window could have started early.

- **The draft chains on.** With the switch, the MTP draft drafts seven tokens instead of three: the window's three, the
  guessed bonus token, and the next window's three.
- **A guess only when the draft is sure.** When the drafter's probability of its first four tokens, multiplied, reaches
  the floor (`LLAMA_SPEC_LOOKAHEAD_FLOOR`, 0.2 by default), the step verifies all seven drafts in one call. The call is
  cut into two micro-batches of four. llama.cpp sends a call's micro-batches through the cards one after another
  without waiting for the first to finish, so the second window starts on the first card while the first window is
  still on the later cards. That gives two windows in flight. Below the floor, the step verifies the first three drafts,
  as without the switch. The gate's table puts the floor at 0.2: guesses on 69.88 % of steps, holding on 47.60 % and
  missing on 22.28 %.
- **A hit** (four or more drafts kept): the second window has been verified in the same call, and the step keeps up to
  eight tokens.
- **A miss** (three or fewer kept) must cost little; the one-token pipelined form lost 1.6× to its misses (Q593). Inside
  the call, at the cut, each card stores the sequence's recurrent state behind the first micro-batch's work (Miner
  Llama's in-call fill, C217). The store now includes the first window's rollback rows (the new state flag
  `LLAMA_STATE_SEQ_FLAGS_ROLLBACK`). On a miss the server restores that store and drops the first window's rejected
  tokens as a step without the guess would. The second window's work is thrown away without another pass through the
  cards. Before, a draft longer than the target's rollback snapshots took a checkpoint before its verify, and a partial
  accept then sent the kept tokens through every card a second time.
- **Exact.** A guessed step verifies a longer draft under the same acceptance rule, so greedy replies are the same token
  for token. Accepted counts differ on guessed steps: the second window's drafts come from the draft's own chain (as
  Strata's and the Qwen-V100 fork's do), not from a fresh draft on the main model's newest hidden state.
- **What a miss still costs.** The second window runs through every card, and the host reads both windows' outputs once
  both are done. A miss costs the second window's time on the last card after the first window ends, plus the restore.
  Strata drops a missed window before the last stage; that is the next row (C1244, Q1994).
- Needs the MTP draft alone (`--spec-type draft-mtp`) and one slot (`-np 1`). The prepared verify pass
  (`LLAMA_VERIFY_PREPARE`, C738) stays unused while the switch is on (C1243, Q1993). DeepSeek V4's cache keeps its own
  rollback, which the flag does not carry, so the switch turns itself off there.

## The miss path: `test-llama-context` cases `lookahead` and `lookahead_p`

One call of two four-token windows, with an in-call fill after the first, against references that decode the windows
alone (whole states in `lookahead`, the recurrent part only in `lookahead_p`, as the server stores it):

- the call's first four rows are the first window's logits decoded alone, bit for bit;
- **a miss** keeps 1 to 4 of the first window's tokens: the store restored, the window rolled back, and the context
  continues as one that decoded the first window alone and rolled it back, bit for bit, for five more tokens;
- restored without the flag, the same rollback is refused (the store then holds no rollback rows or depth);
- **a hit** keeps 1 to 4 of the second window's tokens: no restore, the rollback inside the second window, and the
  context continues as one that decoded the two windows in two calls, bit for bit.

| Where | `LLAMA_RS_REPLAY` | `lookahead` passed (failed) | `lookahead_p` passed (failed) | The other recurrent-state cases |
|---|---|---:|---:|---|
| processor (ctest) | unset | 14 (0) | 14 (0) | all pass |
| processor (ctest) | set | 14 (0) | 14 (0) | all pass |
| RTX 3090 | unset | 14 (0) | 14 (0) | all pass |
| RTX 3090 | set | 14 (0) | 14 (0) | all pass |

Of the 150 random models, the 16 that roll back by snapshots or by replay run the cases: the two Qwen3.5 forms,
Flash-Next's `qwen4exp`, Inkling 2, Clover-MoE, GLM-5-Next, BailingMoE 3, Kimi K3 and K3.1, LFM2, LFM2-MoE, LFM3,
Nemotron-H and Nemotron-H-MoE pass; DeepSeek V4 and V4.1 skip. The rest skip because they keep no rollback. Per model:
[cases.tsv](cases.tsv). The ctest step ran `test-llama-context` with all its cases on every model and passed 3 of 3.

## Flash-Next on its v5 preset

Swift Qwen3.8-Flash-Next Pascal Q2 GGUF's maker's file (UkisAI's Swift-1.5 GSQ-RCO Q2_0) with its MTP draft, the v5
preset's switches and flags, `-ts 1,1,1`, the fork's compute-6.1 paths forced as on a P106, one llama-server per arm:
the coding request and the prose request, greedy, 256 tokens each.

| Arm | Switches | Coding: token ids | Steps | Second windows (held, dropped) | Prose: token ids | Steps | Second windows (held, dropped) |
|---|---|---|---:|---|---|---:|---|
| plain | unset | — | 79 | — | — | 90 | — |
| lookahead | `LLAMA_SPEC_LOOKAHEAD=1` | the same | 53 | 47 (28, 19) | the same | 74 | 53 (18, 35) |
| guess every chain | `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0` | the same | 53 | 51 (28, 23) | the same | 72 | 70 (20, 50) |
| never guess | `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=2` | the same | 79 | 0 | the same | 90 | 0 |
| replay | `LLAMA_RS_REPLAY=1` | the same | 79 | — | the same | 90 | — |
| lookahead, replay | `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_RS_REPLAY=1` | the same | 53 | 47 (28, 19) | the same | 74 | 53 (18, 35) |
| guess every chain, replay | `... FLOOR=0 LLAMA_RS_REPLAY=1` | the same | 53 | 51 (28, 23) | the same | 72 | 70 (20, 50) |
| the parent branch (`5a1238905`) | unset | the same | 79 | — | the same | 90 | — |

- **The same tokens everywhere.** Every arm's greedy replies are the plain arm's 256 token ids, and the text is the same.
- **Nothing changes without a guess.** The arm that never guesses drafts seven tokens and verifies three, and gives the
  plain arm's drafted and accepted counts exactly (236 and 176 on the coding reply, 270 and 164 on the prose one), as
  do the replay arm and the parent branch. The plain counts are C1119's.
- **The miss path works in both rollback forms.** The lookahead arms give the same counts with `LLAMA_RS_REPLAY` unset
  and set (the snapshot form restores the four rollback rows, the replay form the pending tokens).
- **The counts.** At the floor 0.2, the coding reply guessed on 47 of 53 steps and 28 guesses held (60 %); the prose
  reply on 53 of 74, 18 held (34 %). Guessing on every chain adds misses and no held guess on the coding reply (51
  tried, 28 held), and 2 held for 15 more misses on the prose one. A held step keeps up to eight tokens: the coding
  reply keeps 4.81 tokens a step against 3.23 (one plus the accepted drafts a step), the prose reply 3.43 against
  2.82. The offline gate's floor 0.2 held
  68.12 % of its guesses on recorded agent text.
- **Card memory.** After the requests the lookahead holds 164, 150 and 140 MiB more on the three cards than the plain
  arm in the snapshot form, and 46, 42 and 38 MiB more with replay, where the state has no rollback rows to store. That
  is the store of the state after a window, plus the graphs of an eight-token call. On nine P106s each card holds about
  a third of these layers, so est. ~50 MiB a card in the snapshot form and ~15 MiB with replay.

**What a rig must measure (R265).** A held guess saves a whole pass; every guessed step adds the second window's time to
its call, and with the switch on every step drafts seven tokens instead of three. Priced on a P106 with R86's
v4 step (128.92 ms at three drafts) and its drafting pass (3.645 ms), all est.: the coding reply's 79 plain steps take
10.19 s and its 53 lookahead steps 7.61 s plus 47 times the second window's cost, so it pays below ~55 ms a second
window. The prose reply pays only below ~19 ms. C271 measured 48.8 ms for a four-token micro-batch behind another on
nine P106s (v3's engine, before the hop mailbox and the CUDA graphs): −2.8 % on the coding reply and +13.8 % on the
prose one at that cost. What decides it is the second micro-batch's cost on today's engine and the hit rate on agent
text, so R265 first measures that cost on the deep lane, then runs the agent pair. A higher floor (the gate's 0.5:
42.15 % held, 12.88 % missed) and C1242 (Q1992: no drafting past four tokens when no guess will be made) are the levers
if it does not pay.

**Sampled verification** (the preset's token-by-token rejection at temperature 1.0): in the first pass the sampled
request (the raw coding prompt, seed 1) drew the end of turn as its first token in every arm, so a second pass ran it
with the end of turn ignored, on the plain arm, the floors 0.2 and 0, and the floor 0.2 with replay. Every arm wrote
256 tokens without an error. The plain arm took 79 steps; the lookahead 41, guessing on 37 and holding 29, and the same
with replay. At the floor 0 it took 43 steps, with 42 guesses and 28 held. The text differs from the plain arm's from
the second token on: rejection sampling spends its random draws step by step, so another step layout draws other
tokens from the same distribution. The two lookahead arms, with and without replay, wrote the same text. The second
pass's greedy replies repeat the first pass's token ids and counts in every arm. Both passes: [replies.tsv](replies.tsv).

## The branch

[`pascal-p106-v5-lookahead`](https://github.com/Cinderella-Man/miner-llama/tree/pascal-p106-v5-lookahead), six commits
on `pascal-p106-v5-rs-replay` (`5a1238905`, C1119), which sits on the b12723 candidate:

| Commit | What |
|---|---|
| `ebbce1bd2` | `LLAMA_STATE_SEQ_FLAGS_ROLLBACK`: a stored recurrent state carries the last micro-batch's rollback (its depth, and without replay the rows of the `n_rs_seq` rollback groups); the cases `lookahead`, `lookahead_p` |
| `e9e199a09` | the server's `LLAMA_SPEC_LOOKAHEAD` and `LLAMA_SPEC_LOOKAHEAD_FLOOR`; counts per request (`timings`: `lookahead_n`, `lookahead_held`, `lookahead_dropped`, `draft_steps`) and in `/metrics` (`spec_lookahead_windows_total`, `_held_total`, `_dropped_total`) |
| `913a0a0bd` | the store's buffers made before the slot's first guess (a no-wait fill of the state then); the switch goes off with a warning if the cards cannot hold them; the rollback rows travel with every flagged state, so the store's layout never changes |
| `c7bf4fc83` | no prepared verify pass while the draft chains on |
| `7dfddd689` | DeepSeek V4 left out (the cases skip it, the server turns the switch off) |
| `239a146a4` | the server's check for "the MTP draft alone" ignores the type list's `none`, which every list starts with |

The tests of `test-llama-context` ran on `7dfddd689`; the last commit changes only the server, where the Flash-Next
loads ran.

The rig tarball (`TESTS=1`, `EXTRA_TARGETS=test-llama-context`, sm_61):
`llama.cpp-20261215-7dfddd689-pascal-p106-v5-lookahead.tar.gz`, 1,702,530,790 bytes, md5
`13227e954144ca82d783d23e419b2b14`.

## Files

| File | What it holds |
|---|---|
| [tables.md](tables.md) | every table, as `run/tables.py` printed it |
| [cases.tsv](cases.tsv) | per place (processor, RTX 3090), `LLAMA_RS_REPLAY` and model: the result of each recurrent-state case |
| [replies.tsv](replies.tsv) | per pass (`load`: eight arms; `load2`: four arms, the sampled request with the end of turn ignored), request and arm: tokens, whether the token ids equal the plain arm's, drafted and accepted counts, steps, second windows guessed, held and dropped |
| [memory.tsv](memory.tsv) | per arm: card memory after the load and after the requests, the state stores allocated |
| [run/run.sh](run/run.sh) | the build and every check (`STEPS`, `GPU_STEPS`, `ARMS`), sources and models from the environment |
| [run/tables.py](run/tables.py) | the tables from run.sh's work folder (Python 3 standard library) |

## Commands

On a build machine with Docker, three NVIDIA cards and the scripts of this repository in `REPO` (run.sh,
`scripts/build_llamacpp_docker.sh`, `scripts/pascal_forced.sh`, `release/flash-next-v5/settings.env`):

```bash
W=<work dir> CLONE=<llama.cpp clone> REPO=<scripts> HEAD_SHA=239a146a4bd293fbab613e6dce9d4307886b89e4 \
  BASE_DIR=<pascal-p106-v5-rs-replay's unpacked rig tarball> FN=<Flash-Next's first shard> DRAFT=<its MTP draft> \
  MOUNTS='<the folders holding them>' GPUS=0,1,2 STEPS='src rig cpu' GPU_STEPS='ctx load' bash run/run.sh
W=... ARMS='head: head-la:LLAMA_SPEC_LOOKAHEAD=1 head-la0:LLAMA_SPEC_LOOKAHEAD=1,LLAMA_SPEC_LOOKAHEAD_FLOOR=0 head-la-replay:LLAMA_SPEC_LOOKAHEAD=1,LLAMA_RS_REPLAY=1' \
  LOAD_OUT=load2 STEPS=none GPU_STEPS=load bash run/run.sh   # the second pass, same variables as above
python3 -I run/tables.py "$W" docs/data/2026-12-15_c624_lookahead load load2
```

The CPU tests and the rig build ran as two parts at once (`TAG=c624cpu STEPS='src cpu'` without the build lock, then
`TAG=c624 STEPS=rig GPU_STEPS='ctx load'`), so that the tests did not wait for another build.

## Provenance and licence

- The model is UkisAI's Swift-1.5 GSQ-RCO Q2_0 of Qwen3.8-Flash-Next (three shards) with its MTP draft
  (`mtp-Swift-1.5-Qwen3.8-Flash-Next-draft.gguf`), under the makers' licences; the v5 preset's file. The two greedy
  prompts are C947's coding request and C912's prose one, as in C1119.
- `test-llama-context`'s models are the random models `test-llama-archs -s 1` writes (upstream llama.cpp's test).
- The tables and scripts are this repository's, under its licence. Raw logs and server output are not published.
