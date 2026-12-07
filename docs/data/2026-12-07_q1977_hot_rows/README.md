# Q1977: Flash-Next's most-used n-gram table rows on a card, counted from its own agent sessions (2026-12-07)

Qwen3.8-Flash-Next keeps a 28.8 GB n-gram table (320,001,536 rows of 90 bytes) on the rig's SSD, read through a page
cache of about 768 MiB, and every token it processes gathers 16 rows of it. The nine cards have memory to spare at the
v5 preset's 131,072-token context: card 0 has 798 MiB left and cards 0 to 7 have 7,494 MiB together (R124's card log,
[Q1403](../2026-11-26_r124_flash_131k_rig2/README.md)). This run asks how many of the table's disk reads a fixed set
of its most-used rows, kept on a card (a "hot set"), would remove, at sizes up to what the cards could hold. It
replays Flash-Next's own agent-check sessions through the model's tokenizer, chat template and n-gram hash, as
[Q228](../2026-11-03_ngram_replay/README.md) did, with hot sets learned on six kinds of text. The registry row is
Q1977 in [quants/experiments.md](../../../quants/experiments.md); the tool is
[bench/ngram_table](../../../bench/ngram_table/README.md).

## Result: 0.5 GB on card 0 removes 44 % of the table's disk reads, about 1 % of prompt time

A hot set the size of card 0's room (0.5 GB) removes 43.7 % of the table's disk reads for prompt tokens and 43.7 % for
generated tokens in Flash-Next's own agent sessions; 1.5 GB removes 51.2 % and 54.4 %, and 7 GB (all of cards 0 to 7)
65.8 % and 70.2 %. On the rig's SSD that saves est. 64 ms per 1,000 new prompt tokens at 0.5 GB (75 ms at 1.5 GB,
97 ms at 7 GB), est. 0.6 to 1.2 % of prompt time, and at most est. 0.35 ms per generated token, which the drafted tokens'
read-ahead already partly hides. The curve still climbs past 1.5 GB, but each added GB there removes only twice what
random rows would, and past 7 GB no more than random rows: the learning text runs out.

Page cache of 768 MiB (the rig's), hot set learned on all six kinds of text and ranked by the number of sessions
that read a row (`all-df`); disk reads per token, and the share removed:

| Hot set | Prompt tokens | Generated tokens | Disk time per 1,000 prompt tokens, est.: depth 32 / depth 1 |
|---|---:|---:|---:|
| none | 3.494 | 5.210 | 147 ms / 531 ms |
| 0.1 GB | 2.274 (34.9 %) | 3.687 (29.2 %) | 96 ms / 346 ms |
| 0.25 GB | 2.116 (39.4 %) | 3.306 (36.5 %) | 89 ms / 322 ms |
| 0.5 GB | 1.967 (43.7 %) | 2.931 (43.7 %) | 83 ms / 299 ms |
| 0.8 GB | 1.857 (46.8 %) | 2.673 (48.7 %) | 78 ms / 282 ms |
| 1.5 GB | 1.706 (51.2 %) | 2.374 (54.4 %) | 72 ms / 259 ms |
| 3 GB | 1.514 (56.6 %) | 2.038 (60.9 %) | 64 ms / 230 ms |
| 7 GB | 1.194 (65.8 %) | 1.554 (70.2 %) | 50 ms / 181 ms |
| 12 GB | 0.923 (73.6 %) | 1.200 (77.0 %) | 39 ms / 140 ms |
| 0.5 GB of random rows | 3.418 (2.2 %) | 5.110 (1.9 %) | 144 ms / 520 ms |

With Q228's 2 GiB page cache the base is 3.328 and 4.997 reads, and the same set removes 41.1 % and 41.4 % at
0.5 GB, 48.8 % and 52.5 % at 1.5 GB, 64.1 % and 68.9 % at 7 GB: more page cache barely matters here, as in Q228.

### What the cards' room buys

The disk times multiply the reads by R10's SSD figures ([Q214](../2026-11-03_table_storage/README.md): 23,792 random
4 KiB reads a second at queue depth 32, 152 µs a read at depth 1). A prompt micro-batch announces its rows to the
kernel together, so its reads queue deep and depth 32 is the likely case; depth 1 is the worst. In the first of the
two Flash-Next runs of the [prompt-path review](../../research/notes/v5_review_prompt_path_2026-11.md), prompts ran at
181.7 tokens a second on turns of 2,000 tokens and more (5.5 s per 1,000 tokens) and 93.0 on turns under 512
(10.8 s); the shares below are est. against those two.

| Where the rows go | Room, est. | Measured size used | Prompt reads removed | Saved per 1,000 prompt tokens, est. (depth 32 / 1) | Share of prompt time at depth 32, est. (large / small turns) | The same at depth 1 |
|---|---|---|---:|---:|---:|---:|
| card 0 alone (798 MiB at 131,072 tokens, less a margin) | ~0.6 GB | 0.5 GB | 43.7 % | 64 ms / 232 ms | 1.2 % / 0.6 % | 4.2 % / 2.2 % |
| card 0 with one layer moved to card 4 | ~1.6 GB | 1.5 GB | 51.2 % | 75 ms / 272 ms | 1.4 % / 0.7 % | 4.9 % / 2.5 % |
| cards 0 to 7 (7,494 MiB) | ~7 GB | 7 GB | 65.8 % | 97 ms / 350 ms | 1.8 % / 0.9 % | 6.4 % / 3.3 % |

- **Card 0 gets most of it.** Going from card 0's 0.5 GB to all eight cards' 7 GB removes 22.1 points more of the
  prompt reads, est. 33 ms more per 1,000 prompt tokens at depth 32, and the rows on cards 1 to 7 would cross the host
  to card 0 before layer 1 on every pass.
- **Generated tokens:** 2.279 fewer reads per generated token at 0.5 GB, est. 0.35 ms at depth 1 against a decode step
  of est. 66–86 ms (0.4–0.5 %); the rows of drafted tokens are already read ahead
  ([Q1100](../../../quants/experiments.md)), so the real saving is smaller.
- **The first request after a server start** carries the largest share: 141,780 prompt tokens over 51 loads read 11.796
  pages a token (the agent's system prompt and tools, cold), and the `all-df` set removes 81.7 % of them at 0.5 GB,
  because the sessions it learned on share that system prompt. A set learned on no agent-check text (`generic-df`)
  removes 46.5 % there. Later requests, the new tool results and reasoning of each turn, lose 37.6 % (prompt) and
  43.5 % (generated) at 0.5 GB with `all-df`, 32.5 % and 41.3 % with `generic-df`.

### The curve's shape: still climbing past 1.5 GB, at a falling rate

Reads per prompt token removed per added GB, against what the same rows would remove if they were random rows (the
reads still left, times the added share of the rows not yet in the set); page cache 768 MiB, `all-df`:

| Step | Prompt reads removed per GB | Random rows per GB | Ratio | Generated: removed per GB | Ratio |
|---|---:|---:|---:|---:|---:|
| 0 → 0.1 GB | 12.196 | 0.121 | 100.5 | 15.228 | 84.2 |
| 0.1 → 0.25 GB | 1.049 | 0.079 | 13.2 | 2.540 | 19.8 |
| 0.25 → 0.5 GB | 0.598 | 0.074 | 8.1 | 1.501 | 13.0 |
| 0.5 → 0.8 GB | 0.366 | 0.070 | 5.3 | 0.858 | 8.3 |
| 0.8 → 1.5 GB | 0.216 | 0.066 | 3.3 | 0.428 | 4.5 |
| 1.5 → 3 GB | 0.128 | 0.062 | 2.0 | 0.224 | 2.6 |
| 3 → 7 GB | 0.080 | 0.059 | 1.4 | 0.121 | 1.5 |
| 7 → 12 GB | 0.054 | 0.055 | 1.0 | 0.071 | 1.0 |

The learning text holds 52,770,916 and 52,638,718 distinct rows (for the two test halves, about 4.7 GB each); a larger
set fills the rest with random rows, which is why the ratio reaches 1.0 past 7 GB. A static set learned on the test
sessions themselves (an upper bound no deployment can reach) removes 98.6 % of prompt reads at 0.1 GB and 99.9 % at
0.25 GB: all 612 test sessions touch only 2,935,306 rows (264 MB). The sessions repeat 12 tasks, so their own rows
are few; the question is predicting them from other text.

### More learning text was the lever

Prompt-token reads removed at a 768 MiB page cache, by the text the set was learned on (generated tokens in
`tables.md`):

| Set | Learning text (tokens) | 0.25 GB | 0.5 GB | 1.5 GB | 3 GB | 7 GB |
|---|---:|---:|---:|---:|---:|---:|
| `sess86`: Q228's 86 agentic sessions | 2,143,680 | 24.3 % | 27.1 % | 29.7 % | 33.5 % | 43.8 % |
| `agent31-df`: Q228's 31 agent-check runs (Flint and Ornith; other half) | 1,210,534 / 1,658,338 | 28.9 % | 29.6 % | 32.1 % | 35.8 % | 45.7 % |
| `fnpre-df`: Flash-Next's own older agent checks (other half) | 1,175,378 / 1,014,343 | 28.2 % | 28.9 % | 31.4 % | 35.1 % | 45.1 % |
| `fnv5-df`: the test runs' other half | 2,481,303 / 1,963,045 | 30.1 % | 30.7 % | 33.2 % | 36.8 % | 46.5 % |
| `run1-df`: all 1,177 sessions of agentic data run 1 | 31,176,676 | 27.7 % | 32.4 % | 39.6 % | 45.6 % | 54.1 % |
| `code-df`: CPython's standard library and llama.cpp | 15,111,718 | 26.7 % | 30.7 % | 38.2 % | 45.6 % | 54.0 % |
| `generic-df`: run 1 and the code, no agent-check text | 46,288,394 | 30.3 % | 35.3 % | 43.9 % | 50.4 % | 60.9 % |
| `all-df`: all six | 51,155,609 / 50,924,120 | 39.4 % | 43.7 % | 51.2 % | 56.6 % | 65.8 % |

- **Q228's sets stopped improving because their text ran out (Q522 confirmed).** Learned on 1 to 2.5 million tokens,
  the four small sets read 0.8 to 4.7 million rows and remove 27.1 to 30.7 % of prompt reads at 0.5 GB, then gain at
  about the random rate. Sets learned on 15 to 51 million tokens keep gaining to 3 GB and beyond.
- **The agent-check text's value is its system prompt.** The three sets learned on agent-check sessions (other
  models', Flash-Next's older ones, the test's other half) remove 26.9, 27.8 and 28.6 % at 0.1 GB, mostly in each
  load's first request, and gain little after. Text of other kinds (run 1, code) adds the steady part.
- **Code text predicts prompts better than replies:** `code-df` removes 30.7 % of prompt reads at 0.5 GB but 23.7 % of
  generated-token reads; run 1's sessions, which hold a model's reasoning, 32.4 % and 42.7 %.
- **Ranking by sessions beats ranking by reads at small sizes** (`all-df` 34.9 % against `all` 33.2 % at 0.1 GB, 29.2 %
  against 25.0 % for generated tokens) and ties from about 1.5 GB on; all sets are in `tables.md`.

### Flash-Next's own sessions next to Q228's

Q228 replayed text written by Flint and Ornith; these are Flash-Next's own sessions. At a 2 GiB page cache, cold at
each load, they read 3.33 pages per prompt token and 5.00 per generated token (Q228's agent check: 3.33 and 5.70),
16.33 with no cache, and a load's first request reads 32,793 pages for its 2,780 prompt tokens, the same as Q228's.
The full Q228 tables for these sessions are in `test/`.

### What it means

- **Step 2 (the engine work) is a small gain, not a large one.** Hot rows on card 0 are exact by construction and would
  remove about 44 % of the table's disk reads, est. 0.6 to 1.2 % of prompt time on new text and less in decode. It goes
  into the registry as its own row (Q1978) behind the larger prompt-path rows; the open question it must answer
  first is how much of the table's read time a prompt actually waits for, since R106 (Q1351) found the reads est.
  under 4 % of a cold long prompt.
- **Card 0 alone is the design.** Rows on cards 1 to 7 would add 22.1 points of reads (est. 33 ms per 1,000 prompt
  tokens) for a cross-host gather on every pass; that variant is parked (Q1979).
- **The set must be learned on a lot of varied text** (agent sessions with reasoning, and code), ranked by how many
  sessions read a row; tens of millions of tokens, not a few million.

## How it was measured

- **Test sessions.** Flash-Next's own agent-check sessions from 2026-11-18 to 2026-11-30 with full request bodies:
  the 12 bugfix tasks of [bench/agent_check](../../../bench/agent_check/README.md) (6 Python, 6 JavaScript) driven by
  the pi agent on the rig, in 51 server loads (each arm of a run is one load) from 42 recorded run folders
  (`test_runs.txt`); proxy logs that grow across loads were deduplicated so that each trace counts once. 612 sessions,
  3,628 requests, 2,959,350 prompt tokens processed and 1,484,998 generated. The files were Swift GSQ-RCO Q2_0 and two
  Pascal mixes of it (`pmix-q2-fast`, `gmix-q2`), all with the same table. As a check, each request's re-rendered
  prompt was tokenized and compared with the token count the server reported: 3,305 of 3,628 equal, 247 within 3
  tokens, 65 within 17, 11 without a count.
- **Two halves, so no set is tested on what it learned.** The test's 10 exercises, sorted by name, alternate between
  half A (affine-cipher, grade-school, phone-number, scale-generator, triangle) and half B (complex-numbers, list-ops,
  pig-latin, space-age, variable-length-quantity), so an exercise's Python and JavaScript versions, which share a
  description, fall in one half (`hot/halves.tsv`). Each test session uses a hot set learned without any session of an
  exercise in its own half; learning text of other tasks is used for both halves.
- **Learning text** (each session rendered once, at its last request, which holds every token the session processes):
  - `agent31`: [Q228](../2026-11-03_ngram_replay/README.md)'s 31 agent-check runs, written by Flint and Ornith files on the
    same 12 tasks (2,868,872 tokens, 331 sessions);
  - `fnpre`: Flash-Next's own agent-check runs from 2026-11-05 to 2026-11-13, deduplicated (`fnpre_runs.txt`; 2,189,721
    tokens, 319 sessions);
  - `fnv5`: the test sessions themselves, the other half only;
  - `sess86` and `run1`: all 1,177 sessions of [agentic data run 1](../2026-10-26_agentic_data/README.md) (Q165): the
    86 written by Flint Q8_0 (Q228's set) and 1,091 by two NVFP4 writers, on CPython 3.12's and Elixir 1.18's standard
    libraries (31,176,676 tokens);
  - `code`: 3,242 non-empty files of public code as plain text, under 1 MiB each: CPython 3.14's standard library (627
    files listed) and llama.cpp at `37e717ff6` (C, C++, CUDA, Python, JavaScript and TypeScript, without vendored or minified files;
    15,111,718 tokens);
  - `generic` is `sess86` + `run1` + `code`; `all` is all six.
- **Ranking.** `count` ranks rows by how often the learning text reads them, `df` by how many of its sessions read
  them; ties, and rows never read, follow one fixed shuffle of all rows. `random` is that shuffle alone. `oracle` sets
  are learned on all test sessions (both halves) and bound what any static set could do.
- **Caches.** The hot set holds whole 90-byte rows; a row in it never reaches the page cache or the disk. Every other
  row goes through an exact LRU page cache of 4 KiB pages (a row across a page boundary reads both), cold at the start
  of each load, of 768 MiB (the rig's, Q1100) or 2 GiB (Q228's). "Disk reads" are that cache's misses. Sizes are
  decimal GB of rows: 0.5 GB is 5,555,555 rows.
- **The hash.** Flash-Next's `qwen4exp` hash with the GGUF's constants (`test/params.txt`); a second implementation in
  Python gave the same rows for the first 20,000 test tokens. The tokenizer and template are those of the Swift-1.5
  GSQ-RCO GGUF's first shard, as in Q228; its table shard is byte-identical to Q2_0's.
- **Not covered.** Multi-token prediction's verify reads (a rejected draft's rows are extra reads), the cost of a
  gather on the card, and other agents and tasks: the test is one agent on 12 small exercises, whose sessions share a
  system prompt.

## Files

| File | What |
|---|---|
| `hot/tables.md` | every set at every size: disk reads per token and the share removed, by page cache and token kind; by request (a load's first, a session's first, later); the curve's shape; disk time per 1,000 prompt tokens |
| `hot/hot_reads.tsv` | the raw counts behind them: per set, size, page cache, token kind and request class, the tokens, row reads, rows found in the hot set, page accesses and disk reads |
| `hot/hot_sets.tsv` | per set and test half: the learning tokens and sessions used and the rows they read |
| `hot/halves.tsv` | the test's exercises, their half, sessions and tokens |
| `hot/requests_<set>.tsv`, `hot/traces_<set>.tsv` | per request and session of the test and each learning set (not the code files): prompt tokens, tokens reused and processed, the source run's own counts; the session's run, task and tag |
| `test/` | Q228's tables for the test sessions (`tables.md`, `summary.tsv`, `working_set.tsv`, `lru_curve.tsv`, `policies.tsv`, `token_reads.tsv`, `request_reads.tsv`, `sidecar.tsv` learned on `agent31`, `requests.tsv`, `traces.tsv`, `render.tsv`, `params.txt`) |
| `test_runs.txt`, `fnpre_runs.txt` | the recorded run folders of the test and of `fnpre`, by run name |
| `run/q1977.sh` | the run |

## Commands

On the quant machine, CPU only, at `nice -n 19`; `ple_sim` built in Docker with a 256 CPU share. The whole run took
8 min 31 s and 20.8 GB of RAM at most (six sets at a time).

```bash
SIM_ONLY=1 OUT=$WORK/bin DOCKER_ARGS="--cpu-shares=256 --label pascal-quants=1" bench/ngram_table/build.sh
# ple_tok as built for Q228 (bench/ngram_table/build.sh at llama.cpp 37e717ff6) goes in the same folder
MODEL=$MODELS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00003.gguf \
TABLE=$MODELS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00003-of-00003.gguf \
TEST_RUNS=<file listing the test's run folders> FNPRE_RUNS=<file listing fnpre's> \
AGENT31_RUNS=<file listing Q228's 31 run folders> SESS86=$AGENTIC/run1-q8/export/hf/data/sessions.jsonl \
RUN1="$AGENTIC/run1-va/export/hf/data/sessions.jsonl $AGENTIC/run1-vb/export/hf/data/sessions.jsonl" \
CODE_DIRS="<CPython 3.14's Lib folder> <a llama.cpp checkout at 37e717ff6>" \
TOOL=bench/ngram_table BIN=$WORK/bin WORK=$WORK/q1977 OUT=$WORK/tables THREADS=6 \
  bash docs/data/2026-12-07_q1977_hot_rows/run/q1977.sh
```

The script renders, tokenizes and streams each set (`replay.py prepare`, `ple_tok`, `replay.py stream`), runs Q228's
tables on the test (`ple_sim DIR OUT TRAIN_DIR`), writes the hot-set configuration and runs `ple_sim --hot`, then
`replay.py hot-report`.

## Provenance and licence

The tables are counts computed from the sessions and files; no text is published here. The agent-check tasks come
from Exercism's MIT-licensed exercises; agentic data run 1 is on Python-2.0 and Apache-2.0 code; CPython is under the
Python-2.0 licence and llama.cpp under MIT. The scripts are under this repository's licence.
