## The deep lane: ref, new

Model file `flint-near-q8-p065.gguf`, llama-server version: 1.0.0-dev (build 13218, commit eee615cdb9).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: ref1, new1, ref2, new2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| ref (control) | ref1, ref2 | off | 262144 | — |
| new | new1, new2 | off | 262144 | — |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `ref`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 42.14, 55.05 → **47.74** (20.95 ms a token); ref2: 47.00, 55.14 → **50.74** (19.71 ms a token) | 3.01 | control | | |
|  | new | new1: 39.90, 54.66 → **46.12** (21.68 ms a token); new2: 43.25, 54.66 → **48.29** (20.71 ms a token) | 2.16 | -2.03 tok/s | -4.1 % | negligible |
| 8,192 | ref | ref1: 46.31, 51.30 → **48.68** (20.54 ms a token); ref2: 46.33, 51.25 → **48.66** (20.55 ms a token) | 0.01 | control | | |
|  | new | new1: 46.11, 51.04 → **48.45** (20.64 ms a token); new2: 46.43, 51.01 → **48.61** (20.57 ms a token) | 0.16 | -0.14 tok/s | -0.3 % | negligible |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | ref | ref1: **48.20**; ref2: **49.68** | 1.48 | control | | |
|  | new | new1: **47.26**; new2: **48.45** | 1.19 | -1.09 tok/s | -2.2 % | negligible |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 88.5 (64 read on 0 cached); ref2: 89.2 (64 read on 0 cached) | 0.7 | control | | |
|  | new | new1: 87.5 (64 read on 0 cached); new2: 88.9 (64 read on 0 cached) | 1.4 | -0.7 tok/s | -0.8 % | negligible |
| 8,192 | ref | ref1: 596.9 (8128 read on 0 cached); ref2: 595.3 (8128 read on 0 cached) | 1.6 | control | | |
|  | new | new1: 592.9 (8128 read on 0 cached); new2: 596.6 (8128 read on 0 cached) | 3.8 | -1.4 tok/s | -0.2 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: no draft, 1.00 a step, 23.7 ms a step; ref2: no draft, 1.00 a step, 21.3 ms a step |
|  | new | new1: no draft, 1.00 a step, 25.1 ms a step; new2: no draft, 1.00 a step, 23.1 ms a step |
| 8,192 | ref | ref1: no draft, 1.00 a step, 21.6 ms a step; ref2: no draft, 1.00 a step, 21.6 ms a step |
|  | new | new1: no draft, 1.00 a step, 21.7 ms a step; new2: no draft, 1.00 a step, 21.5 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: 60.25 tok/s, no draft, 1.00 a step, 16.6 ms a step; ref2: 60.03 tok/s, no draft, 1.00 a step, 16.7 ms a step |
|  | new | new1: 56.41 tok/s, no draft, 1.00 a step, 17.7 ms a step; new2: 60.00 tok/s, no draft, 1.00 a step, 16.7 ms a step |
| 8,192 | ref | ref1: 43.28 tok/s, no draft, 1.00 a step, 23.1 ms a step; ref2: 43.07 tok/s, no draft, 1.00 a step, 23.2 ms a step |
|  | new | new1: 43.04 tok/s, no draft, 1.00 a step, 23.2 ms a step; new2: 43.00 tok/s, no draft, 1.00 a step, 23.3 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 8,192: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none).
- Graph reallocations of the target, requests with one per load: ref1: 0 of 8 requests; new1: 0 of 8 requests; ref2: 0 of 8 requests; new2: 0 of 8 requests.
