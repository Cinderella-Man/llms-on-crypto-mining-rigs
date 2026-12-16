## The deep lane: ref, new

Model file `flint-near-q8-p065.gguf`, llama-server version: 1.0.0-dev (build 13341, commit 357ead6d8d).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: ref1, new1, ref2, new2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| ref (control) | ref1, ref2 | off | 262144 | — |
| new | new1, new2 | off | 262144 | — |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `ref`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 45.88, 54.84 → **49.96** (20.02 ms a token); ref2: 44.47, 54.93 → **49.15** (20.35 ms a token) | 0.81 | control | | |
|  | new | new1: 47.28, 54.56 → **50.66** (19.74 ms a token); new2: 43.23, 54.76 → **48.32** (20.70 ms a token) | 2.34 | -0.07 tok/s | -0.1 % | negligible |
| 8,192 | ref | ref1: 44.64, 51.04 → **47.63** (21.00 ms a token); ref2: 45.94, 51.15 → **48.41** (20.66 ms a token) | 0.78 | control | | |
|  | new | new1: 45.92, 50.62 → **48.15** (20.77 ms a token); new2: 45.17, 50.71 → **47.78** (20.93 ms a token) | 0.37 | -0.05 tok/s | -0.1 % | negligible |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | ref | ref1: **48.77**; ref2: **48.78** | 0.01 | control | | |
|  | new | new1: **49.37**; new2: **48.05** | 1.33 | -0.06 tok/s | -0.1 % | negligible |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 90.1 (64 read on 0 cached); ref2: 90.0 (64 read on 0 cached) | 0.0 | control | | |
|  | new | new1: 90.2 (64 read on 0 cached); new2: 89.6 (64 read on 0 cached) | 0.6 | -0.1 tok/s | -0.1 % | negligible |
| 8,192 | ref | ref1: 588.7 (8128 read on 0 cached); ref2: 594.7 (8128 read on 0 cached) | 6.1 | control | | |
|  | new | new1: 593.5 (8128 read on 0 cached); new2: 565.3 (8128 read on 0 cached) | 28.1 | -12.3 tok/s | -2.1 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: no draft, 1.00 a step, 21.8 ms a step; ref2: no draft, 1.00 a step, 22.5 ms a step |
|  | new | new1: no draft, 1.00 a step, 21.2 ms a step; new2: no draft, 1.00 a step, 23.1 ms a step |
| 8,192 | ref | ref1: no draft, 1.00 a step, 22.4 ms a step; ref2: no draft, 1.00 a step, 21.8 ms a step |
|  | new | new1: no draft, 1.00 a step, 21.8 ms a step; new2: no draft, 1.00 a step, 22.1 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: 55.51 tok/s, no draft, 1.00 a step, 18.0 ms a step; ref2: 54.13 tok/s, no draft, 1.00 a step, 18.5 ms a step |
|  | new | new1: 55.45 tok/s, no draft, 1.00 a step, 18.0 ms a step; new2: 54.37 tok/s, no draft, 1.00 a step, 18.4 ms a step |
| 8,192 | ref | ref1: 43.07 tok/s, no draft, 1.00 a step, 23.2 ms a step; ref2: 43.14 tok/s, no draft, 1.00 a step, 23.2 ms a step |
|  | new | new1: 42.49 tok/s, no draft, 1.00 a step, 23.5 ms a step; new2: 42.57 tok/s, no draft, 1.00 a step, 23.5 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 8,192: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none).
- Graph reallocations of the target, requests with one per load: ref1: 0 of 8 requests; new1: 0 of 8 requests; ref2: 0 of 8 requests; new2: 0 of 8 requests.
