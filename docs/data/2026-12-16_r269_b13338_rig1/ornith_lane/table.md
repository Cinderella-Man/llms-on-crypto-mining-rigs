## The deep lane: ref, new

Model file `Ornith-1.5-122B-N2P-N3P-valid1-headQ5_0.gguf`, llama-server version: 1.0.0-dev (build 13341, commit 357ead6d8d).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: ref1, new1, ref2, new2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| ref (control) | ref1, ref2 | off | 49152 | — |
| new | new1, new2 | off | 49152 | — |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `ref`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 18.28, 19.98 → **19.09** (52.38 ms a token); ref2: 18.05, 19.96 → **18.95** (52.76 ms a token) | 0.14 | control | | |
|  | new | new1: 18.72, 20.55 → **19.59** (51.04 ms a token); new2: 18.03, 20.54 → **19.20** (52.07 ms a token) | 0.39 | +0.38 tok/s | +2.0 % | negligible |
| 8,192 | ref | ref1: 17.56, 18.22 → **17.89** (55.91 ms a token); ref2: 16.82, 18.22 → **17.49** (57.18 ms a token) | 0.40 | control | | |
|  | new | new1: 17.81, 18.69 → **18.24** (54.83 ms a token); new2: 17.79, 18.68 → **18.22** (54.88 ms a token) | 0.02 | +0.54 tok/s | +3.1 % | gain |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | ref | ref1: **18.47**; ref2: **18.19** | 0.28 | control | | |
|  | new | new1: **18.89**; new2: **18.70** | 0.19 | +0.47 tok/s | +2.5 % | gain |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 40.2 (64 read on 0 cached); ref2: 40.3 (64 read on 0 cached) | 0.1 | control | | |
|  | new | new1: 39.5 (64 read on 0 cached); new2: 39.3 (64 read on 0 cached) | 0.1 | -0.9 tok/s | -2.1 % | loss |
| 8,192 | ref | ref1: 229.4 (8128 read on 0 cached); ref2: 227.4 (8128 read on 0 cached) | 2.0 | control | | |
|  | new | new1: 226.3 (8128 read on 0 cached); new2: 224.8 (8128 read on 0 cached) | 1.4 | -2.8 tok/s | -1.2 % | loss |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: no draft, 1.00 a step, 54.7 ms a step; ref2: no draft, 1.00 a step, 55.4 ms a step |
|  | new | new1: no draft, 1.00 a step, 53.4 ms a step; new2: no draft, 1.00 a step, 55.5 ms a step |
| 8,192 | ref | ref1: no draft, 1.00 a step, 56.9 ms a step; ref2: no draft, 1.00 a step, 59.5 ms a step |
|  | new | new1: no draft, 1.00 a step, 56.2 ms a step; new2: no draft, 1.00 a step, 56.2 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: 17.73 tok/s, no draft, 1.00 a step, 56.4 ms a step; ref2: 18.25 tok/s, no draft, 1.00 a step, 54.8 ms a step |
|  | new | new1: 17.99 tok/s, no draft, 1.00 a step, 55.6 ms a step; new2: 18.78 tok/s, no draft, 1.00 a step, 53.3 ms a step |
| 8,192 | ref | ref1: 18.09 tok/s, no draft, 1.00 a step, 55.3 ms a step; ref2: 18.09 tok/s, no draft, 1.00 a step, 55.3 ms a step |
|  | new | new1: 18.64 tok/s, no draft, 1.00 a step, 53.7 ms a step; new2: 18.63 tok/s, no draft, 1.00 a step, 53.7 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 8,192: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none).
- Graph reallocations of the target, requests with one per load: ref1: 0 of 8 requests; new1: 0 of 8 requests; ref2: 0 of 8 requests; new2: 0 of 8 requests.
