## The deep lane: ref, new

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13218, commit eee615cdb9).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: ref1, new1, ref2, new2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| ref (control) | ref1, ref2 | on | 131072 | — |
| new | new1, new2 | on | 131072 | — |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `ref`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 22.83, 24.10 → **23.45** (42.64 ms a token); ref2: 22.87, 24.08 → **23.46** (42.63 ms a token) | 0.01 | control | | |
|  | new | new1: 22.81, 23.80 → **23.30** (42.93 ms a token); new2: 22.84, 24.10 → **23.45** (42.64 ms a token) | 0.16 | -0.08 tok/s | -0.3 % | negligible |
| 4,096 | ref | ref1: 24.36, 26.35 → **25.32** (39.50 ms a token); ref2: 24.72, 26.43 → **25.55** (39.15 ms a token) | 0.23 | control | | |
|  | new | new1: 24.59, 26.21 → **25.37** (39.41 ms a token); new2: 24.68, 26.31 → **25.47** (39.26 ms a token) | 0.10 | -0.01 tok/s | -0.0 % | negligible |
| 8,192 | ref | ref1: 31.50, 33.25 → **32.35** (30.91 ms a token); ref2: 29.70, 33.24 → **31.37** (31.88 ms a token) | 0.98 | control | | |
|  | new | new1: 31.49, 33.16 → **32.30** (30.96 ms a token); new2: 31.43, 33.22 → **32.30** (30.96 ms a token) | 0.00 | +0.44 tok/s | +1.4 % | negligible |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | ref | ref1: **26.54**; ref2: **26.40** | 0.14 | control | | |
|  | new | new1: **26.48**; new2: **26.58** | 0.10 | +0.06 tok/s | +0.2 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `ref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 102.86 (109 steps); ref2: 102.69 (109 steps) | 0.17 | control | | |
|  | new | new1: 102.96 (109 steps); new2: 102.85 (109 steps) | 0.11 | +0.13 ms | +0.1 % | negligible |
| 4,096 | ref | ref1: 116.77 (90 steps); ref2: 115.06 (90 steps) | 1.71 | control | | |
|  | new | new1: 115.69 (90 steps); new2: 115.24 (90 steps) | 0.45 | -0.45 ms | -0.4 % | negligible |
| 8,192 | ref | ref1: 112.89 (72 steps); ref2: 119.74 (72 steps) | 6.85 | control | | |
|  | new | new1: 112.92 (72 steps); new2: 113.12 (72 steps) | 0.20 | -3.29 ms | -2.8 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `ref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 98.35 (108 steps); ref2: 98.45 (108 steps) | 0.10 | control | | |
|  | new | new1: 99.59 (108 steps); new2: 98.34 (108 steps) | 1.25 | +0.57 ms | +0.6 % | negligible |
| 4,096 | ref | ref1: 107.93 (90 steps); ref2: 107.64 (90 steps) | 0.29 | control | | |
|  | new | new1: 108.53 (90 steps); new2: 108.11 (90 steps) | 0.42 | +0.53 ms | +0.5 % | loss |
| 8,192 | ref | ref1: 108.44 (71 steps); ref2: 108.48 (71 steps) | 0.03 | control | | |
|  | new | new1: 108.74 (71 steps); new2: 108.55 (71 steps) | 0.19 | +0.18 ms | +0.2 % | negligible |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 52.2 (64 read on 0 cached); ref2: 53.0 (64 read on 0 cached) | 0.8 | control | | |
|  | new | new1: 51.9 (64 read on 0 cached); new2: 51.9 (64 read on 0 cached) | 0.0 | -0.7 tok/s | -1.4 % | negligible |
| 4,096 | ref | ref1: 195.8 (4032 read on 0 cached); ref2: 192.9 (4032 read on 0 cached) | 3.0 | control | | |
|  | new | new1: 194.1 (4032 read on 0 cached); new2: 199.7 (4032 read on 0 cached) | 5.6 | +2.5 tok/s | +1.3 % | negligible |
| 8,192 | ref | ref1: 216.6 (4356 read on 3772 cached); ref2: 213.5 (4356 read on 3772 cached) | 3.1 | control | | |
|  | new | new1: 213.4 (4356 read on 3772 cached); new2: 206.3 (4356 read on 3772 cached) | 7.1 | -5.2 tok/s | -2.4 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: 147 of 321 (0.458), 2.35 a step, 102.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step); ref2: 147 of 321 (0.458), 2.35 a step, 102.7 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.4 ms a step) |
|  | new | new1: 147 of 321 (0.458), 2.35 a step, 103.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.6 ms a step); new2: 147 of 321 (0.458), 2.35 a step, 102.8 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step) |
| 4,096 | ref | ref1: 166 of 264 (0.629), 2.84 a step, 116.8 ms a step; ref2: 166 of 264 (0.629), 2.84 a step, 115.1 ms a step |
|  | new | new1: 166 of 264 (0.629), 2.84 a step, 115.7 ms a step; new2: 166 of 264 (0.629), 2.84 a step, 115.2 ms a step |
| 8,192 | ref | ref1: 184 of 212 (0.868), 3.56 a step, 112.9 ms a step (pass 2: 185 of 209 (0.885), 3.61 a step, 108.4 ms a step); ref2: 184 of 212 (0.868), 3.56 a step, 119.7 ms a step (pass 2: 185 of 209 (0.885), 3.61 a step, 108.5 ms a step) |
|  | new | new1: 184 of 212 (0.868), 3.56 a step, 112.9 ms a step (pass 2: 185 of 209 (0.885), 3.61 a step, 108.7 ms a step); new2: 184 of 212 (0.868), 3.56 a step, 113.1 ms a step (pass 2: 185 of 209 (0.885), 3.61 a step, 108.5 ms a step) |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: 25.98 tok/s, 159 of 285 (0.558), 2.64 a step, 101.6 ms a step; ref2: 26.11 tok/s, 159 of 285 (0.558), 2.64 a step, 101.1 ms a step |
|  | new | new1: 26.12 tok/s, 159 of 285 (0.558), 2.64 a step, 101.1 ms a step; new2: 26.12 tok/s, 159 of 285 (0.558), 2.64 a step, 101.0 ms a step |
| 4,096 | ref | ref1: 30.32 tok/s, 179 of 228 (0.785), 3.32 a step, 109.6 ms a step; ref2: 30.29 tok/s, 179 of 228 (0.785), 3.32 a step, 109.8 ms a step |
|  | new | new1: 30.41 tok/s, 179 of 228 (0.785), 3.32 a step, 109.3 ms a step; new2: 30.44 tok/s, 179 of 228 (0.785), 3.32 a step, 109.2 ms a step |
| 8,192 | ref | ref1: 31.77 tok/s, 183 of 215 (0.851), 3.51 a step, 110.4 ms a step; ref2: 28.63 tok/s, 183 of 215 (0.851), 3.51 a step, 122.5 ms a step |
|  | new | new1: 31.76 tok/s, 183 of 215 (0.851), 3.51 a step, 110.4 ms a step; new2: 31.83 tok/s, 183 of 215 (0.851), 3.51 a step, 110.2 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 4096 ids at depth 4,096, 8192 ids at depth 8,192; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 4,096: the same on every pass and load of every arm.
- Greedy reply at depth 8,192: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 4,096: 4032 on 0 (none); 8,192: 4356 on 3772 (checkpoint).
- Graph reallocations of the target, requests with one per load: ref1: 0 of 12 requests; new1: 0 of 12 requests; ref2: 0 of 12 requests; new2: 0 of 12 requests.
