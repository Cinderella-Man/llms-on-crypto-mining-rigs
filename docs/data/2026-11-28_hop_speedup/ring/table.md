## The deep lane: q8, c4, c8, s1m

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13218, commit eee615cdb9).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: q8a, c4a, c8a, s1ma, s1mb, c8b, c4b, q8b.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| q8 (control) | q8a, q8b | on | 131072 | `GGML_CUDA_HOP_CHUNKS=2` |
| c4 | c4a, c4b | on | 131072 | `GGML_CUDA_HOP_CHUNKS=4` |
| c8 | c8a, c8b | on | 131072 | `GGML_CUDA_HOP_CHUNKS=8` |
| s1m | s1ma, s1mb | on | 131072 | `GGML_CUDA_HOP_SLOT_KB=1024` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `q8`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 22.68, 23.97 → **23.31** (42.90 ms a token); q8b: 22.75, 24.01 → **23.36** (42.81 ms a token) | 0.05 | control | | |
|  | c4 | c4a: 22.80, 24.05 → **23.41** (42.72 ms a token); c4b: 22.80, 24.08 → **23.43** (42.69 ms a token) | 0.02 | +0.08 tok/s | +0.4 % | gain |
|  | c8 | c8a: 22.78, 24.04 → **23.39** (42.75 ms a token); c8b: 21.36, 24.06 → **22.63** (44.19 ms a token) | 0.76 | -0.32 tok/s | -1.4 % | negligible |
|  | s1m | s1ma: 22.78, 24.01 → **23.38** (42.78 ms a token); s1mb: 22.77, 23.99 → **23.36** (42.80 ms a token) | 0.01 | +0.04 tok/s | +0.2 % | negligible |
| 8,192 | q8 | q8a: 30.99, 32.64 → **31.79** (31.45 ms a token); q8b: 31.47, 32.63 → **32.04** (31.21 ms a token) | 0.25 | control | | |
|  | c4 | c4a: 31.42, 32.72 → **32.06** (31.19 ms a token); c4b: 31.48, 32.72 → **32.09** (31.17 ms a token) | 0.03 | +0.15 tok/s | +0.5 % | negligible |
|  | c8 | c8a: 27.57, 32.72 → **29.92** (33.42 ms a token); c8b: 30.81, 32.66 → **31.71** (31.53 ms a token) | 1.79 | -1.10 tok/s | -3.5 % | negligible |
|  | s1m | s1ma: 31.47, 32.63 → **32.04** (31.21 ms a token); s1mb: 30.06, 32.57 → **31.27** (31.98 ms a token) | 0.78 | -0.26 tok/s | -0.8 % | negligible |
| 32,768 | q8 | q8a: 22.84, 24.80 → **23.78** (42.05 ms a token); q8b: 24.05, 24.82 → **24.43** (40.93 ms a token) | 0.65 | control | | |
|  | c4 | c4a: 24.08, 24.89 → **24.48** (40.85 ms a token); c4b: 24.03, 24.84 → **24.43** (40.93 ms a token) | 0.05 | +0.35 tok/s | +1.4 % | negligible |
|  | c8 | c8a: 23.98, 24.90 → **24.43** (40.93 ms a token); c8b: 24.05, 24.87 → **24.45** (40.90 ms a token) | 0.02 | +0.33 tok/s | +1.4 % | negligible |
|  | s1m | s1ma: 24.00, 24.86 → **24.42** (40.95 ms a token); s1mb: 23.97, 24.82 → **24.39** (41.00 ms a token) | 0.03 | +0.30 tok/s | +1.2 % | negligible |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | q8 | q8a: **25.77**; q8b: **26.10** | 0.33 | control | | |
|  | c4 | c4a: **26.14**; c4b: **26.13** | 0.00 | +0.20 tok/s | +0.8 % | negligible |
|  | c8 | c8a: **25.62**; c8b: **25.72** | 0.11 | -0.26 tok/s | -1.0 % | negligible |
|  | s1m | s1ma: **26.10**; s1mb: **25.91** | 0.19 | +0.07 tok/s | +0.3 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 103.56 (109 steps); q8b: 103.24 (109 steps) | 0.32 | control | | |
|  | c4 | c4a: 102.99 (109 steps); c4b: 102.99 (109 steps) | 0.00 | -0.41 ms | -0.4 % | gain |
|  | c8 | c8a: 103.11 (109 steps); c8b: 109.96 (109 steps) | 6.85 | +3.13 ms | +3.0 % | negligible |
|  | s1m | s1ma: 103.10 (109 steps); s1mb: 103.14 (109 steps) | 0.04 | -0.28 ms | -0.3 % | negligible |
| 8,192 | q8 | q8a: 113.16 (73 steps); q8b: 111.42 (73 steps) | 1.74 | control | | |
|  | c4 | c4a: 111.62 (73 steps); c4b: 111.42 (73 steps) | 0.21 | -0.77 ms | -0.7 % | negligible |
|  | c8 | c8a: 127.22 (73 steps); c8b: 113.80 (73 steps) | 13.41 | +8.22 ms | +7.3 % | negligible |
|  | s1m | s1ma: 111.42 (73 steps); s1mb: 116.64 (73 steps) | 5.22 | +1.74 ms | +1.6 % | negligible |
| 32,768 | q8 | q8a: 124.53 (90 steps); q8b: 118.26 (90 steps) | 6.27 | control | | |
|  | c4 | c4a: 118.12 (90 steps); c4b: 118.35 (90 steps) | 0.22 | -3.16 ms | -2.6 % | negligible |
|  | c8 | c8a: 118.62 (90 steps); c8b: 118.27 (90 steps) | 0.35 | -2.95 ms | -2.4 % | negligible |
|  | s1m | s1ma: 118.52 (90 steps); s1mb: 118.64 (90 steps) | 0.12 | -2.81 ms | -2.3 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 98.87 (108 steps); q8b: 98.74 (108 steps) | 0.13 | control | | |
|  | c4 | c4a: 98.58 (108 steps); c4b: 98.43 (108 steps) | 0.15 | -0.30 ms | -0.3 % | gain |
|  | c8 | c8a: 98.61 (108 steps); c8b: 98.51 (108 steps) | 0.10 | -0.25 ms | -0.3 % | gain |
|  | s1m | s1ma: 98.74 (108 steps); s1mb: 98.82 (108 steps) | 0.08 | -0.03 ms | -0.0 % | negligible |
| 8,192 | q8 | q8a: 108.93 (72 steps); q8b: 108.97 (72 steps) | 0.04 | control | | |
|  | c4 | c4a: 108.65 (72 steps); c4b: 108.67 (72 steps) | 0.01 | -0.29 ms | -0.3 % | gain |
|  | c8 | c8a: 108.68 (72 steps); c8b: 108.86 (72 steps) | 0.18 | -0.18 ms | -0.2 % | negligible |
|  | s1m | s1ma: 108.96 (72 steps); s1mb: 109.18 (72 steps) | 0.22 | +0.12 ms | +0.1 % | negligible |
| 32,768 | q8 | q8a: 114.68 (90 steps); q8b: 114.58 (90 steps) | 0.09 | control | | |
|  | c4 | c4a: 114.29 (90 steps); c4b: 114.53 (90 steps) | 0.23 | -0.22 ms | -0.2 % | negligible |
|  | c8 | c8a: 114.24 (90 steps); c8b: 114.40 (90 steps) | 0.16 | -0.31 ms | -0.3 % | gain |
|  | s1m | s1ma: 114.43 (90 steps); s1mb: 114.61 (90 steps) | 0.18 | -0.11 ms | -0.1 % | negligible |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 50.1 (64 read on 0 cached); q8b: 53.5 (64 read on 0 cached) | 3.4 | control | | |
|  | c4 | c4a: 51.6 (64 read on 0 cached); c4b: 51.8 (64 read on 0 cached) | 0.2 | -0.0 tok/s | -0.1 % | negligible |
|  | c8 | c8a: 51.9 (64 read on 0 cached); c8b: 53.2 (64 read on 0 cached) | 1.3 | +0.8 tok/s | +1.5 % | negligible |
|  | s1m | s1ma: 51.7 (64 read on 0 cached); s1mb: 51.7 (64 read on 0 cached) | 0.1 | -0.1 tok/s | -0.2 % | negligible |
| 8,192 | q8 | q8a: 217.1 (8128 read on 0 cached); q8b: 220.6 (8128 read on 0 cached) | 3.5 | control | | |
|  | c4 | c4a: 217.2 (8128 read on 0 cached); c4b: 219.3 (8128 read on 0 cached) | 2.1 | -0.6 tok/s | -0.3 % | negligible |
|  | c8 | c8a: 215.2 (8128 read on 0 cached); c8b: 207.1 (8128 read on 0 cached) | 8.1 | -7.7 tok/s | -3.5 % | negligible |
|  | s1m | s1ma: 216.7 (8128 read on 0 cached); s1mb: 216.9 (8128 read on 0 cached) | 0.2 | -2.1 tok/s | -0.9 % | negligible |
| 32,768 | q8 | q8a: 187.6 (24836 read on 7868 cached); q8b: 186.3 (24836 read on 7868 cached) | 1.3 | control | | |
|  | c4 | c4a: 185.1 (24836 read on 7868 cached); c4b: 184.6 (24836 read on 7868 cached) | 0.6 | -2.1 tok/s | -1.1 % | loss |
|  | c8 | c8a: 188.4 (24836 read on 7868 cached); c8b: 188.0 (24836 read on 7868 cached) | 0.4 | +1.3 tok/s | +0.7 % | negligible |
|  | s1m | s1ma: 185.5 (24836 read on 7868 cached); s1mb: 185.8 (24836 read on 7868 cached) | 0.3 | -1.3 tok/s | -0.7 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 147 of 321 (0.458), 2.35 a step, 103.6 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.9 ms a step); q8b: 147 of 321 (0.458), 2.35 a step, 103.2 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.7 ms a step) |
|  | c4 | c4a: 147 of 321 (0.458), 2.35 a step, 103.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step); c4b: 147 of 321 (0.458), 2.35 a step, 103.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.4 ms a step) |
|  | c8 | c8a: 147 of 321 (0.458), 2.35 a step, 103.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step); c8b: 147 of 321 (0.458), 2.35 a step, 110.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.5 ms a step) |
|  | s1m | s1ma: 147 of 321 (0.458), 2.35 a step, 103.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.7 ms a step); s1mb: 147 of 321 (0.458), 2.35 a step, 103.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.8 ms a step) |
| 8,192 | q8 | q8a: 183 of 216 (0.847), 3.51 a step, 113.2 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step); q8b: 183 of 216 (0.847), 3.51 a step, 111.4 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.0 ms a step) |
|  | c4 | c4a: 183 of 216 (0.847), 3.51 a step, 111.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.7 ms a step); c4b: 183 of 216 (0.847), 3.51 a step, 111.4 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.7 ms a step) |
|  | c8 | c8a: 183 of 216 (0.847), 3.51 a step, 127.2 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.7 ms a step); c8b: 183 of 216 (0.847), 3.51 a step, 113.8 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step) |
|  | s1m | s1ma: 183 of 216 (0.847), 3.51 a step, 111.4 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.0 ms a step); s1mb: 183 of 216 (0.847), 3.51 a step, 116.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.2 ms a step) |
| 32,768 | q8 | q8a: 166 of 265 (0.626), 2.84 a step, 124.5 ms a step; q8b: 166 of 265 (0.626), 2.84 a step, 118.3 ms a step |
|  | c4 | c4a: 166 of 265 (0.626), 2.84 a step, 118.1 ms a step; c4b: 166 of 265 (0.626), 2.84 a step, 118.3 ms a step |
|  | c8 | c8a: 166 of 265 (0.626), 2.84 a step, 118.6 ms a step; c8b: 166 of 265 (0.626), 2.84 a step, 118.3 ms a step |
|  | s1m | s1ma: 166 of 265 (0.626), 2.84 a step, 118.5 ms a step; s1mb: 166 of 265 (0.626), 2.84 a step, 118.6 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 25.89 tok/s, 159 of 285 (0.558), 2.64 a step, 101.9 ms a step; q8b: 26.03 tok/s, 159 of 285 (0.558), 2.64 a step, 101.4 ms a step |
|  | c4 | c4a: 25.96 tok/s, 159 of 285 (0.558), 2.64 a step, 101.7 ms a step; c4b: 26.12 tok/s, 159 of 285 (0.558), 2.64 a step, 101.0 ms a step |
|  | c8 | c8a: 26.03 tok/s, 159 of 285 (0.558), 2.64 a step, 101.4 ms a step; c8b: 23.88 tok/s, 159 of 285 (0.558), 2.64 a step, 110.5 ms a step |
|  | s1m | s1ma: 26.06 tok/s, 159 of 285 (0.558), 2.64 a step, 101.3 ms a step; s1mb: 25.99 tok/s, 159 of 285 (0.558), 2.64 a step, 101.5 ms a step |
| 8,192 | q8 | q8a: 23.00 tok/s, 159 of 284 (0.560), 2.64 a step, 114.8 ms a step; q8b: 23.13 tok/s, 159 of 284 (0.560), 2.64 a step, 114.1 ms a step |
|  | c4 | c4a: 23.13 tok/s, 159 of 284 (0.560), 2.64 a step, 114.1 ms a step; c4b: 23.16 tok/s, 159 of 284 (0.560), 2.64 a step, 114.0 ms a step |
|  | c8 | c8a: 23.03 tok/s, 159 of 284 (0.560), 2.64 a step, 114.6 ms a step; c8b: 16.44 tok/s, 159 of 284 (0.560), 2.64 a step, 160.5 ms a step |
|  | s1m | s1ma: 23.11 tok/s, 159 of 284 (0.560), 2.64 a step, 114.2 ms a step; s1mb: 23.07 tok/s, 159 of 284 (0.560), 2.64 a step, 114.4 ms a step |
| 32,768 | q8 | q8a: 21.60 tok/s, 156 of 294 (0.531), 2.56 a step, 118.5 ms a step; q8b: 21.64 tok/s, 156 of 294 (0.531), 2.56 a step, 118.3 ms a step |
|  | c4 | c4a: 20.21 tok/s, 156 of 294 (0.531), 2.56 a step, 126.7 ms a step; c4b: 21.68 tok/s, 156 of 294 (0.531), 2.56 a step, 118.1 ms a step |
|  | c8 | c8a: 21.63 tok/s, 156 of 294 (0.531), 2.56 a step, 118.4 ms a step; c8b: 21.38 tok/s, 156 of 294 (0.531), 2.56 a step, 119.7 ms a step |
|  | s1m | s1ma: 21.60 tok/s, 156 of 294 (0.531), 2.56 a step, 118.5 ms a step; s1mb: 21.61 tok/s, 156 of 294 (0.531), 2.56 a step, 118.4 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 32768 ids at depth 32,768; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 8,192: the same on every pass and load of every arm.
- Greedy reply at depth 32,768: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 32,768: 24836 on 7868 (checkpoint).
- Graph reallocations of the target, requests with one per load: q8a: 0 of 12 requests; c4a: 0 of 12 requests; c8a: 0 of 12 requests; s1ma: 0 of 12 requests; s1mb: 0 of 12 requests; c8b: 0 of 12 requests; c4b: 0 of 12 requests; q8b: 0 of 12 requests.
