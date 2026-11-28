## The deep lane: q8, wcr, mbd, mbdw

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13238, commit 926fea4d4f).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: q8a, wcra, mbda, mbdwa, mbdwb, mbdb, wcrb, q8b.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| q8 (control) | q8a, q8b | on | 131072 | `GGML_CUDA_HOP_WC=0` |
| wcr | wcra, wcrb | on | 131072 | `GGML_CUDA_HOP_WC=1` |
| mbd | mbda, mbdb | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64` |
| mbdw | mbdwa, mbdwb | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64 GGML_CUDA_HOP_WC=2` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `q8`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 22.78, 24.04 → **23.39** (42.75 ms a token); q8b: 22.76, 23.81 → **23.27** (42.97 ms a token) | 0.12 | control | | |
|  | wcr | wcra: 22.73, 24.01 → **23.35** (42.82 ms a token); wcrb: 22.75, 24.04 → **23.37** (42.78 ms a token) | 0.02 | +0.03 tok/s | +0.1 % | negligible |
|  | mbd | mbda: 22.85, 24.14 → **23.48** (42.59 ms a token); mbdb: 22.82, 24.14 → **23.46** (42.62 ms a token) | 0.02 | +0.14 tok/s | +0.6 % | gain |
|  | mbdw | mbdwa: 22.79, 24.11 → **23.43** (42.67 ms a token); mbdwb: 22.81, 24.12 → **23.45** (42.65 ms a token) | 0.01 | +0.11 tok/s | +0.5 % | negligible |
| 8,192 | q8 | q8a: 31.43, 32.66 → **32.03** (31.22 ms a token); q8b: 31.31, 32.72 → **32.00** (31.25 ms a token) | 0.03 | control | | |
|  | wcr | wcra: 31.52, 32.70 → **32.10** (31.15 ms a token); wcrb: 31.43, 32.70 → **32.05** (31.20 ms a token) | 0.05 | +0.06 tok/s | +0.2 % | gain |
|  | mbd | mbda: 31.48, 32.78 → **32.12** (31.13 ms a token); mbdb: 31.42, 32.77 → **32.08** (31.17 ms a token) | 0.04 | +0.08 tok/s | +0.3 % | gain |
|  | mbdw | mbdwa: 31.49, 32.83 → **32.15** (31.11 ms a token); mbdwb: 31.45, 32.79 → **32.10** (31.15 ms a token) | 0.04 | +0.11 tok/s | +0.3 % | gain |
| 32,768 | q8 | q8a: 24.06, 24.86 → **24.45** (40.90 ms a token); q8b: 23.97, 24.87 → **24.41** (40.97 ms a token) | 0.04 | control | | |
|  | wcr | wcra: 23.94, 24.63 → **24.28** (41.18 ms a token); wcrb: 22.11, 24.86 → **23.40** (42.73 ms a token) | 0.88 | -0.59 tok/s | -2.4 % | negligible |
|  | mbd | mbda: 24.04, 24.91 → **24.47** (40.87 ms a token); mbdb: 23.74, 24.89 → **24.30** (41.15 ms a token) | 0.17 | -0.05 tok/s | -0.2 % | negligible |
|  | mbdw | mbdwa: 23.98, 24.78 → **24.37** (41.03 ms a token); mbdwb: 23.97, 24.85 → **24.40** (40.98 ms a token) | 0.03 | -0.04 tok/s | -0.2 % | loss |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | q8 | q8a: **26.12**; q8b: **26.05** | 0.07 | control | | |
|  | wcr | wcra: **26.05**; wcrb: **25.70** | 0.35 | -0.20 tok/s | -0.8 % | negligible |
|  | mbd | mbda: **26.18**; mbdb: **26.10** | 0.08 | +0.06 tok/s | +0.2 % | negligible |
|  | mbdw | mbdwa: **26.13**; mbdwb: **26.14** | 0.01 | +0.05 tok/s | +0.2 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 103.11 (109 steps); q8b: 103.20 (109 steps) | 0.09 | control | | |
|  | wcr | wcra: 103.34 (109 steps); wcrb: 103.25 (109 steps) | 0.09 | +0.15 ms | +0.1 % | loss |
|  | mbd | mbda: 102.77 (109 steps); mbdb: 102.90 (109 steps) | 0.14 | -0.32 ms | -0.3 % | gain |
|  | mbdw | mbdwa: 103.04 (109 steps); mbdwb: 102.98 (109 steps) | 0.06 | -0.14 ms | -0.1 % | gain |
| 8,192 | q8 | q8a: 111.56 (73 steps); q8b: 112.01 (73 steps) | 0.45 | control | | |
|  | wcr | wcra: 111.28 (73 steps); wcrb: 111.59 (73 steps) | 0.32 | -0.35 ms | -0.3 % | negligible |
|  | mbd | mbda: 111.39 (73 steps); mbdb: 111.61 (73 steps) | 0.22 | -0.28 ms | -0.3 % | negligible |
|  | mbdw | mbdwa: 111.35 (73 steps); mbdwb: 111.52 (73 steps) | 0.17 | -0.35 ms | -0.3 % | negligible |
| 32,768 | q8 | q8a: 118.24 (90 steps); q8b: 118.67 (90 steps) | 0.42 | control | | |
|  | wcr | wcra: 118.81 (90 steps); wcrb: 128.68 (90 steps) | 9.86 | +5.29 ms | +4.5 % | negligible |
|  | mbd | mbda: 118.34 (90 steps); mbdb: 119.84 (90 steps) | 1.50 | +0.64 ms | +0.5 % | negligible |
|  | mbdw | mbdwa: 118.63 (90 steps); mbdwb: 118.67 (90 steps) | 0.04 | +0.20 ms | +0.2 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 98.58 (108 steps); q8b: 99.55 (108 steps) | 0.96 | control | | |
|  | wcr | wcra: 98.71 (108 steps); wcrb: 98.62 (108 steps) | 0.09 | -0.40 ms | -0.4 % | negligible |
|  | mbd | mbda: 98.21 (108 steps); mbdb: 98.21 (108 steps) | 0.00 | -0.86 ms | -0.9 % | negligible |
|  | mbdw | mbdwa: 98.31 (108 steps); mbdwb: 98.26 (108 steps) | 0.05 | -0.78 ms | -0.8 % | negligible |
| 8,192 | q8 | q8a: 108.88 (72 steps); q8b: 108.65 (72 steps) | 0.23 | control | | |
|  | wcr | wcra: 108.73 (72 steps); wcrb: 108.72 (72 steps) | 0.01 | -0.05 ms | -0.0 % | negligible |
|  | mbd | mbda: 108.46 (72 steps); mbdb: 108.51 (72 steps) | 0.05 | -0.28 ms | -0.3 % | gain |
|  | mbdw | mbdwa: 108.32 (72 steps); mbdwb: 108.44 (72 steps) | 0.13 | -0.39 ms | -0.4 % | gain |
| 32,768 | q8 | q8a: 114.43 (90 steps); q8b: 114.39 (90 steps) | 0.03 | control | | |
|  | wcr | wcra: 115.48 (90 steps); wcrb: 114.40 (90 steps) | 1.07 | +0.53 ms | +0.5 % | negligible |
|  | mbd | mbda: 114.18 (90 steps); mbdb: 114.28 (90 steps) | 0.10 | -0.18 ms | -0.2 % | gain |
|  | mbdw | mbdwa: 114.77 (90 steps); mbdwb: 114.46 (90 steps) | 0.31 | +0.20 ms | +0.2 % | negligible |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 51.0 (64 read on 0 cached); q8b: 52.9 (64 read on 0 cached) | 1.9 | control | | |
|  | wcr | wcra: 51.2 (64 read on 0 cached); wcrb: 52.0 (64 read on 0 cached) | 0.8 | -0.4 tok/s | -0.7 % | negligible |
|  | mbd | mbda: 51.2 (64 read on 0 cached); mbdb: 51.9 (64 read on 0 cached) | 0.7 | -0.4 tok/s | -0.8 % | negligible |
|  | mbdw | mbdwa: 51.2 (64 read on 0 cached); mbdwb: 51.1 (64 read on 0 cached) | 0.1 | -0.8 tok/s | -1.5 % | negligible |
| 8,192 | q8 | q8a: 215.4 (8128 read on 0 cached); q8b: 216.2 (8128 read on 0 cached) | 0.8 | control | | |
|  | wcr | wcra: 216.8 (8128 read on 0 cached); wcrb: 213.4 (8128 read on 0 cached) | 3.4 | -0.7 tok/s | -0.3 % | negligible |
|  | mbd | mbda: 215.2 (8128 read on 0 cached); mbdb: 217.5 (8128 read on 0 cached) | 2.3 | +0.5 tok/s | +0.2 % | negligible |
|  | mbdw | mbdwa: 216.6 (8128 read on 0 cached); mbdwb: 217.9 (8128 read on 0 cached) | 1.4 | +1.4 tok/s | +0.7 % | gain |
| 32,768 | q8 | q8a: 188.1 (24836 read on 7868 cached); q8b: 184.7 (24836 read on 7868 cached) | 3.5 | control | | |
|  | wcr | wcra: 184.0 (24836 read on 7868 cached); wcrb: 185.8 (24836 read on 7868 cached) | 1.8 | -1.5 tok/s | -0.8 % | negligible |
|  | mbd | mbda: 188.5 (24836 read on 7868 cached); mbdb: 185.0 (24836 read on 7868 cached) | 3.5 | +0.4 tok/s | +0.2 % | negligible |
|  | mbdw | mbdwa: 181.4 (24836 read on 7868 cached); mbdwb: 187.1 (24836 read on 7868 cached) | 5.7 | -2.1 tok/s | -1.1 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 147 of 321 (0.458), 2.35 a step, 103.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step); q8b: 147 of 321 (0.458), 2.35 a step, 103.2 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.5 ms a step) |
|  | wcr | wcra: 147 of 321 (0.458), 2.35 a step, 103.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.7 ms a step); wcrb: 147 of 321 (0.458), 2.35 a step, 103.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step) |
|  | mbd | mbda: 147 of 321 (0.458), 2.35 a step, 102.8 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.2 ms a step); mbdb: 147 of 321 (0.458), 2.35 a step, 102.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.2 ms a step) |
|  | mbdw | mbdwa: 147 of 321 (0.458), 2.35 a step, 103.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step); mbdwb: 147 of 321 (0.458), 2.35 a step, 103.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step) |
| 8,192 | q8 | q8a: 183 of 216 (0.847), 3.51 a step, 111.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step); q8b: 183 of 216 (0.847), 3.51 a step, 112.0 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.7 ms a step) |
|  | wcr | wcra: 183 of 216 (0.847), 3.51 a step, 111.3 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.7 ms a step); wcrb: 183 of 216 (0.847), 3.51 a step, 111.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.7 ms a step) |
|  | mbd | mbda: 183 of 216 (0.847), 3.51 a step, 111.4 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.5 ms a step); mbdb: 183 of 216 (0.847), 3.51 a step, 111.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.5 ms a step) |
|  | mbdw | mbdwa: 183 of 216 (0.847), 3.51 a step, 111.4 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.3 ms a step); mbdwb: 183 of 216 (0.847), 3.51 a step, 111.5 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.4 ms a step) |
| 32,768 | q8 | q8a: 166 of 265 (0.626), 2.84 a step, 118.2 ms a step; q8b: 166 of 265 (0.626), 2.84 a step, 118.7 ms a step |
|  | wcr | wcra: 166 of 265 (0.626), 2.84 a step, 118.8 ms a step; wcrb: 166 of 265 (0.626), 2.84 a step, 128.7 ms a step |
|  | mbd | mbda: 166 of 265 (0.626), 2.84 a step, 118.3 ms a step; mbdb: 166 of 265 (0.626), 2.84 a step, 119.8 ms a step |
|  | mbdw | mbdwa: 166 of 265 (0.626), 2.84 a step, 118.6 ms a step; mbdwb: 166 of 265 (0.626), 2.84 a step, 118.7 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 26.00 tok/s, 159 of 285 (0.558), 2.64 a step, 101.5 ms a step; q8b: 26.02 tok/s, 159 of 285 (0.558), 2.64 a step, 101.4 ms a step |
|  | wcr | wcra: 26.07 tok/s, 159 of 285 (0.558), 2.64 a step, 101.3 ms a step; wcrb: 26.08 tok/s, 159 of 285 (0.558), 2.64 a step, 101.2 ms a step |
|  | mbd | mbda: 26.15 tok/s, 159 of 285 (0.558), 2.64 a step, 100.9 ms a step; mbdb: 26.14 tok/s, 159 of 285 (0.558), 2.64 a step, 100.9 ms a step |
|  | mbdw | mbdwa: 26.13 tok/s, 159 of 285 (0.558), 2.64 a step, 101.0 ms a step; mbdwb: 26.10 tok/s, 159 of 285 (0.558), 2.64 a step, 101.1 ms a step |
| 8,192 | q8 | q8a: 23.15 tok/s, 159 of 284 (0.560), 2.64 a step, 114.0 ms a step; q8b: 23.07 tok/s, 159 of 284 (0.560), 2.64 a step, 114.4 ms a step |
|  | wcr | wcra: 23.10 tok/s, 159 of 284 (0.560), 2.64 a step, 114.2 ms a step; wcrb: 23.13 tok/s, 159 of 284 (0.560), 2.64 a step, 114.1 ms a step |
|  | mbd | mbda: 21.54 tok/s, 159 of 284 (0.560), 2.64 a step, 122.5 ms a step; mbdb: 23.13 tok/s, 159 of 284 (0.560), 2.64 a step, 114.1 ms a step |
|  | mbdw | mbdwa: 23.16 tok/s, 159 of 284 (0.560), 2.64 a step, 113.9 ms a step; mbdwb: 23.10 tok/s, 159 of 284 (0.560), 2.64 a step, 114.2 ms a step |
| 32,768 | q8 | q8a: 21.56 tok/s, 156 of 294 (0.531), 2.56 a step, 118.7 ms a step; q8b: 21.53 tok/s, 156 of 294 (0.531), 2.56 a step, 118.9 ms a step |
|  | wcr | wcra: 21.62 tok/s, 156 of 294 (0.531), 2.56 a step, 118.4 ms a step; wcrb: 20.05 tok/s, 156 of 294 (0.531), 2.56 a step, 127.7 ms a step |
|  | mbd | mbda: 20.15 tok/s, 156 of 294 (0.531), 2.56 a step, 127.1 ms a step; mbdb: 21.57 tok/s, 156 of 294 (0.531), 2.56 a step, 118.7 ms a step |
|  | mbdw | mbdwa: 20.15 tok/s, 156 of 294 (0.531), 2.56 a step, 127.0 ms a step; mbdwb: 20.15 tok/s, 156 of 294 (0.531), 2.56 a step, 127.0 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 32768 ids at depth 32,768; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 8,192: the same on every pass and load of every arm.
- Greedy reply at depth 32,768: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 32,768: 24836 on 7868 (checkpoint).
- Graph reallocations of the target, requests with one per load: q8a: 0 of 12 requests; wcra: 0 of 12 requests; mbda: 0 of 12 requests; mbdwa: 0 of 12 requests; mbdwb: 0 of 12 requests; mbdb: 0 of 12 requests; wcrb: 0 of 12 requests; q8b: 0 of 12 requests.
