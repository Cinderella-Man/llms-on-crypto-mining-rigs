## The deep lane: q8, mbd, mba, mbg

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13218, commit eee615cdb9).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: q8a, mbda, mbaa, mbga, mbgb, mbab, mbdb, q8b.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| q8 (control) | q8a, q8b | on | 131072 | `GGML_CUDA_HOP_MAILBOX=0` |
| mbd | mbda, mbdb | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64` |
| mba | mbaa, mbab | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1` |
| mbg | mbga, mbgb | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_GATE_KB=64 GGML_CUDA_HOP_MAILBOX_GATE_BUF_KB=1024` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `q8`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 23.00, 24.06 → **23.52** (42.52 ms a token); q8b: 22.45, 24.04 → **23.22** (43.07 ms a token) | 0.30 | control | | |
|  | mbd | mbda: 22.81, 24.13 → **23.45** (42.64 ms a token); mbdb: 22.78, 24.11 → **23.42** (42.69 ms a token) | 0.03 | +0.07 tok/s | +0.3 % | negligible |
|  | mba | mbaa: 22.78, 24.11 → **23.43** (42.69 ms a token); mbab: 22.90, 24.12 → **23.50** (42.56 ms a token) | 0.07 | +0.09 tok/s | +0.4 % | negligible |
|  | mbg | mbga: 22.81, 24.12 → **23.45** (42.65 ms a token); mbgb: 22.82, 24.11 → **23.45** (42.65 ms a token) | 0.00 | +0.08 tok/s | +0.3 % | negligible |
| 8,192 | q8 | q8a: 31.35, 32.65 → **31.99** (31.26 ms a token); q8b: 31.48, 32.69 → **32.07** (31.18 ms a token) | 0.08 | control | | |
|  | mbd | mbda: 31.67, 32.84 → **32.25** (31.01 ms a token); mbdb: 31.42, 32.77 → **32.08** (31.17 ms a token) | 0.16 | +0.13 tok/s | +0.4 % | negligible |
|  | mba | mbaa: 31.66, 32.85 → **32.24** (31.02 ms a token); mbab: 31.62, 32.81 → **32.20** (31.05 ms a token) | 0.04 | +0.19 tok/s | +0.6 % | gain |
|  | mbg | mbga: 31.40, 32.83 → **32.10** (31.16 ms a token); mbgb: 29.03, 32.64 → **30.73** (32.54 ms a token) | 1.37 | -0.62 tok/s | -1.9 % | negligible |
| 32,768 | q8 | q8a: 23.97, 24.89 → **24.42** (40.94 ms a token); q8b: 24.00, 24.87 → **24.43** (40.94 ms a token) | 0.01 | control | | |
|  | mbd | mbda: 24.08, 24.92 → **24.49** (40.83 ms a token); mbdb: 24.05, 24.90 → **24.46** (40.88 ms a token) | 0.03 | +0.05 tok/s | +0.2 % | gain |
|  | mba | mbaa: 22.41, 24.91 → **23.59** (42.39 ms a token); mbab: 23.99, 24.59 → **24.29** (41.17 ms a token) | 0.69 | -0.49 tok/s | -2.0 % | negligible |
|  | mbg | mbga: 24.02, 24.95 → **24.48** (40.85 ms a token); mbgb: 24.16, 24.96 → **24.56** (40.72 ms a token) | 0.08 | +0.09 tok/s | +0.4 % | gain |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | q8 | q8a: **26.15**; q8b: **26.04** | 0.11 | control | | |
|  | mbd | mbda: **26.21**; mbdb: **26.15** | 0.06 | +0.08 tok/s | +0.3 % | negligible |
|  | mba | mbaa: **25.84**; mbab: **26.14** | 0.29 | -0.11 tok/s | -0.4 % | negligible |
|  | mbg | mbga: **26.17**; mbgb: **25.88** | 0.28 | -0.07 tok/s | -0.3 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 102.10 (109 steps); q8b: 104.61 (109 steps) | 2.51 | control | | |
|  | mbd | mbda: 102.95 (109 steps); mbdb: 103.11 (109 steps) | 0.16 | -0.32 ms | -0.3 % | negligible |
|  | mba | mbaa: 103.11 (109 steps); mbab: 102.54 (109 steps) | 0.57 | -0.53 ms | -0.5 % | negligible |
|  | mbg | mbga: 102.96 (109 steps); mbgb: 102.94 (109 steps) | 0.02 | -0.40 ms | -0.4 % | negligible |
| 8,192 | q8 | q8a: 111.86 (73 steps); q8b: 111.40 (73 steps) | 0.45 | control | | |
|  | mbd | mbda: 110.72 (73 steps); mbdb: 111.61 (73 steps) | 0.89 | -0.47 ms | -0.4 % | negligible |
|  | mba | mbaa: 110.78 (73 steps); mbab: 110.89 (73 steps) | 0.12 | -0.80 ms | -0.7 % | gain |
|  | mbg | mbga: 111.69 (73 steps); mbgb: 120.80 (73 steps) | 9.11 | +4.61 ms | +4.1 % | negligible |
| 32,768 | q8 | q8a: 118.65 (90 steps); q8b: 118.50 (90 steps) | 0.15 | control | | |
|  | mbd | mbda: 118.12 (90 steps); mbdb: 118.29 (90 steps) | 0.17 | -0.37 ms | -0.3 % | gain |
|  | mba | mbaa: 126.94 (90 steps); mbab: 118.58 (90 steps) | 8.36 | +4.19 ms | +3.5 % | negligible |
|  | mbg | mbga: 118.41 (90 steps); mbgb: 117.71 (90 steps) | 0.70 | -0.51 ms | -0.4 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 98.53 (108 steps); q8b: 98.62 (108 steps) | 0.09 | control | | |
|  | mbd | mbda: 98.24 (108 steps); mbdb: 98.32 (108 steps) | 0.08 | -0.30 ms | -0.3 % | gain |
|  | mba | mbaa: 98.30 (108 steps); mbab: 98.26 (108 steps) | 0.04 | -0.29 ms | -0.3 % | gain |
|  | mbg | mbga: 98.26 (108 steps); mbgb: 98.30 (108 steps) | 0.04 | -0.30 ms | -0.3 % | gain |
| 8,192 | q8 | q8a: 108.89 (72 steps); q8b: 108.78 (72 steps) | 0.11 | control | | |
|  | mbd | mbda: 108.26 (72 steps); mbdb: 108.49 (72 steps) | 0.23 | -0.45 ms | -0.4 % | gain |
|  | mba | mbaa: 108.24 (72 steps); mbab: 108.38 (72 steps) | 0.14 | -0.53 ms | -0.5 % | gain |
|  | mbg | mbga: 108.31 (72 steps); mbgb: 108.95 (72 steps) | 0.63 | -0.20 ms | -0.2 % | negligible |
| 32,768 | q8 | q8a: 114.27 (90 steps); q8b: 114.38 (90 steps) | 0.10 | control | | |
|  | mbd | mbda: 114.15 (90 steps); mbdb: 114.25 (90 steps) | 0.10 | -0.12 ms | -0.1 % | gain |
|  | mba | mbaa: 114.20 (90 steps); mbab: 115.65 (90 steps) | 1.46 | +0.60 ms | +0.5 % | negligible |
|  | mbg | mbga: 114.01 (90 steps); mbgb: 113.96 (90 steps) | 0.05 | -0.34 ms | -0.3 % | gain |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 51.9 (64 read on 0 cached); q8b: 50.8 (64 read on 0 cached) | 1.2 | control | | |
|  | mbd | mbda: 52.2 (64 read on 0 cached); mbdb: 50.8 (64 read on 0 cached) | 1.4 | +0.1 tok/s | +0.2 % | negligible |
|  | mba | mbaa: 50.8 (64 read on 0 cached); mbab: 50.6 (64 read on 0 cached) | 0.2 | -0.7 tok/s | -1.3 % | negligible |
|  | mbg | mbga: 51.8 (64 read on 0 cached); mbgb: 50.9 (64 read on 0 cached) | 0.9 | +0.0 tok/s | +0.1 % | negligible |
| 8,192 | q8 | q8a: 218.4 (8128 read on 0 cached); q8b: 213.2 (8128 read on 0 cached) | 5.2 | control | | |
|  | mbd | mbda: 216.5 (8128 read on 0 cached); mbdb: 207.9 (8128 read on 0 cached) | 8.6 | -3.6 tok/s | -1.7 % | negligible |
|  | mba | mbaa: 184.9 (8128 read on 0 cached); mbab: 185.5 (8128 read on 0 cached) | 0.6 | -30.6 tok/s | -14.2 % | loss |
|  | mbg | mbga: 214.4 (8128 read on 0 cached); mbgb: 208.9 (8128 read on 0 cached) | 5.5 | -4.1 tok/s | -1.9 % | negligible |
| 32,768 | q8 | q8a: 187.5 (24836 read on 7868 cached); q8b: 185.2 (24836 read on 7868 cached) | 2.3 | control | | |
|  | mbd | mbda: 185.1 (24836 read on 7868 cached); mbdb: 184.3 (24836 read on 7868 cached) | 0.8 | -1.6 tok/s | -0.9 % | negligible |
|  | mba | mbaa: 158.0 (24836 read on 7868 cached); mbab: 155.6 (24836 read on 7868 cached) | 2.4 | -29.6 tok/s | -15.9 % | loss |
|  | mbg | mbga: 180.6 (24836 read on 7868 cached); mbgb: 188.3 (24836 read on 7868 cached) | 7.7 | -1.9 tok/s | -1.0 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 147 of 321 (0.458), 2.35 a step, 102.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.5 ms a step); q8b: 147 of 321 (0.458), 2.35 a step, 104.6 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step) |
|  | mbd | mbda: 147 of 321 (0.458), 2.35 a step, 103.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.2 ms a step); mbdb: 147 of 321 (0.458), 2.35 a step, 103.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step) |
|  | mba | mbaa: 147 of 321 (0.458), 2.35 a step, 103.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step); mbab: 147 of 321 (0.458), 2.35 a step, 102.5 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step) |
|  | mbg | mbga: 147 of 321 (0.458), 2.35 a step, 103.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step); mbgb: 147 of 321 (0.458), 2.35 a step, 102.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step) |
| 8,192 | q8 | q8a: 183 of 216 (0.847), 3.51 a step, 111.9 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step); q8b: 183 of 216 (0.847), 3.51 a step, 111.4 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.8 ms a step) |
|  | mbd | mbda: 183 of 216 (0.847), 3.51 a step, 110.7 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.3 ms a step); mbdb: 183 of 216 (0.847), 3.51 a step, 111.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.5 ms a step) |
|  | mba | mbaa: 183 of 216 (0.847), 3.51 a step, 110.8 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.2 ms a step); mbab: 183 of 216 (0.847), 3.51 a step, 110.9 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.4 ms a step) |
|  | mbg | mbga: 183 of 216 (0.847), 3.51 a step, 111.7 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.3 ms a step); mbgb: 183 of 216 (0.847), 3.51 a step, 120.8 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step) |
| 32,768 | q8 | q8a: 166 of 265 (0.626), 2.84 a step, 118.7 ms a step; q8b: 166 of 265 (0.626), 2.84 a step, 118.5 ms a step |
|  | mbd | mbda: 166 of 265 (0.626), 2.84 a step, 118.1 ms a step; mbdb: 166 of 265 (0.626), 2.84 a step, 118.3 ms a step |
|  | mba | mbaa: 166 of 265 (0.626), 2.84 a step, 126.9 ms a step; mbab: 166 of 265 (0.626), 2.84 a step, 118.6 ms a step |
|  | mbg | mbga: 166 of 265 (0.626), 2.84 a step, 118.4 ms a step; mbgb: 166 of 265 (0.626), 2.84 a step, 117.7 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 26.33 tok/s, 159 of 285 (0.558), 2.64 a step, 100.2 ms a step; q8b: 25.96 tok/s, 159 of 285 (0.558), 2.64 a step, 101.7 ms a step |
|  | mbd | mbda: 26.12 tok/s, 159 of 285 (0.558), 2.64 a step, 101.1 ms a step; mbdb: 26.05 tok/s, 159 of 285 (0.558), 2.64 a step, 101.3 ms a step |
|  | mba | mbaa: 26.13 tok/s, 159 of 285 (0.558), 2.64 a step, 101.0 ms a step; mbab: 26.08 tok/s, 159 of 285 (0.558), 2.64 a step, 101.2 ms a step |
|  | mbg | mbga: 26.14 tok/s, 159 of 285 (0.558), 2.64 a step, 101.0 ms a step; mbgb: 22.07 tok/s, 159 of 285 (0.558), 2.64 a step, 119.6 ms a step |
| 8,192 | q8 | q8a: 22.84 tok/s, 159 of 284 (0.560), 2.64 a step, 115.6 ms a step; q8b: 23.04 tok/s, 159 of 284 (0.560), 2.64 a step, 114.6 ms a step |
|  | mbd | mbda: 23.16 tok/s, 159 of 284 (0.560), 2.64 a step, 114.0 ms a step; mbdb: 23.15 tok/s, 159 of 284 (0.560), 2.64 a step, 114.0 ms a step |
|  | mba | mbaa: 23.18 tok/s, 159 of 284 (0.560), 2.64 a step, 113.9 ms a step; mbab: 23.18 tok/s, 159 of 284 (0.560), 2.64 a step, 113.9 ms a step |
|  | mbg | mbga: 23.12 tok/s, 159 of 284 (0.560), 2.64 a step, 114.2 ms a step; mbgb: 22.55 tok/s, 159 of 284 (0.560), 2.64 a step, 117.0 ms a step |
| 32,768 | q8 | q8a: 20.17 tok/s, 156 of 294 (0.531), 2.56 a step, 126.9 ms a step; q8b: 21.61 tok/s, 156 of 294 (0.531), 2.56 a step, 118.5 ms a step |
|  | mbd | mbda: 21.60 tok/s, 156 of 294 (0.531), 2.56 a step, 118.5 ms a step; mbdb: 21.62 tok/s, 156 of 294 (0.531), 2.56 a step, 118.4 ms a step |
|  | mba | mbaa: 20.06 tok/s, 156 of 294 (0.531), 2.56 a step, 127.6 ms a step; mbab: 21.66 tok/s, 156 of 294 (0.531), 2.56 a step, 118.2 ms a step |
|  | mbg | mbga: 21.61 tok/s, 156 of 294 (0.531), 2.56 a step, 118.5 ms a step; mbgb: 21.68 tok/s, 156 of 294 (0.531), 2.56 a step, 118.1 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 32768 ids at depth 32,768; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 8,192: the same on every pass and load of every arm.
- Greedy reply at depth 32,768: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 32,768: 24836 on 7868 (checkpoint).
- Graph reallocations of the target, requests with one per load: q8a: 0 of 12 requests; mbda: 0 of 12 requests; mbaa: 0 of 12 requests; mbga: 0 of 12 requests; mbgb: 0 of 12 requests; mbab: 0 of 12 requests; mbdb: 0 of 12 requests; q8b: 0 of 12 requests.
