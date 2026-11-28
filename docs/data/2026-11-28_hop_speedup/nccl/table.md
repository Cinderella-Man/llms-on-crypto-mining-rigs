## The deep lane: q8, ncd, nca, mbd

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13240, commit 0c61e06073).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: q8a, ncda, ncaa, mbda, mbdb, ncab, ncdb, q8b.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| q8 (control) | q8a, q8b | on | 131072 | `GGML_CUDA_HOP_NCCL=0` |
| ncd | ncda, ncdb | on | 131072 | `GGML_CUDA_HOP_NCCL=1 GGML_CUDA_HOP_NCCL_MAX_KB=64 NCCL_BUFFSIZE=1048576 NCCL_MAX_NCHANNELS=2` |
| nca | ncaa, ncab | on | 131072 | `GGML_CUDA_HOP_NCCL=1 NCCL_BUFFSIZE=1048576 NCCL_MAX_NCHANNELS=2` |
| mbd | mbda, mbdb | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `q8`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 22.67, 24.02 → **23.33** (42.87 ms a token); q8b: 22.71, 24.00 → **23.34** (42.85 ms a token) | 0.01 | control | | |
|  | ncd | ncda: 14.87, 23.85 → **18.32** (54.60 ms a token); ncdb: 19.09, 24.01 → **21.27** (47.02 ms a token) | 2.95 | -3.54 tok/s | -15.2 % | loss |
|  | nca | ncaa: 19.68, 23.97 → **21.62** (46.26 ms a token); ncab: 19.61, 24.03 → **21.60** (46.30 ms a token) | 0.02 | -1.73 tok/s | -7.4 % | loss |
|  | mbd | mbda: 22.75, 24.11 → **23.41** (42.72 ms a token); mbdb: 22.83, 24.14 → **23.47** (42.61 ms a token) | 0.06 | +0.11 tok/s | +0.5 % | gain |
| 8,192 | q8 | q8a: 31.37, 32.41 → **31.88** (31.36 ms a token); q8b: 31.45, 32.53 → **31.98** (31.27 ms a token) | 0.10 | control | | |
|  | ncd | ncda: 31.40, 32.66 → **32.02** (31.23 ms a token); ncdb: 31.44, 32.65 → **32.03** (31.22 ms a token) | 0.01 | +0.09 tok/s | +0.3 % | negligible |
|  | nca | ncaa: 28.30, 32.70 → **30.34** (32.96 ms a token); ncab: 29.17, 32.64 → **30.81** (32.46 ms a token) | 0.47 | -1.36 tok/s | -4.2 % | loss |
|  | mbd | mbda: 31.50, 32.64 → **32.06** (31.20 ms a token); mbdb: 28.98, 32.76 → **30.76** (32.51 ms a token) | 1.30 | -0.53 tok/s | -1.6 % | negligible |
| 32,768 | q8 | q8a: 24.02, 24.86 → **24.43** (40.93 ms a token); q8b: 23.94, 24.81 → **24.37** (41.04 ms a token) | 0.07 | control | | |
|  | ncd | ncda: 24.01, 24.83 → **24.41** (40.96 ms a token); ncdb: 23.97, 24.83 → **24.39** (41.00 ms a token) | 0.02 | +0.00 tok/s | +0.0 % | negligible |
|  | nca | ncaa: 24.03, 24.89 → **24.45** (40.89 ms a token); ncab: 24.01, 24.83 → **24.42** (40.95 ms a token) | 0.04 | +0.03 tok/s | +0.1 % | negligible |
|  | mbd | mbda: 24.04, 24.93 → **24.48** (40.85 ms a token); mbdb: 24.07, 24.90 → **24.48** (40.85 ms a token) | 0.00 | +0.08 tok/s | +0.3 % | gain |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | q8 | q8a: **26.05**; q8b: **26.05** | 0.00 | control | | |
|  | ncd | ncda: **23.66**; ncdb: **25.16** | 1.50 | -1.64 tok/s | -6.3 % | loss |
|  | nca | ncaa: **24.98**; ncab: **25.06** | 0.08 | -1.03 tok/s | -4.0 % | loss |
|  | mbd | mbda: **26.14**; mbdb: **25.87** | 0.27 | -0.05 tok/s | -0.2 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 103.58 (109 steps); q8b: 103.42 (109 steps) | 0.16 | control | | |
|  | ncd | ncda: 157.98 (109 steps); ncdb: 123.05 (109 steps) | 34.93 | +37.01 ms | +35.8 % | loss |
|  | nca | ncaa: 119.34 (109 steps); ncab: 119.77 (109 steps) | 0.43 | +16.05 ms | +15.5 % | loss |
|  | mbd | mbda: 103.24 (109 steps); mbdb: 102.85 (109 steps) | 0.39 | -0.46 ms | -0.4 % | gain |
| 8,192 | q8 | q8a: 111.77 (73 steps); q8b: 111.52 (73 steps) | 0.25 | control | | |
|  | ncd | ncda: 111.67 (73 steps); ncdb: 111.53 (73 steps) | 0.13 | -0.05 ms | -0.0 % | negligible |
|  | nca | ncaa: 123.92 (73 steps); ncab: 120.21 (73 steps) | 3.71 | +10.42 ms | +9.3 % | loss |
|  | mbd | mbda: 111.34 (73 steps); mbdb: 121.00 (73 steps) | 9.66 | +4.52 ms | +4.1 % | negligible |
| 32,768 | q8 | q8a: 118.41 (90 steps); q8b: 118.82 (90 steps) | 0.41 | control | | |
|  | ncd | ncda: 118.45 (90 steps); ncdb: 118.68 (90 steps) | 0.24 | -0.05 ms | -0.0 % | negligible |
|  | nca | ncaa: 118.37 (90 steps); ncab: 118.45 (90 steps) | 0.08 | -0.21 ms | -0.2 % | negligible |
|  | mbd | mbda: 118.32 (90 steps); mbdb: 118.15 (90 steps) | 0.16 | -0.39 ms | -0.3 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 98.68 (108 steps); q8b: 98.75 (108 steps) | 0.07 | control | | |
|  | ncd | ncda: 99.38 (108 steps); ncdb: 98.72 (108 steps) | 0.66 | +0.33 ms | +0.3 % | negligible |
|  | nca | ncaa: 98.88 (108 steps); ncab: 98.62 (108 steps) | 0.26 | +0.03 ms | +0.0 % | negligible |
|  | mbd | mbda: 98.33 (108 steps); mbdb: 98.18 (108 steps) | 0.15 | -0.46 ms | -0.5 % | gain |
| 8,192 | q8 | q8a: 109.71 (72 steps); q8b: 109.29 (72 steps) | 0.42 | control | | |
|  | ncd | ncda: 108.86 (72 steps); ncdb: 108.91 (72 steps) | 0.05 | -0.61 ms | -0.6 % | gain |
|  | nca | ncaa: 108.72 (72 steps); ncab: 108.93 (72 steps) | 0.21 | -0.67 ms | -0.6 % | gain |
|  | mbd | mbda: 108.94 (72 steps); mbdb: 108.53 (72 steps) | 0.42 | -0.76 ms | -0.7 % | gain |
| 32,768 | q8 | q8a: 114.41 (90 steps); q8b: 114.63 (90 steps) | 0.22 | control | | |
|  | ncd | ncda: 114.57 (90 steps); ncdb: 114.56 (90 steps) | 0.02 | +0.05 ms | +0.0 % | negligible |
|  | nca | ncaa: 114.27 (90 steps); ncab: 114.54 (90 steps) | 0.26 | -0.11 ms | -0.1 % | negligible |
|  | mbd | mbda: 114.10 (90 steps); mbdb: 114.23 (90 steps) | 0.13 | -0.35 ms | -0.3 % | gain |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 53.5 (64 read on 0 cached); q8b: 51.0 (64 read on 0 cached) | 2.5 | control | | |
|  | ncd | ncda: 50.1 (64 read on 0 cached); ncdb: 50.9 (64 read on 0 cached) | 0.7 | -1.8 tok/s | -3.4 % | negligible |
|  | nca | ncaa: 47.7 (64 read on 0 cached); ncab: 50.7 (64 read on 0 cached) | 3.0 | -3.1 tok/s | -5.8 % | loss |
|  | mbd | mbda: 50.9 (64 read on 0 cached); mbdb: 51.1 (64 read on 0 cached) | 0.3 | -1.3 tok/s | -2.4 % | negligible |
| 8,192 | q8 | q8a: 217.2 (8128 read on 0 cached); q8b: 216.9 (8128 read on 0 cached) | 0.3 | control | | |
|  | ncd | ncda: 209.5 (8128 read on 0 cached); ncdb: 212.1 (8128 read on 0 cached) | 2.6 | -6.3 tok/s | -2.9 % | loss |
|  | nca | ncaa: 214.6 (8128 read on 0 cached); ncab: 203.3 (8128 read on 0 cached) | 11.4 | -8.1 tok/s | -3.7 % | negligible |
|  | mbd | mbda: 217.7 (8128 read on 0 cached); mbdb: 213.0 (8128 read on 0 cached) | 4.6 | -1.7 tok/s | -0.8 % | negligible |
| 32,768 | q8 | q8a: 188.4 (24836 read on 7868 cached); q8b: 185.0 (24836 read on 7868 cached) | 3.4 | control | | |
|  | ncd | ncda: 187.7 (24836 read on 7868 cached); ncdb: 187.8 (24836 read on 7868 cached) | 0.1 | +1.0 tok/s | +0.5 % | negligible |
|  | nca | ncaa: 186.9 (24836 read on 7868 cached); ncab: 188.7 (24836 read on 7868 cached) | 1.8 | +1.1 tok/s | +0.6 % | negligible |
|  | mbd | mbda: 184.7 (24836 read on 7868 cached); mbdb: 188.5 (24836 read on 7868 cached) | 3.7 | -0.1 tok/s | -0.1 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 147 of 321 (0.458), 2.35 a step, 103.6 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.7 ms a step); q8b: 147 of 321 (0.458), 2.35 a step, 103.4 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.8 ms a step) |
|  | ncd | ncda: 147 of 321 (0.458), 2.35 a step, 158.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.4 ms a step); ncdb: 147 of 321 (0.458), 2.35 a step, 123.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.7 ms a step) |
|  | nca | ncaa: 147 of 321 (0.458), 2.35 a step, 119.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.9 ms a step); ncab: 147 of 321 (0.458), 2.35 a step, 119.8 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step) |
|  | mbd | mbda: 147 of 321 (0.458), 2.35 a step, 103.2 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step); mbdb: 147 of 321 (0.458), 2.35 a step, 102.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.2 ms a step) |
| 8,192 | q8 | q8a: 183 of 216 (0.847), 3.51 a step, 111.8 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.7 ms a step); q8b: 183 of 216 (0.847), 3.51 a step, 111.5 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.3 ms a step) |
|  | ncd | ncda: 183 of 216 (0.847), 3.51 a step, 111.7 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step); ncdb: 183 of 216 (0.847), 3.51 a step, 111.5 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step) |
|  | nca | ncaa: 183 of 216 (0.847), 3.51 a step, 123.9 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.7 ms a step); ncab: 183 of 216 (0.847), 3.51 a step, 120.2 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step) |
|  | mbd | mbda: 183 of 216 (0.847), 3.51 a step, 111.3 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step); mbdb: 183 of 216 (0.847), 3.51 a step, 121.0 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.5 ms a step) |
| 32,768 | q8 | q8a: 166 of 265 (0.626), 2.84 a step, 118.4 ms a step; q8b: 166 of 265 (0.626), 2.84 a step, 118.8 ms a step |
|  | ncd | ncda: 166 of 265 (0.626), 2.84 a step, 118.4 ms a step; ncdb: 166 of 265 (0.626), 2.84 a step, 118.7 ms a step |
|  | nca | ncaa: 166 of 265 (0.626), 2.84 a step, 118.4 ms a step; ncab: 166 of 265 (0.626), 2.84 a step, 118.4 ms a step |
|  | mbd | mbda: 166 of 265 (0.626), 2.84 a step, 118.3 ms a step; mbdb: 166 of 265 (0.626), 2.84 a step, 118.2 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 26.01 tok/s, 159 of 285 (0.558), 2.64 a step, 101.5 ms a step; q8b: 25.64 tok/s, 159 of 285 (0.558), 2.64 a step, 102.9 ms a step |
|  | ncd | ncda: 23.74 tok/s, 159 of 285 (0.558), 2.64 a step, 111.2 ms a step; ncdb: 25.94 tok/s, 159 of 285 (0.558), 2.64 a step, 101.8 ms a step |
|  | nca | ncaa: 25.91 tok/s, 159 of 285 (0.558), 2.64 a step, 101.9 ms a step; ncab: 23.83 tok/s, 159 of 285 (0.558), 2.64 a step, 110.7 ms a step |
|  | mbd | mbda: 26.13 tok/s, 159 of 285 (0.558), 2.64 a step, 101.0 ms a step; mbdb: 26.10 tok/s, 159 of 285 (0.558), 2.64 a step, 101.1 ms a step |
| 8,192 | q8 | q8a: 20.72 tok/s, 159 of 284 (0.560), 2.64 a step, 127.4 ms a step; q8b: 23.05 tok/s, 159 of 284 (0.560), 2.64 a step, 114.5 ms a step |
|  | ncd | ncda: 23.08 tok/s, 159 of 284 (0.560), 2.64 a step, 114.4 ms a step; ncdb: 18.54 tok/s, 159 of 284 (0.560), 2.64 a step, 142.3 ms a step |
|  | nca | ncaa: 22.65 tok/s, 159 of 284 (0.560), 2.64 a step, 116.5 ms a step; ncab: 23.07 tok/s, 159 of 284 (0.560), 2.64 a step, 114.4 ms a step |
|  | mbd | mbda: 23.13 tok/s, 159 of 284 (0.560), 2.64 a step, 114.1 ms a step; mbdb: 22.98 tok/s, 159 of 284 (0.560), 2.64 a step, 114.9 ms a step |
| 32,768 | q8 | q8a: 21.06 tok/s, 156 of 294 (0.531), 2.56 a step, 121.6 ms a step; q8b: 21.60 tok/s, 156 of 294 (0.531), 2.56 a step, 118.5 ms a step |
|  | ncd | ncda: 20.15 tok/s, 156 of 294 (0.531), 2.56 a step, 127.0 ms a step; ncdb: 21.56 tok/s, 156 of 294 (0.531), 2.56 a step, 118.8 ms a step |
|  | nca | ncaa: 21.51 tok/s, 156 of 294 (0.531), 2.56 a step, 119.0 ms a step; ncab: 21.58 tok/s, 156 of 294 (0.531), 2.56 a step, 118.6 ms a step |
|  | mbd | mbda: 21.63 tok/s, 156 of 294 (0.531), 2.56 a step, 118.4 ms a step; mbdb: 20.17 tok/s, 156 of 294 (0.531), 2.56 a step, 126.9 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 32768 ids at depth 32,768; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 8,192: the same on every pass and load of every arm.
- Greedy reply at depth 32,768: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 32,768: 24836 on 7868 (checkpoint).
- Graph reallocations of the target, requests with one per load: q8a: 0 of 12 requests; ncda: 0 of 12 requests; ncaa: 0 of 12 requests; mbda: 0 of 12 requests; mbdb: 0 of 12 requests; ncab: 0 of 12 requests; ncdb: 0 of 12 requests; q8b: 0 of 12 requests.
