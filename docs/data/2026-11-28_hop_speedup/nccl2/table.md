## The deep lane: q8, ncd, nca, mbd

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13242, commit 6b71f2ebdd).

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
| 0 | q8 | q8a: 22.72, 24.00 → **23.34** (42.84 ms a token); q8b: 22.76, 24.04 → **23.38** (42.77 ms a token) | 0.04 | control | | |
|  | ncd | ncda: 16.22, 23.66 → **19.25** (51.96 ms a token); ncdb: 16.50, 23.85 → **19.50** (51.27 ms a token) | 0.26 | -3.99 tok/s | -17.1 % | loss |
|  | nca | ncaa: 16.23, 23.86 → **19.32** (51.76 ms a token); ncab: 16.95, 23.84 → **19.82** (50.46 ms a token) | 0.50 | -3.80 tok/s | -16.2 % | loss |
|  | mbd | mbda: 22.74, 23.88 → **23.30** (42.92 ms a token); mbdb: 22.76, 24.01 → **23.37** (42.79 ms a token) | 0.07 | -0.03 tok/s | -0.1 % | negligible |
| 8,192 | q8 | q8a: 31.53, 32.72 → **32.11** (31.14 ms a token); q8b: 31.34, 32.75 → **32.03** (31.22 ms a token) | 0.08 | control | | |
|  | ncd | ncda: 31.35, 32.59 → **31.96** (31.29 ms a token); ncdb: 29.26, 32.54 → **30.81** (32.46 ms a token) | 1.15 | -0.69 tok/s | -2.1 % | negligible |
|  | nca | ncaa: 31.37, 32.58 → **31.96** (31.29 ms a token); ncab: 31.41, 32.58 → **31.98** (31.27 ms a token) | 0.02 | -0.10 tok/s | -0.3 % | loss |
|  | mbd | mbda: 31.48, 32.79 → **32.12** (31.13 ms a token); mbdb: 31.50, 32.75 → **32.11** (31.14 ms a token) | 0.01 | +0.04 tok/s | +0.1 % | negligible |
| 32,768 | q8 | q8a: 24.00, 24.85 → **24.42** (40.95 ms a token); q8b: 24.06, 24.87 → **24.46** (40.89 ms a token) | 0.04 | control | | |
|  | ncd | ncda: 23.83, 24.60 → **24.21** (41.31 ms a token); ncdb: 23.75, 24.61 → **24.17** (41.37 ms a token) | 0.04 | -0.25 tok/s | -1.0 % | loss |
|  | nca | ncaa: 23.77, 24.59 → **24.17** (41.37 ms a token); ncab: 23.87, 24.58 → **24.22** (41.29 ms a token) | 0.05 | -0.24 tok/s | -1.0 % | loss |
|  | mbd | mbda: 23.79, 22.56 → **23.16** (43.18 ms a token); mbdb: 24.07, 24.91 → **24.48** (40.85 ms a token) | 1.32 | -0.62 tok/s | -2.5 % | negligible |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | q8 | q8a: **26.10**; q8b: **26.12** | 0.01 | control | | |
|  | ncd | ncda: **24.09**; ncdb: **23.98** | 0.10 | -2.07 tok/s | -7.9 % | loss |
|  | nca | ncaa: **24.11**; ncab: **24.39** | 0.27 | -1.86 tok/s | -7.1 % | loss |
|  | mbd | mbda: **25.59**; mbdb: **26.14** | 0.55 | -0.25 tok/s | -0.9 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 103.38 (109 steps); q8b: 103.17 (109 steps) | 0.20 | control | | |
|  | ncd | ncda: 144.80 (109 steps); ncdb: 142.34 (109 steps) | 2.46 | +40.30 ms | +39.0 % | loss |
|  | nca | ncaa: 144.69 (109 steps); ncab: 138.54 (109 steps) | 6.15 | +38.34 ms | +37.1 % | loss |
|  | mbd | mbda: 103.29 (109 steps); mbdb: 103.19 (109 steps) | 0.11 | -0.04 ms | -0.0 % | negligible |
| 8,192 | q8 | q8a: 111.23 (73 steps); q8b: 111.88 (73 steps) | 0.66 | control | | |
|  | ncd | ncda: 111.87 (73 steps); ncdb: 119.87 (73 steps) | 8.00 | +4.31 ms | +3.9 % | negligible |
|  | nca | ncaa: 111.79 (73 steps); ncab: 111.64 (73 steps) | 0.14 | +0.16 ms | +0.1 % | negligible |
|  | mbd | mbda: 111.40 (73 steps); mbdb: 111.34 (73 steps) | 0.06 | -0.18 ms | -0.2 % | negligible |
| 32,768 | q8 | q8a: 118.52 (90 steps); q8b: 118.24 (90 steps) | 0.29 | control | | |
|  | ncd | ncda: 119.35 (90 steps); ncdb: 119.77 (90 steps) | 0.42 | +1.18 ms | +1.0 % | loss |
|  | nca | ncaa: 119.67 (90 steps); ncab: 119.15 (90 steps) | 0.52 | +1.03 ms | +0.9 % | loss |
|  | mbd | mbda: 119.58 (90 steps); mbdb: 118.20 (90 steps) | 1.38 | +0.51 ms | +0.4 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 98.77 (108 steps); q8b: 98.61 (108 steps) | 0.16 | control | | |
|  | ncd | ncda: 100.18 (108 steps); ncdb: 99.40 (108 steps) | 0.77 | +1.10 ms | +1.1 % | loss |
|  | nca | ncaa: 99.37 (108 steps); ncab: 99.42 (108 steps) | 0.05 | +0.70 ms | +0.7 % | loss |
|  | mbd | mbda: 99.24 (108 steps); mbdb: 98.73 (108 steps) | 0.52 | +0.30 ms | +0.3 % | negligible |
| 8,192 | q8 | q8a: 108.68 (72 steps); q8b: 108.56 (72 steps) | 0.12 | control | | |
|  | ncd | ncda: 109.10 (72 steps); ncdb: 109.26 (72 steps) | 0.16 | +0.56 ms | +0.5 % | loss |
|  | nca | ncaa: 109.13 (72 steps); ncab: 109.14 (72 steps) | 0.01 | +0.52 ms | +0.5 % | loss |
|  | mbd | mbda: 108.43 (72 steps); mbdb: 108.56 (72 steps) | 0.12 | -0.12 ms | -0.1 % | negligible |
| 32,768 | q8 | q8a: 114.46 (90 steps); q8b: 114.39 (90 steps) | 0.07 | control | | |
|  | ncd | ncda: 115.64 (90 steps); ncdb: 115.56 (90 steps) | 0.07 | +1.18 ms | +1.0 % | loss |
|  | nca | ncaa: 115.66 (90 steps); ncab: 115.72 (90 steps) | 0.06 | +1.27 ms | +1.1 % | loss |
|  | mbd | mbda: 126.09 (90 steps); mbdb: 114.21 (90 steps) | 11.88 | +5.73 ms | +5.0 % | negligible |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 50.8 (64 read on 0 cached); q8b: 50.6 (64 read on 0 cached) | 0.2 | control | | |
|  | ncd | ncda: 47.3 (64 read on 0 cached); ncdb: 46.4 (64 read on 0 cached) | 0.9 | -3.9 tok/s | -7.7 % | loss |
|  | nca | ncaa: 46.6 (64 read on 0 cached); ncab: 50.8 (64 read on 0 cached) | 4.1 | -2.0 tok/s | -3.9 % | negligible |
|  | mbd | mbda: 50.4 (64 read on 0 cached); mbdb: 51.8 (64 read on 0 cached) | 1.4 | +0.4 tok/s | +0.7 % | negligible |
| 8,192 | q8 | q8a: 218.2 (8128 read on 0 cached); q8b: 215.4 (8128 read on 0 cached) | 2.9 | control | | |
|  | ncd | ncda: 203.1 (8128 read on 0 cached); ncdb: 192.2 (8128 read on 0 cached) | 10.9 | -19.2 tok/s | -8.8 % | loss |
|  | nca | ncaa: 203.2 (8128 read on 0 cached); ncab: 206.5 (8128 read on 0 cached) | 3.2 | -12.0 tok/s | -5.5 % | loss |
|  | mbd | mbda: 216.3 (8128 read on 0 cached); mbdb: 217.0 (8128 read on 0 cached) | 0.7 | -0.1 tok/s | -0.1 % | negligible |
| 32,768 | q8 | q8a: 188.2 (24836 read on 7868 cached); q8b: 186.5 (24836 read on 7868 cached) | 1.7 | control | | |
|  | ncd | ncda: 187.3 (24836 read on 7868 cached); ncdb: 188.1 (24836 read on 7868 cached) | 0.8 | +0.3 tok/s | +0.2 % | negligible |
|  | nca | ncaa: 189.7 (24836 read on 7868 cached); ncab: 190.3 (24836 read on 7868 cached) | 0.6 | +2.7 tok/s | +1.4 % | gain |
|  | mbd | mbda: 186.2 (24836 read on 7868 cached); mbdb: 185.3 (24836 read on 7868 cached) | 0.9 | -1.6 tok/s | -0.9 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 147 of 321 (0.458), 2.35 a step, 103.4 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.8 ms a step); q8b: 147 of 321 (0.458), 2.35 a step, 103.2 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step) |
|  | ncd | ncda: 147 of 321 (0.458), 2.35 a step, 144.8 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 100.2 ms a step); ncdb: 147 of 321 (0.458), 2.35 a step, 142.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.4 ms a step) |
|  | nca | ncaa: 147 of 321 (0.458), 2.35 a step, 144.7 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.4 ms a step); ncab: 147 of 321 (0.458), 2.35 a step, 138.5 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.4 ms a step) |
|  | mbd | mbda: 147 of 321 (0.458), 2.35 a step, 103.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.2 ms a step); mbdb: 147 of 321 (0.458), 2.35 a step, 103.2 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.7 ms a step) |
| 8,192 | q8 | q8a: 183 of 216 (0.847), 3.51 a step, 111.2 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.7 ms a step); q8b: 183 of 216 (0.847), 3.51 a step, 111.9 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.6 ms a step) |
|  | ncd | ncda: 183 of 216 (0.847), 3.51 a step, 111.9 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.1 ms a step); ncdb: 183 of 216 (0.847), 3.51 a step, 119.9 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.3 ms a step) |
|  | nca | ncaa: 183 of 216 (0.847), 3.51 a step, 111.8 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.1 ms a step); ncab: 183 of 216 (0.847), 3.51 a step, 111.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.1 ms a step) |
|  | mbd | mbda: 183 of 216 (0.847), 3.51 a step, 111.4 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.4 ms a step); mbdb: 183 of 216 (0.847), 3.51 a step, 111.3 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.6 ms a step) |
| 32,768 | q8 | q8a: 166 of 265 (0.626), 2.84 a step, 118.5 ms a step; q8b: 166 of 265 (0.626), 2.84 a step, 118.2 ms a step |
|  | ncd | ncda: 166 of 265 (0.626), 2.84 a step, 119.3 ms a step; ncdb: 166 of 265 (0.626), 2.84 a step, 119.8 ms a step |
|  | nca | ncaa: 166 of 265 (0.626), 2.84 a step, 119.7 ms a step; ncab: 166 of 265 (0.626), 2.84 a step, 119.1 ms a step |
|  | mbd | mbda: 166 of 265 (0.626), 2.84 a step, 119.6 ms a step; mbdb: 166 of 265 (0.626), 2.84 a step, 118.2 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 25.95 tok/s, 159 of 285 (0.558), 2.64 a step, 101.7 ms a step; q8b: 25.92 tok/s, 159 of 285 (0.558), 2.64 a step, 101.8 ms a step |
|  | ncd | ncda: 21.66 tok/s, 159 of 285 (0.558), 2.64 a step, 121.8 ms a step; ncdb: 20.14 tok/s, 159 of 285 (0.558), 2.64 a step, 131.0 ms a step |
|  | nca | ncaa: 21.74 tok/s, 159 of 285 (0.558), 2.64 a step, 121.4 ms a step; ncab: 23.39 tok/s, 159 of 285 (0.558), 2.64 a step, 112.8 ms a step |
|  | mbd | mbda: 26.05 tok/s, 159 of 285 (0.558), 2.64 a step, 101.3 ms a step; mbdb: 26.10 tok/s, 159 of 285 (0.558), 2.64 a step, 101.1 ms a step |
| 8,192 | q8 | q8a: 22.70 tok/s, 159 of 284 (0.560), 2.64 a step, 116.2 ms a step; q8b: 23.14 tok/s, 159 of 284 (0.560), 2.64 a step, 114.0 ms a step |
|  | ncd | ncda: 22.78 tok/s, 159 of 284 (0.560), 2.64 a step, 115.8 ms a step; ncdb: 22.44 tok/s, 159 of 284 (0.560), 2.64 a step, 117.6 ms a step |
|  | nca | ncaa: 22.87 tok/s, 159 of 284 (0.560), 2.64 a step, 115.4 ms a step; ncab: 21.12 tok/s, 159 of 284 (0.560), 2.64 a step, 125.0 ms a step |
|  | mbd | mbda: 23.16 tok/s, 159 of 284 (0.560), 2.64 a step, 113.9 ms a step; mbdb: 23.17 tok/s, 159 of 284 (0.560), 2.64 a step, 113.9 ms a step |
| 32,768 | q8 | q8a: 21.63 tok/s, 156 of 294 (0.531), 2.56 a step, 118.4 ms a step; q8b: 20.14 tok/s, 156 of 294 (0.531), 2.56 a step, 127.1 ms a step |
|  | ncd | ncda: 21.41 tok/s, 156 of 294 (0.531), 2.56 a step, 119.6 ms a step; ncdb: 19.87 tok/s, 156 of 294 (0.531), 2.56 a step, 128.8 ms a step |
|  | nca | ncaa: 20.02 tok/s, 156 of 294 (0.531), 2.56 a step, 127.9 ms a step; ncab: 21.49 tok/s, 156 of 294 (0.531), 2.56 a step, 119.1 ms a step |
|  | mbd | mbda: 20.05 tok/s, 156 of 294 (0.531), 2.56 a step, 127.7 ms a step; mbdb: 21.68 tok/s, 156 of 294 (0.531), 2.56 a step, 118.1 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 32768 ids at depth 32,768; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 8,192: the same on every pass and load of every arm.
- Greedy reply at depth 32,768: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 32,768: 24836 on 7868 (checkpoint).
- Graph reallocations of the target, requests with one per load: q8a: 0 of 12 requests; ncda: 0 of 12 requests; ncaa: 0 of 12 requests; mbda: 0 of 12 requests; mbdb: 0 of 12 requests; ncab: 0 of 12 requests; ncdb: 0 of 12 requests; q8b: 0 of 12 requests.
