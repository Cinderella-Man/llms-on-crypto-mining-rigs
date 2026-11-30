## The deep lane: mbd, t128, t512

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13218, commit eee615cdb9).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: mbda, t128a, t512a, t512b, t128b, mbdb.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| mbd (control) | mbda, mbdb | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64` |
| t128 | t128a, t128b | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64 GGML_CUDA_HOP_MAILBOX_THREADS=128` |
| t512 | t512a, t512b | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64 GGML_CUDA_HOP_MAILBOX_THREADS=512` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `mbd`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `mbd` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | mbd | mbda: 23.05, 24.08 → **23.55** (42.46 ms a token); mbdb: 22.75, 24.09 → **23.40** (42.73 ms a token) | 0.15 | control | | |
|  | t128 | t128a: 22.68, 24.10 → **23.37** (42.80 ms a token); t128b: 22.76, 24.07 → **23.39** (42.75 ms a token) | 0.03 | -0.10 tok/s | -0.4 % | negligible |
|  | t512 | t512a: 22.72, 24.09 → **23.39** (42.76 ms a token); t512b: 22.74, 24.09 → **23.39** (42.75 ms a token) | 0.01 | -0.09 tok/s | -0.4 % | negligible |
| 8,192 | mbd | mbda: 29.16, 32.73 → **30.84** (32.43 ms a token); mbdb: 31.42, 32.79 → **32.09** (31.16 ms a token) | 1.25 | control | | |
|  | t128 | t128a: 31.42, 32.72 → **32.06** (31.19 ms a token); t128b: 31.33, 32.80 → **32.05** (31.20 ms a token) | 0.01 | +0.59 tok/s | +1.9 % | negligible |
|  | t512 | t512a: 31.37, 32.76 → **32.05** (31.20 ms a token); t512b: 31.28, 32.82 → **32.03** (31.22 ms a token) | 0.02 | +0.57 tok/s | +1.8 % | negligible |
| 32,768 | mbd | mbda: 23.89, 24.86 → **24.36** (41.05 ms a token); mbdb: 24.00, 24.83 → **24.41** (40.97 ms a token) | 0.05 | control | | |
|  | t128 | t128a: 24.03, 24.82 → **24.42** (40.96 ms a token); t128b: 23.98, 24.90 → **24.43** (40.93 ms a token) | 0.02 | +0.04 tok/s | +0.2 % | negligible |
|  | t512 | t512a: 23.68, 24.88 → **24.26** (41.21 ms a token); t512b: 24.02, 24.86 → **24.43** (40.93 ms a token) | 0.17 | -0.04 tok/s | -0.2 % | negligible |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `mbd` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | mbd | mbda: **25.88**; mbdb: **26.12** | 0.24 | control | | |
|  | t128 | t128a: **26.10**; t128b: **26.11** | 0.01 | +0.11 tok/s | +0.4 % | negligible |
|  | t512 | t512a: **26.05**; t512b: **26.11** | 0.06 | +0.08 tok/s | +0.3 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `mbd`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `mbd` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | mbd | mbda: 101.91 (109 steps); mbdb: 103.23 (109 steps) | 1.33 | control | | |
|  | t128 | t128a: 103.55 (109 steps); t128b: 103.21 (109 steps) | 0.34 | +0.81 ms | +0.8 % | negligible |
|  | t512 | t512a: 103.36 (109 steps); t512b: 103.29 (109 steps) | 0.07 | +0.76 ms | +0.7 % | negligible |
| 8,192 | mbd | mbda: 120.27 (73 steps); mbdb: 111.61 (73 steps) | 8.67 | control | | |
|  | t128 | t128a: 111.61 (73 steps); t128b: 111.93 (73 steps) | 0.32 | -4.17 ms | -3.6 % | negligible |
|  | t512 | t512a: 111.79 (73 steps); t512b: 112.12 (73 steps) | 0.33 | -3.98 ms | -3.4 % | negligible |
| 32,768 | mbd | mbda: 119.08 (90 steps); mbdb: 118.53 (90 steps) | 0.55 | control | | |
|  | t128 | t128a: 118.39 (90 steps); t128b: 118.62 (90 steps) | 0.23 | -0.30 ms | -0.3 % | negligible |
|  | t512 | t512a: 120.14 (90 steps); t512b: 118.41 (90 steps) | 1.73 | +0.48 ms | +0.4 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `mbd`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `mbd` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | mbd | mbda: 98.43 (108 steps); mbdb: 98.40 (108 steps) | 0.04 | control | | |
|  | t128 | t128a: 98.37 (108 steps); t128b: 98.48 (108 steps) | 0.11 | +0.01 ms | +0.0 % | negligible |
|  | t512 | t512a: 98.38 (108 steps); t512b: 98.40 (108 steps) | 0.02 | -0.03 ms | -0.0 % | negligible |
| 8,192 | mbd | mbda: 108.64 (72 steps); mbdb: 108.43 (72 steps) | 0.21 | control | | |
|  | t128 | t128a: 108.66 (72 steps); t128b: 108.41 (72 steps) | 0.25 | -0.00 ms | -0.0 % | negligible |
|  | t512 | t512a: 108.54 (72 steps); t512b: 108.34 (72 steps) | 0.19 | -0.10 ms | -0.1 % | negligible |
| 32,768 | mbd | mbda: 114.43 (90 steps); mbdb: 114.54 (90 steps) | 0.10 | control | | |
|  | t128 | t128a: 114.62 (90 steps); t128b: 114.24 (90 steps) | 0.38 | -0.05 ms | -0.0 % | negligible |
|  | t512 | t512a: 114.31 (90 steps); t512b: 114.42 (90 steps) | 0.11 | -0.12 ms | -0.1 % | gain |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `mbd` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | mbd | mbda: 53.2 (64 read on 0 cached); mbdb: 50.8 (64 read on 0 cached) | 2.4 | control | | |
|  | t128 | t128a: 50.3 (64 read on 0 cached); t128b: 52.4 (64 read on 0 cached) | 2.1 | -0.7 tok/s | -1.3 % | negligible |
|  | t512 | t512a: 50.5 (64 read on 0 cached); t512b: 51.9 (64 read on 0 cached) | 1.4 | -0.8 tok/s | -1.6 % | negligible |
| 8,192 | mbd | mbda: 214.9 (8128 read on 0 cached); mbdb: 213.2 (8128 read on 0 cached) | 1.7 | control | | |
|  | t128 | t128a: 212.1 (8128 read on 0 cached); t128b: 214.4 (8128 read on 0 cached) | 2.3 | -0.8 tok/s | -0.4 % | negligible |
|  | t512 | t512a: 215.2 (8128 read on 0 cached); t512b: 214.6 (8128 read on 0 cached) | 0.7 | +0.9 tok/s | +0.4 % | negligible |
| 32,768 | mbd | mbda: 187.3 (24836 read on 7868 cached); mbdb: 184.7 (24836 read on 7868 cached) | 2.7 | control | | |
|  | t128 | t128a: 184.0 (24836 read on 7868 cached); t128b: 183.0 (24836 read on 7868 cached) | 1.1 | -2.5 tok/s | -1.3 % | negligible |
|  | t512 | t512a: 184.1 (24836 read on 7868 cached); t512b: 184.9 (24836 read on 7868 cached) | 0.8 | -1.5 tok/s | -0.8 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | mbd | mbda: 147 of 321 (0.458), 2.35 a step, 101.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.4 ms a step); mbdb: 147 of 321 (0.458), 2.35 a step, 103.2 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.4 ms a step) |
|  | t128 | t128a: 147 of 321 (0.458), 2.35 a step, 103.6 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.4 ms a step); t128b: 147 of 321 (0.458), 2.35 a step, 103.2 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.5 ms a step) |
|  | t512 | t512a: 147 of 321 (0.458), 2.35 a step, 103.4 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.4 ms a step); t512b: 147 of 321 (0.458), 2.35 a step, 103.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.4 ms a step) |
| 8,192 | mbd | mbda: 183 of 216 (0.847), 3.51 a step, 120.3 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.6 ms a step); mbdb: 183 of 216 (0.847), 3.51 a step, 111.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.4 ms a step) |
|  | t128 | t128a: 183 of 216 (0.847), 3.51 a step, 111.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.7 ms a step); t128b: 183 of 216 (0.847), 3.51 a step, 111.9 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.4 ms a step) |
|  | t512 | t512a: 183 of 216 (0.847), 3.51 a step, 111.8 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.5 ms a step); t512b: 183 of 216 (0.847), 3.51 a step, 112.1 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.3 ms a step) |
| 32,768 | mbd | mbda: 166 of 265 (0.626), 2.84 a step, 119.1 ms a step; mbdb: 166 of 265 (0.626), 2.84 a step, 118.5 ms a step |
|  | t128 | t128a: 166 of 265 (0.626), 2.84 a step, 118.4 ms a step; t128b: 166 of 265 (0.626), 2.84 a step, 118.6 ms a step |
|  | t512 | t512a: 166 of 265 (0.626), 2.84 a step, 120.1 ms a step; t512b: 166 of 265 (0.626), 2.84 a step, 118.4 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | mbd | mbda: 23.94 tok/s, 159 of 285 (0.558), 2.64 a step, 110.3 ms a step; mbdb: 26.08 tok/s, 159 of 285 (0.558), 2.64 a step, 101.2 ms a step |
|  | t128 | t128a: 25.97 tok/s, 159 of 285 (0.558), 2.64 a step, 101.6 ms a step; t128b: 26.06 tok/s, 159 of 285 (0.558), 2.64 a step, 101.3 ms a step |
|  | t512 | t512a: 26.07 tok/s, 159 of 285 (0.558), 2.64 a step, 101.3 ms a step; t512b: 26.05 tok/s, 159 of 285 (0.558), 2.64 a step, 101.3 ms a step |
| 8,192 | mbd | mbda: 22.87 tok/s, 159 of 284 (0.560), 2.64 a step, 115.4 ms a step; mbdb: 23.13 tok/s, 159 of 284 (0.560), 2.64 a step, 114.1 ms a step |
|  | t128 | t128a: 22.87 tok/s, 159 of 284 (0.560), 2.64 a step, 115.4 ms a step; t128b: 23.07 tok/s, 159 of 284 (0.560), 2.64 a step, 114.4 ms a step |
|  | t512 | t512a: 23.03 tok/s, 159 of 284 (0.560), 2.64 a step, 114.6 ms a step; t512b: 23.07 tok/s, 159 of 284 (0.560), 2.64 a step, 114.4 ms a step |
| 32,768 | mbd | mbda: 21.60 tok/s, 156 of 294 (0.531), 2.56 a step, 118.5 ms a step; mbdb: 21.61 tok/s, 156 of 294 (0.531), 2.56 a step, 118.5 ms a step |
|  | t128 | t128a: 21.57 tok/s, 156 of 294 (0.531), 2.56 a step, 118.7 ms a step; t128b: 21.54 tok/s, 156 of 294 (0.531), 2.56 a step, 118.8 ms a step |
|  | t512 | t512a: 19.81 tok/s, 156 of 294 (0.531), 2.56 a step, 129.2 ms a step; t512b: 21.62 tok/s, 156 of 294 (0.531), 2.56 a step, 118.4 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 32768 ids at depth 32,768; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 8,192: the same on every pass and load of every arm.
- Greedy reply at depth 32,768: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 32,768: 24836 on 7868 (checkpoint).
- Graph reallocations of the target, requests with one per load: mbda: 0 of 12 requests; t128a: 0 of 12 requests; t512a: 0 of 12 requests; t512b: 0 of 12 requests; t128b: 0 of 12 requests; mbdb: 0 of 12 requests.
