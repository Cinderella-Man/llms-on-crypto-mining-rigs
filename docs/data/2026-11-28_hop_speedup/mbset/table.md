## The deep lane: mbd, k4, k16, p1, p16

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13218, commit eee615cdb9).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: mbda, k4a, k16a, p1a, p16a, p16b, p1b, k16b, k4b, mbdb.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| mbd (control) | mbda, mbdb | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64` |
| k4 | k4a, k4b | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64 GGML_CUDA_HOP_MAILBOX_CHUNKS=4` |
| k16 | k16a, k16b | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64 GGML_CUDA_HOP_MAILBOX_CHUNKS=16` |
| p1 | p1a, p1b | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64 GGML_CUDA_HOP_MAILBOX_POLL_US=1` |
| p16 | p16a, p16b | on | 131072 | `GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64 GGML_CUDA_HOP_MAILBOX_POLL_US=16` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `mbd`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `mbd` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | mbd | mbda: 22.78, 24.10 → **23.42** (42.69 ms a token); mbdb: 22.77, 24.03 → **23.38** (42.76 ms a token) | 0.04 | control | | |
|  | k4 | k4a: 22.76, 24.11 → **23.42** (42.70 ms a token); k4b: 22.81, 24.09 → **23.44** (42.67 ms a token) | 0.02 | +0.02 tok/s | +0.1 % | negligible |
|  | k16 | k16a: 22.68, 24.02 → **23.33** (42.86 ms a token); k16b: 22.71, 24.03 → **23.35** (42.82 ms a token) | 0.02 | -0.06 tok/s | -0.3 % | loss |
|  | p1 | p1a: 22.72, 24.08 → **23.38** (42.77 ms a token); p1b: 22.79, 24.11 → **23.43** (42.68 ms a token) | 0.05 | +0.00 tok/s | +0.0 % | negligible |
|  | p16 | p16a: 22.73, 24.09 → **23.39** (42.75 ms a token); p16b: 22.75, 24.07 → **23.39** (42.76 ms a token) | 0.00 | -0.02 tok/s | -0.1 % | negligible |
| 8,192 | mbd | mbda: 31.31, 32.75 → **32.02** (31.24 ms a token); mbdb: 31.34, 32.68 → **32.00** (31.25 ms a token) | 0.02 | control | | |
|  | k4 | k4a: 31.31, 32.78 → **32.03** (31.22 ms a token); k4b: 31.44, 32.80 → **32.10** (31.15 ms a token) | 0.08 | +0.06 tok/s | +0.2 % | negligible |
|  | k16 | k16a: 31.35, 32.66 → **31.99** (31.26 ms a token); k16b: 31.34, 32.63 → **31.97** (31.28 ms a token) | 0.02 | -0.03 tok/s | -0.1 % | loss |
|  | p1 | p1a: 31.32, 32.68 → **31.98** (31.27 ms a token); p1b: 31.43, 32.74 → **32.07** (31.18 ms a token) | 0.09 | +0.02 tok/s | +0.1 % | negligible |
|  | p16 | p16a: 31.48, 32.71 → **32.08** (31.17 ms a token); p16b: 31.39, 32.69 → **32.03** (31.22 ms a token) | 0.05 | +0.05 tok/s | +0.1 % | negligible |
| 32,768 | mbd | mbda: 23.97, 24.88 → **24.42** (40.96 ms a token); mbdb: 24.00, 24.86 → **24.42** (40.95 ms a token) | 0.00 | control | | |
|  | k4 | k4a: 23.96, 24.63 → **24.29** (41.16 ms a token); k4b: 23.14, 24.86 → **23.97** (41.72 ms a token) | 0.32 | -0.29 tok/s | -1.2 % | negligible |
|  | k16 | k16a: 23.96, 24.79 → **24.37** (41.03 ms a token); k16b: 23.93, 24.81 → **24.36** (41.05 ms a token) | 0.01 | -0.05 tok/s | -0.2 % | loss |
|  | p1 | p1a: 24.07, 24.83 → **24.44** (40.91 ms a token); p1b: 23.98, 24.84 → **24.40** (40.98 ms a token) | 0.04 | +0.00 tok/s | +0.0 % | negligible |
|  | p16 | p16a: 24.00, 24.78 → **24.38** (41.01 ms a token); p16b: 24.02, 24.86 → **24.44** (40.92 ms a token) | 0.05 | -0.01 tok/s | -0.0 % | negligible |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `mbd` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | mbd | mbda: **26.11**; mbdb: **26.10** | 0.02 | control | | |
|  | k4 | k4a: **26.07**; k4b: **25.97** | 0.10 | -0.09 tok/s | -0.3 % | negligible |
|  | k16 | k16a: **26.05**; k16b: **26.05** | 0.00 | -0.05 tok/s | -0.2 % | loss |
|  | p1 | p1a: **26.10**; p1b: **26.12** | 0.02 | +0.01 tok/s | +0.0 % | negligible |
|  | p16 | p16a: **26.10**; p16b: **26.11** | 0.01 | +0.00 tok/s | +0.0 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `mbd`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `mbd` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | mbd | mbda: 103.09 (109 steps); mbdb: 103.13 (109 steps) | 0.04 | control | | |
|  | k4 | k4a: 103.17 (109 steps); k4b: 102.95 (109 steps) | 0.22 | -0.05 ms | -0.0 % | negligible |
|  | k16 | k16a: 103.54 (109 steps); k16b: 103.42 (109 steps) | 0.12 | +0.37 ms | +0.4 % | loss |
|  | p1 | p1a: 103.37 (109 steps); p1b: 103.07 (109 steps) | 0.30 | +0.11 ms | +0.1 % | negligible |
|  | p16 | p16a: 103.31 (109 steps); p16b: 103.25 (109 steps) | 0.06 | +0.17 ms | +0.2 % | loss |
| 8,192 | mbd | mbda: 111.99 (73 steps); mbdb: 111.88 (73 steps) | 0.11 | control | | |
|  | k4 | k4a: 112.01 (73 steps); k4b: 111.56 (73 steps) | 0.45 | -0.15 ms | -0.1 % | negligible |
|  | k16 | k16a: 111.85 (73 steps); k16b: 111.91 (73 steps) | 0.06 | -0.05 ms | -0.0 % | negligible |
|  | p1 | p1a: 111.97 (73 steps); p1b: 111.57 (73 steps) | 0.40 | -0.16 ms | -0.1 % | negligible |
|  | p16 | p16a: 111.42 (73 steps); p16b: 111.70 (73 steps) | 0.29 | -0.37 ms | -0.3 % | gain |
| 32,768 | mbd | mbda: 118.67 (90 steps); mbdb: 118.53 (90 steps) | 0.14 | control | | |
|  | k4 | k4a: 118.71 (90 steps); k4b: 122.93 (90 steps) | 4.22 | +2.22 ms | +1.9 % | negligible |
|  | k16 | k16a: 118.69 (90 steps); k16b: 118.86 (90 steps) | 0.16 | +0.18 ms | +0.1 % | loss |
|  | p1 | p1a: 118.17 (90 steps); p1b: 118.60 (90 steps) | 0.43 | -0.22 ms | -0.2 % | negligible |
|  | p16 | p16a: 118.52 (90 steps); p16b: 118.40 (90 steps) | 0.12 | -0.14 ms | -0.1 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `mbd`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `mbd` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | mbd | mbda: 98.36 (108 steps); mbdb: 98.64 (108 steps) | 0.29 | control | | |
|  | k4 | k4a: 98.33 (108 steps); k4b: 98.38 (108 steps) | 0.05 | -0.15 ms | -0.2 % | negligible |
|  | k16 | k16a: 98.68 (108 steps); k16b: 98.63 (108 steps) | 0.06 | +0.15 ms | +0.2 % | negligible |
|  | p1 | p1a: 98.42 (108 steps); p1b: 98.32 (108 steps) | 0.10 | -0.13 ms | -0.1 % | negligible |
|  | p16 | p16a: 98.42 (108 steps); p16b: 98.50 (108 steps) | 0.08 | -0.05 ms | -0.0 % | negligible |
| 8,192 | mbd | mbda: 108.57 (72 steps); mbdb: 108.80 (72 steps) | 0.22 | control | | |
|  | k4 | k4a: 108.46 (72 steps); k4b: 108.39 (72 steps) | 0.07 | -0.26 ms | -0.2 % | gain |
|  | k16 | k16a: 108.87 (72 steps); k16b: 108.96 (72 steps) | 0.09 | +0.23 ms | +0.2 % | loss |
|  | p1 | p1a: 108.81 (72 steps); p1b: 108.61 (72 steps) | 0.20 | +0.02 ms | +0.0 % | negligible |
|  | p16 | p16a: 108.71 (72 steps); p16b: 108.78 (72 steps) | 0.07 | +0.06 ms | +0.1 % | negligible |
| 32,768 | mbd | mbda: 114.32 (90 steps); mbdb: 114.43 (90 steps) | 0.11 | control | | |
|  | k4 | k4a: 115.47 (90 steps); k4b: 114.40 (90 steps) | 1.07 | +0.56 ms | +0.5 % | negligible |
|  | k16 | k16a: 114.74 (90 steps); k16b: 114.65 (90 steps) | 0.09 | +0.32 ms | +0.3 % | loss |
|  | p1 | p1a: 114.57 (90 steps); p1b: 114.52 (90 steps) | 0.05 | +0.17 ms | +0.1 % | loss |
|  | p16 | p16a: 114.79 (90 steps); p16b: 114.41 (90 steps) | 0.38 | +0.22 ms | +0.2 % | negligible |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `mbd` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | mbd | mbda: 51.4 (64 read on 0 cached); mbdb: 52.2 (64 read on 0 cached) | 0.7 | control | | |
|  | k4 | k4a: 51.8 (64 read on 0 cached); k4b: 51.0 (64 read on 0 cached) | 0.8 | -0.4 tok/s | -0.8 % | negligible |
|  | k16 | k16a: 50.3 (64 read on 0 cached); k16b: 51.1 (64 read on 0 cached) | 0.9 | -1.1 tok/s | -2.1 % | loss |
|  | p1 | p1a: 50.2 (64 read on 0 cached); p1b: 50.7 (64 read on 0 cached) | 0.5 | -1.4 tok/s | -2.7 % | loss |
|  | p16 | p16a: 50.3 (64 read on 0 cached); p16b: 50.7 (64 read on 0 cached) | 0.3 | -1.3 tok/s | -2.5 % | loss |
| 8,192 | mbd | mbda: 214.6 (8128 read on 0 cached); mbdb: 217.3 (8128 read on 0 cached) | 2.7 | control | | |
|  | k4 | k4a: 215.0 (8128 read on 0 cached); k4b: 216.0 (8128 read on 0 cached) | 1.0 | -0.4 tok/s | -0.2 % | negligible |
|  | k16 | k16a: 212.7 (8128 read on 0 cached); k16b: 214.1 (8128 read on 0 cached) | 1.4 | -2.5 tok/s | -1.2 % | negligible |
|  | p1 | p1a: 214.0 (8128 read on 0 cached); p1b: 217.4 (8128 read on 0 cached) | 3.4 | -0.2 tok/s | -0.1 % | negligible |
|  | p16 | p16a: 216.7 (8128 read on 0 cached); p16b: 214.6 (8128 read on 0 cached) | 2.1 | -0.3 tok/s | -0.1 % | negligible |
| 32,768 | mbd | mbda: 187.0 (24836 read on 7868 cached); mbdb: 184.2 (24836 read on 7868 cached) | 2.8 | control | | |
|  | k4 | k4a: 183.3 (24836 read on 7868 cached); k4b: 186.7 (24836 read on 7868 cached) | 3.3 | -0.6 tok/s | -0.3 % | negligible |
|  | k16 | k16a: 187.2 (24836 read on 7868 cached); k16b: 183.8 (24836 read on 7868 cached) | 3.4 | -0.1 tok/s | -0.1 % | negligible |
|  | p1 | p1a: 187.9 (24836 read on 7868 cached); p1b: 184.4 (24836 read on 7868 cached) | 3.4 | +0.6 tok/s | +0.3 % | negligible |
|  | p16 | p16a: 184.4 (24836 read on 7868 cached); p16b: 187.4 (24836 read on 7868 cached) | 3.1 | +0.3 tok/s | +0.2 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | mbd | mbda: 147 of 321 (0.458), 2.35 a step, 103.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.4 ms a step); mbdb: 147 of 321 (0.458), 2.35 a step, 103.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step) |
|  | k4 | k4a: 147 of 321 (0.458), 2.35 a step, 103.2 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step); k4b: 147 of 321 (0.458), 2.35 a step, 102.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.4 ms a step) |
|  | k16 | k16a: 147 of 321 (0.458), 2.35 a step, 103.5 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.7 ms a step); k16b: 147 of 321 (0.458), 2.35 a step, 103.4 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step) |
|  | p1 | p1a: 147 of 321 (0.458), 2.35 a step, 103.4 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.4 ms a step); p1b: 147 of 321 (0.458), 2.35 a step, 103.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.3 ms a step) |
|  | p16 | p16a: 147 of 321 (0.458), 2.35 a step, 103.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.4 ms a step); p16b: 147 of 321 (0.458), 2.35 a step, 103.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.5 ms a step) |
| 8,192 | mbd | mbda: 183 of 216 (0.847), 3.51 a step, 112.0 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.6 ms a step); mbdb: 183 of 216 (0.847), 3.51 a step, 111.9 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.8 ms a step) |
|  | k4 | k4a: 183 of 216 (0.847), 3.51 a step, 112.0 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.5 ms a step); k4b: 183 of 216 (0.847), 3.51 a step, 111.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.4 ms a step) |
|  | k16 | k16a: 183 of 216 (0.847), 3.51 a step, 111.8 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step); k16b: 183 of 216 (0.847), 3.51 a step, 111.9 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.0 ms a step) |
|  | p1 | p1a: 183 of 216 (0.847), 3.51 a step, 112.0 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.8 ms a step); p1b: 183 of 216 (0.847), 3.51 a step, 111.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.6 ms a step) |
|  | p16 | p16a: 183 of 216 (0.847), 3.51 a step, 111.4 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.7 ms a step); p16b: 183 of 216 (0.847), 3.51 a step, 111.7 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.8 ms a step) |
| 32,768 | mbd | mbda: 166 of 265 (0.626), 2.84 a step, 118.7 ms a step; mbdb: 166 of 265 (0.626), 2.84 a step, 118.5 ms a step |
|  | k4 | k4a: 166 of 265 (0.626), 2.84 a step, 118.7 ms a step; k4b: 166 of 265 (0.626), 2.84 a step, 122.9 ms a step |
|  | k16 | k16a: 166 of 265 (0.626), 2.84 a step, 118.7 ms a step; k16b: 166 of 265 (0.626), 2.84 a step, 118.9 ms a step |
|  | p1 | p1a: 166 of 265 (0.626), 2.84 a step, 118.2 ms a step; p1b: 166 of 265 (0.626), 2.84 a step, 118.6 ms a step |
|  | p16 | p16a: 166 of 265 (0.626), 2.84 a step, 118.5 ms a step; p16b: 166 of 265 (0.626), 2.84 a step, 118.4 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | mbd | mbda: 26.01 tok/s, 159 of 285 (0.558), 2.64 a step, 101.5 ms a step; mbdb: 26.10 tok/s, 159 of 285 (0.558), 2.64 a step, 101.1 ms a step |
|  | k4 | k4a: 25.98 tok/s, 159 of 285 (0.558), 2.64 a step, 101.6 ms a step; k4b: 26.11 tok/s, 159 of 285 (0.558), 2.64 a step, 101.1 ms a step |
|  | k16 | k16a: 25.97 tok/s, 159 of 285 (0.558), 2.64 a step, 101.6 ms a step; k16b: 26.05 tok/s, 159 of 285 (0.558), 2.64 a step, 101.3 ms a step |
|  | p1 | p1a: 26.02 tok/s, 159 of 285 (0.558), 2.64 a step, 101.4 ms a step; p1b: 26.12 tok/s, 159 of 285 (0.558), 2.64 a step, 101.0 ms a step |
|  | p16 | p16a: 26.07 tok/s, 159 of 285 (0.558), 2.64 a step, 101.2 ms a step; p16b: 26.05 tok/s, 159 of 285 (0.558), 2.64 a step, 101.3 ms a step |
| 8,192 | mbd | mbda: 23.05 tok/s, 159 of 284 (0.560), 2.64 a step, 114.5 ms a step; mbdb: 23.11 tok/s, 159 of 284 (0.560), 2.64 a step, 114.2 ms a step |
|  | k4 | k4a: 23.07 tok/s, 159 of 284 (0.560), 2.64 a step, 114.4 ms a step; k4b: 23.14 tok/s, 159 of 284 (0.560), 2.64 a step, 114.1 ms a step |
|  | k16 | k16a: 23.05 tok/s, 159 of 284 (0.560), 2.64 a step, 114.5 ms a step; k16b: 23.04 tok/s, 159 of 284 (0.560), 2.64 a step, 114.5 ms a step |
|  | p1 | p1a: 23.01 tok/s, 159 of 284 (0.560), 2.64 a step, 114.7 ms a step; p1b: 23.12 tok/s, 159 of 284 (0.560), 2.64 a step, 114.1 ms a step |
|  | p16 | p16a: 23.06 tok/s, 159 of 284 (0.560), 2.64 a step, 114.5 ms a step; p16b: 20.98 tok/s, 159 of 284 (0.560), 2.64 a step, 125.8 ms a step |
| 32,768 | mbd | mbda: 19.96 tok/s, 156 of 294 (0.531), 2.56 a step, 128.3 ms a step; mbdb: 21.62 tok/s, 156 of 294 (0.531), 2.56 a step, 118.4 ms a step |
|  | k4 | k4a: 21.53 tok/s, 156 of 294 (0.531), 2.56 a step, 118.9 ms a step; k4b: 19.82 tok/s, 156 of 294 (0.531), 2.56 a step, 129.2 ms a step |
|  | k16 | k16a: 19.90 tok/s, 156 of 294 (0.531), 2.56 a step, 128.6 ms a step; k16b: 21.54 tok/s, 156 of 294 (0.531), 2.56 a step, 118.9 ms a step |
|  | p1 | p1a: 20.12 tok/s, 156 of 294 (0.531), 2.56 a step, 127.3 ms a step; p1b: 21.57 tok/s, 156 of 294 (0.531), 2.56 a step, 118.7 ms a step |
|  | p16 | p16a: 21.61 tok/s, 156 of 294 (0.531), 2.56 a step, 118.4 ms a step; p16b: 21.62 tok/s, 156 of 294 (0.531), 2.56 a step, 118.4 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 32768 ids at depth 32,768; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 8,192: the same on every pass and load of every arm.
- Greedy reply at depth 32,768: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 32,768: 24836 on 7868 (checkpoint).
- Graph reallocations of the target, requests with one per load: mbda: 0 of 12 requests; k4a: 0 of 12 requests; k16a: 0 of 12 requests; p1a: 0 of 12 requests; p16a: 0 of 12 requests; p16b: 0 of 12 requests; p1b: 0 of 12 requests; k16b: 0 of 12 requests; k4b: 0 of 12 requests; mbdb: 0 of 12 requests.
