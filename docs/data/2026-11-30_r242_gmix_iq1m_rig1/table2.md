## The deep lane: gg, pg, gu, pu

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-pmix-fast-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 12, commit b6e99bd11).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: gg2, pg2, gu2, pu2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| gg | gg2 | on | 65536 | `GGML_CUDA_PROFILE=<OUT>/gp-gg.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_MTOK_IQ_FAST=2 GGML_CUDA_MMQ_IQ1_M=1`, `-m <MODELS>/swift_q2_0_gmix_q2/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-pmix-fast-gmix-q2-00001-of-00003.gguf` |
| pg | pg2 | on | 65536 | `GGML_CUDA_PROFILE=<OUT>/gp-pg.csv GGML_CUDA_PROFILE_MODE=group` |
| gu | gu2 | on | 65536 | `GGML_CUDA_MTOK_IQ_FAST=2 GGML_CUDA_MMQ_IQ1_M=1`, `-m <MODELS>/swift_q2_0_gmix_q2/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-pmix-fast-gmix-q2-00001-of-00003.gguf` |
| pu (control) | pu2 | on | 65536 | — |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `pu`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gg | gg2: 19.46, 20.23 → **19.84** (50.41 ms a token) | — | -9.77 tok/s | -33.0 % | no class (one load) |
|  | pg | pg2: 21.84, 23.43 → **22.61** (44.24 ms a token) | — | -7.00 tok/s | -23.6 % | no class (one load) |
|  | gu | gu2: 24.53, 26.70 → **25.57** (39.11 ms a token) | — | -4.04 tok/s | -13.6 % | no class (one load) |
|  | pu | pu2: 28.22, 31.14 → **29.61** (33.78 ms a token) | — | control | | |
| 8,192 | gg | gg2: 18.03, 18.47 → **18.25** (54.80 ms a token) | — | -8.80 tok/s | -32.5 % | no class (one load) |
|  | pg | pg2: 20.10, 21.05 → **20.57** (48.62 ms a token) | — | -6.48 tok/s | -24.0 % | no class (one load) |
|  | gu | gu2: 23.26, 23.56 → **23.41** (42.72 ms a token) | — | -3.64 tok/s | -13.5 % | no class (one load) |
|  | pu | pu2: 26.02, 28.16 → **27.05** (36.97 ms a token) | — | control | | |
| 8,704 | gg | gg2: 19.97, 21.16 → **20.55** (48.66 ms a token) | — | -6.99 tok/s | -25.4 % | no class (one load) |
|  | pg | pg2: 21.64, 21.87 → **21.75** (45.97 ms a token) | — | -5.79 tok/s | -21.0 % | no class (one load) |
|  | gu | gu2: 24.74, 26.82 → **25.74** (38.85 ms a token) | — | -1.80 tok/s | -6.5 % | no class (one load) |
|  | pu | pu2: 27.11, 27.99 → **27.54** (36.31 ms a token) | — | control | | |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | gg | gg2: **19.50** | — | -8.53 tok/s | -30.4 % | no class (one load) |
|  | pg | pg2: **21.61** | — | -6.41 tok/s | -22.9 % | no class (one load) |
|  | gu | gu2: **24.86** | — | -3.16 tok/s | -11.3 % | no class (one load) |
|  | pu | pu2: **28.02** | — | control | | |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pu`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gg | gg2: 134.23 (98 steps) | — | +32.29 ms | +31.7 % | no class (one load) |
|  | pg | pg2: 131.72 (89 steps) | — | +29.78 ms | +29.2 % | no class (one load) |
|  | gu | gu2: 106.48 (98 steps) | — | +4.53 ms | +4.4 % | no class (one load) |
|  | pu | pu2: 101.94 (89 steps) | — | control | | |
| 8,192 | gg | gg2: 151.03 (94 steps) | — | +37.95 ms | +33.6 % | no class (one load) |
|  | pg | pg2: 146.37 (87 steps) | — | +33.29 ms | +29.4 % | no class (one load) |
|  | gu | gu2: 117.07 (94 steps) | — | +3.99 ms | +3.5 % | no class (one load) |
|  | pu | pu2: 113.08 (87 steps) | — | control | | |
| 8,704 | gg | gg2: 149.03 (86 steps) | — | +37.92 ms | +34.1 % | no class (one load) |
|  | pg | pg2: 139.17 (85 steps) | — | +28.06 ms | +25.3 % | no class (one load) |
|  | gu | gu2: 120.33 (86 steps) | — | +9.22 ms | +8.3 % | no class (one load) |
|  | pu | pu2: 111.11 (85 steps) | — | control | | |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pu`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gg | gg2: 131.85 (96 steps) | — | +38.43 ms | +41.1 % | no class (one load) |
|  | pg | pg2: 124.16 (88 steps) | — | +30.74 ms | +32.9 % | no class (one load) |
|  | gu | gu2: 99.88 (96 steps) | — | +6.46 ms | +6.9 % | no class (one load) |
|  | pu | pu2: 93.42 (88 steps) | — | control | | |
| 8,192 | gg | gg2: 147.46 (94 steps) | — | +39.24 ms | +36.3 % | no class (one load) |
|  | pg | pg2: 144.77 (84 steps) | — | +36.54 ms | +33.8 % | no class (one load) |
|  | gu | gu2: 115.61 (94 steps) | — | +7.38 ms | +6.8 % | no class (one load) |
|  | pu | pu2: 108.23 (84 steps) | — | control | | |
| 8,704 | gg | gg2: 145.77 (83 steps) | — | +38.18 ms | +35.5 % | no class (one load) |
|  | pg | pg2: 137.73 (85 steps) | — | +30.13 ms | +28.0 % | no class (one load) |
|  | gu | gu2: 114.99 (83 steps) | — | +7.40 ms | +6.9 % | no class (one load) |
|  | pu | pu2: 107.60 (85 steps) | — | control | | |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gg | gg2: 47.5 (64 read on 0 cached) | — | -7.9 tok/s | -14.3 % | no class (one load) |
|  | pg | pg2: 49.6 (64 read on 0 cached) | — | -5.8 tok/s | -10.4 % | no class (one load) |
|  | gu | gu2: 50.8 (64 read on 0 cached) | — | -4.5 tok/s | -8.2 % | no class (one load) |
|  | pu | pu2: 55.3 (64 read on 0 cached) | — | control | | |
| 8,192 | gg | gg2: 81.1 (8128 read on 0 cached) | — | -139.1 tok/s | -63.2 % | no class (one load) |
|  | pg | pg2: 80.6 (8128 read on 0 cached) | — | -139.6 tok/s | -63.4 % | no class (one load) |
|  | gu | gu2: 215.3 (8128 read on 0 cached) | — | -4.9 tok/s | -2.2 % | no class (one load) |
|  | pu | pu2: 220.2 (8128 read on 0 cached) | — | control | | |
| 8,704 | gg | gg2: 38.1 (1028 read on 7612 cached) | — | -116.5 tok/s | -75.3 % | no class (one load) |
|  | pg | pg2: 39.5 (1028 read on 7612 cached) | — | -115.1 tok/s | -74.5 % | no class (one load) |
|  | gu | gu2: 151.1 (1028 read on 7612 cached) | — | -3.6 tok/s | -2.3 % | no class (one load) |
|  | pu | pu2: 154.6 (1028 read on 7612 cached) | — | control | | |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | gg | gg2: 158 of 290 (0.545), 2.61 a step, 134.2 ms a step (pass 2: 160 of 285 (0.561), 2.67 a step, 131.8 ms a step) |
|  | pg | pg2: 167 of 261 (0.640), 2.88 a step, 131.7 ms a step (pass 2: 168 of 258 (0.651), 2.91 a step, 124.2 ms a step) |
|  | gu | gu2: 158 of 290 (0.545), 2.61 a step, 106.5 ms a step (pass 2: 160 of 285 (0.561), 2.67 a step, 99.9 ms a step) |
|  | pu | pu2: 167 of 261 (0.640), 2.88 a step, 101.9 ms a step (pass 2: 168 of 258 (0.651), 2.91 a step, 93.4 ms a step) |
| 8,192 | gg | gg2: 162 of 279 (0.581), 2.72 a step, 151.0 ms a step |
|  | pg | pg2: 169 of 257 (0.658), 2.94 a step, 146.4 ms a step (pass 2: 172 of 248 (0.694), 3.05 a step, 144.8 ms a step) |
|  | gu | gu2: 162 of 279 (0.581), 2.72 a step, 117.1 ms a step |
|  | pu | pu2: 169 of 257 (0.658), 2.94 a step, 113.1 ms a step (pass 2: 172 of 248 (0.694), 3.05 a step, 108.2 ms a step) |
| 8,704 | gg | gg2: 170 of 254 (0.669), 2.98 a step, 149.0 ms a step (pass 2: 173 of 245 (0.706), 3.08 a step, 145.8 ms a step) |
|  | pg | pg2: 171 of 249 (0.687), 3.01 a step, 139.2 ms a step |
|  | gu | gu2: 170 of 254 (0.669), 2.98 a step, 120.3 ms a step (pass 2: 173 of 245 (0.706), 3.08 a step, 115.0 ms a step) |
|  | pu | pu2: 171 of 249 (0.687), 3.01 a step, 111.1 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | gg | gg2: 19.01 tok/s, 157 of 294 (0.534), 2.59 a step, 136.0 ms a step |
|  | pg | pg2: 23.51 tok/s, 171 of 251 (0.681), 3.01 a step, 128.1 ms a step |
|  | gu | gu2: 24.82 tok/s, 157 of 294 (0.534), 2.59 a step, 104.2 ms a step |
|  | pu | pu2: 31.37 tok/s, 171 of 251 (0.681), 3.01 a step, 96.0 ms a step |
| 8,192 | gg | gg2: 19.14 tok/s, 172 of 248 (0.694), 3.05 a step, 159.3 ms a step |
|  | pg | pg2: 19.97 tok/s, 168 of 258 (0.651), 2.91 a step, 145.6 ms a step |
|  | gu | gu2: 25.84 tok/s, 172 of 248 (0.694), 3.05 a step, 117.9 ms a step |
|  | pu | pu2: 25.98 tok/s, 168 of 258 (0.651), 2.91 a step, 112.0 ms a step |
| 8,704 | gg | gg2: 18.99 tok/s, 171 of 252 (0.679), 3.01 a step, 158.6 ms a step |
|  | pg | pg2: 19.59 tok/s, 171 of 252 (0.679), 3.01 a step, 153.7 ms a step |
|  | gu | gu2: 25.88 tok/s, 171 of 252 (0.679), 3.01 a step, 116.4 ms a step |
|  | pu | pu2: 27.23 tok/s, 171 of 252 (0.679), 3.01 a step, 110.6 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 8704 ids at depth 8,704; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `pu` in gg, gu.**
- Greedy reply at depth 8,192: **differs from `pu` in gg, gu.**
- Greedy reply at depth 8,704: **differs from `pu` in gg, gu.**
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 8,704: 1028 on 7612 (checkpoint).
- Graph reallocations of the target, requests with one per load: gg2: 0 of 12 requests; pg2: 0 of 12 requests; gu2: 0 of 12 requests; pu2: 0 of 12 requests.
