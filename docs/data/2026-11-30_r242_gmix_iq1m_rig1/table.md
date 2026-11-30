## The deep lane: pg, gg, ph, gh, pu, gu, ou

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-pmix-fast-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 12, commit b6e99bd11).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: pg, gg, ph, gh, pu1, gu1, ou1.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| pg | pg | on | 65536 | `GGML_CUDA_PROFILE=<OUT>/gp-pg.csv GGML_CUDA_PROFILE_MODE=group` |
| gg | gg | on | 65536 | `GGML_CUDA_PROFILE=<OUT>/gp-gg.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_MTOK_IQ_FAST=2 GGML_CUDA_MMQ_IQ1_M=1`, `-m <MODELS>/swift_q2_0_gmix_q2/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-pmix-fast-gmix-q2-00001-of-00003.gguf` |
| ph | ph | on | 65536 | `GGML_CUDA_PROFILE_HOST=<OUT>/hp-ph.csv LLAMA_STEP_TRACE=<OUT>/st-ph.jsonl` |
| gh | gh | on | 65536 | `GGML_CUDA_PROFILE_HOST=<OUT>/hp-gh.csv LLAMA_STEP_TRACE=<OUT>/st-gh.jsonl GGML_CUDA_MTOK_IQ_FAST=2 GGML_CUDA_MMQ_IQ1_M=1`, `-m <MODELS>/swift_q2_0_gmix_q2/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-pmix-fast-gmix-q2-00001-of-00003.gguf` |
| pu (control) | pu1 | on | 65536 | — |
| gu | gu1 | on | 65536 | `GGML_CUDA_MTOK_IQ_FAST=2 GGML_CUDA_MMQ_IQ1_M=1`, `-m <MODELS>/swift_q2_0_gmix_q2/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-pmix-fast-gmix-q2-00001-of-00003.gguf` |
| ou | ou1 | on | 65536 | `GGML_CUDA_MTOK_IQ_FAST=2`, `-m <MODELS>/swift_q2_0_gmix_q2/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-pmix-fast-gmix-q2-00001-of-00003.gguf` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `pu`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 22.14, 22.95 → **22.54** (44.36 ms a token) | — | -7.05 tok/s | -23.8 % | no class (one load) |
|  | gg | gg: 19.37, 20.12 → **19.73** (50.67 ms a token) | — | -9.85 tok/s | -33.3 % | no class (one load) |
|  | ph | ph: 27.88, 31.00 → **29.36** (34.06 ms a token) | — | -0.23 tok/s | -0.8 % | no class (one load) |
|  | gh | gh: 24.26, 26.53 → **25.35** (39.45 ms a token) | — | -4.24 tok/s | -14.3 % | no class (one load) |
|  | pu | pu1: 28.14, 31.19 → **29.59** (33.80 ms a token) | — | control | | |
|  | gu | gu1: 24.47, 26.63 → **25.51** (39.20 ms a token) | — | -4.08 tok/s | -13.8 % | no class (one load) |
|  | ou | ou1: 23.47, 24.64 → **24.04** (41.59 ms a token) | — | -5.54 tok/s | -18.7 % | no class (one load) |
| 8,192 | pg | pg: 20.30, 21.13 → **20.70** (48.30 ms a token) | — | -5.41 tok/s | -20.7 % | no class (one load) |
|  | gg | gg: 18.37, 18.62 → **18.49** (54.07 ms a token) | — | -7.62 tok/s | -29.2 % | no class (one load) |
|  | ph | ph: 25.85, 28.11 → **26.93** (37.13 ms a token) | — | +0.82 tok/s | +3.1 % | no class (one load) |
|  | gh | gh: 23.05, 23.76 → **23.40** (42.73 ms a token) | — | -2.71 tok/s | -10.4 % | no class (one load) |
|  | pu | pu1: 24.34, 28.17 → **26.11** (38.30 ms a token) | — | control | | |
|  | gu | gu1: 23.22, 23.73 → **23.47** (42.61 ms a token) | — | -2.64 tok/s | -10.1 % | no class (one load) |
|  | ou | ou1: 22.11, 22.98 → **22.54** (44.37 ms a token) | — | -3.57 tok/s | -13.7 % | no class (one load) |
| 9,216 | pg | pg: 21.31, 21.55 → **21.43** (46.67 ms a token) | — | -5.76 tok/s | -21.2 % | no class (one load) |
|  | gg | gg: 22.90, 23.07 → **22.98** (43.51 ms a token) | — | -4.21 tok/s | -15.5 % | no class (one load) |
|  | ph | ph: 26.58, 27.65 → **27.10** (36.90 ms a token) | — | -0.09 tok/s | -0.3 % | no class (one load) |
|  | gh | gh: 28.29, 29.25 → **28.76** (34.77 ms a token) | — | +1.57 tok/s | +5.8 % | no class (one load) |
|  | pu | pu1: 26.79, 27.61 → **27.19** (36.78 ms a token) | — | control | | |
|  | gu | gu1: 28.44, 29.37 → **28.90** (34.61 ms a token) | — | +1.71 tok/s | +6.3 % | no class (one load) |
|  | ou | ou1: 29.13, 30.37 → **29.74** (33.63 ms a token) | — | +2.55 tok/s | +9.4 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | pg | pg: **21.53** | — | -6.02 tok/s | -21.9 % | no class (one load) |
|  | gg | gg: **20.24** | — | -7.32 tok/s | -26.6 % | no class (one load) |
|  | ph | ph: **27.75** | — | +0.20 tok/s | +0.7 % | no class (one load) |
|  | gh | gh: **25.65** | — | -1.90 tok/s | -6.9 % | no class (one load) |
|  | pu | pu1: **27.56** | — | control | | |
|  | gu | gu1: **25.77** | — | -1.79 tok/s | -6.5 % | no class (one load) |
|  | ou | ou1: **25.09** | — | -2.47 tok/s | -9.0 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pu`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 129.92 (89 steps) | — | +27.69 ms | +27.1 % | no class (one load) |
|  | gg | gg: 134.88 (98 steps) | — | +32.66 ms | +32.0 % | no class (one load) |
|  | ph | ph: 103.16 (89 steps) | — | +0.94 ms | +0.9 % | no class (one load) |
|  | gh | gh: 107.66 (98 steps) | — | +5.44 ms | +5.3 % | no class (one load) |
|  | pu | pu1: 102.22 (89 steps) | — | control | | |
|  | gu | gu1: 106.74 (98 steps) | — | +4.52 ms | +4.4 % | no class (one load) |
|  | ou | ou1: 103.86 (105 steps) | — | +1.64 ms | +1.6 % | no class (one load) |
| 8,192 | pg | pg: 144.99 (87 steps) | — | +24.08 ms | +19.9 % | no class (one load) |
|  | gg | gg: 148.27 (94 steps) | — | +27.37 ms | +22.6 % | no class (one load) |
|  | ph | ph: 113.83 (87 steps) | — | -7.08 ms | -5.9 % | no class (one load) |
|  | gh | gh: 118.13 (94 steps) | — | -2.78 ms | -2.3 % | no class (one load) |
|  | pu | pu1: 120.91 (87 steps) | — | control | | |
|  | gu | gu1: 117.31 (94 steps) | — | -3.60 ms | -3.0 % | no class (one load) |
|  | ou | ou1: 119.36 (97 steps) | — | -1.55 ms | -1.3 % | no class (one load) |
| 9,216 | pg | pg: 139.68 (86 steps) | — | +28.56 ms | +25.7 % | no class (one load) |
|  | gg | gg: 147.12 (76 steps) | — | +36.00 ms | +32.4 % | no class (one load) |
|  | ph | ph: 112.01 (86 steps) | — | +0.89 ms | +0.8 % | no class (one load) |
|  | gh | gh: 119.07 (76 steps) | — | +7.95 ms | +7.2 % | no class (one load) |
|  | pu | pu1: 111.12 (86 steps) | — | control | | |
|  | gu | gu1: 118.43 (76 steps) | — | +7.31 ms | +6.6 % | no class (one load) |
|  | ou | ou1: 118.77 (74 steps) | — | +7.65 ms | +6.9 % | no class (one load) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pu`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 126.73 (88 steps) | — | +33.46 ms | +35.9 % | no class (one load) |
|  | gg | gg: 132.56 (96 steps) | — | +39.30 ms | +42.1 % | no class (one load) |
|  | ph | ph: 93.84 (88 steps) | — | +0.57 ms | +0.6 % | no class (one load) |
|  | gh | gh: 100.52 (96 steps) | — | +7.26 ms | +7.8 % | no class (one load) |
|  | pu | pu1: 93.27 (88 steps) | — | control | | |
|  | gu | gu1: 100.12 (96 steps) | — | +6.86 ms | +7.4 % | no class (one load) |
|  | ou | ou1: 99.91 (104 steps) | — | +6.64 ms | +7.1 % | no class (one load) |
| 8,192 | pg | pg: 144.25 (84 steps) | — | +36.05 ms | +33.3 % | no class (one load) |
|  | gg | gg: 146.26 (94 steps) | — | +38.06 ms | +35.2 % | no class (one load) |
|  | ph | ph: 108.41 (84 steps) | — | +0.20 ms | +0.2 % | no class (one load) |
|  | gh | gh: 114.60 (94 steps) | — | +6.40 ms | +5.9 % | no class (one load) |
|  | pu | pu1: 108.20 (84 steps) | — | control | | |
|  | gu | gu1: 114.77 (94 steps) | — | +6.57 ms | +6.1 % | no class (one load) |
|  | ou | ou1: 114.84 (97 steps) | — | +6.64 ms | +6.1 % | no class (one load) |
| 9,216 | pg | pg: 138.15 (86 steps) | — | +30.31 ms | +28.1 % | no class (one load) |
|  | gg | gg: 145.99 (76 steps) | — | +38.15 ms | +35.4 % | no class (one load) |
|  | ph | ph: 107.67 (86 steps) | — | -0.16 ms | -0.1 % | no class (one load) |
|  | gh | gh: 115.17 (76 steps) | — | +7.33 ms | +6.8 % | no class (one load) |
|  | pu | pu1: 107.83 (86 steps) | — | control | | |
|  | gu | gu1: 114.70 (76 steps) | — | +6.87 ms | +6.4 % | no class (one load) |
|  | ou | ou1: 113.90 (74 steps) | — | +6.06 ms | +5.6 % | no class (one load) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 49.7 (64 read on 0 cached) | — | -5.8 tok/s | -10.5 % | no class (one load) |
|  | gg | gg: 46.0 (64 read on 0 cached) | — | -9.5 tok/s | -17.1 % | no class (one load) |
|  | ph | ph: 53.7 (64 read on 0 cached) | — | -1.8 tok/s | -3.2 % | no class (one load) |
|  | gh | gh: 50.9 (64 read on 0 cached) | — | -4.6 tok/s | -8.3 % | no class (one load) |
|  | pu | pu1: 55.5 (64 read on 0 cached) | — | control | | |
|  | gu | gu1: 51.6 (64 read on 0 cached) | — | -3.9 tok/s | -7.1 % | no class (one load) |
|  | ou | ou1: 47.8 (64 read on 0 cached) | — | -7.7 tok/s | -13.9 % | no class (one load) |
| 8,192 | pg | pg: 80.5 (8128 read on 0 cached) | — | -137.0 tok/s | -63.0 % | no class (one load) |
|  | gg | gg: 79.9 (8128 read on 0 cached) | — | -137.6 tok/s | -63.3 % | no class (one load) |
|  | ph | ph: 142.0 (8128 read on 0 cached) | — | -75.5 tok/s | -34.7 % | no class (one load) |
|  | gh | gh: 135.5 (8128 read on 0 cached) | — | -82.0 tok/s | -37.7 % | no class (one load) |
|  | pu | pu1: 217.5 (8128 read on 0 cached) | — | control | | |
|  | gu | gu1: 219.1 (8128 read on 0 cached) | — | +1.6 tok/s | +0.7 % | no class (one load) |
|  | ou | ou1: 144.4 (8128 read on 0 cached) | — | -73.0 tok/s | -33.6 % | no class (one load) |
| 9,216 | pg | pg: 70.1 (1540 read on 7612 cached) | — | -102.9 tok/s | -59.5 % | no class (one load) |
|  | gg | gg: 69.5 (1540 read on 7612 cached) | — | -103.5 tok/s | -59.8 % | no class (one load) |
|  | ph | ph: 101.4 (1540 read on 7612 cached) | — | -71.6 tok/s | -41.4 % | no class (one load) |
|  | gh | gh: 106.9 (1540 read on 7612 cached) | — | -66.0 tok/s | -38.2 % | no class (one load) |
|  | pu | pu1: 173.0 (1540 read on 7612 cached) | — | control | | |
|  | gu | gu1: 168.4 (1540 read on 7612 cached) | — | -4.6 tok/s | -2.7 % | no class (one load) |
|  | ou | ou1: 108.9 (1540 read on 7612 cached) | — | -64.0 tok/s | -37.0 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | pg | pg: 167 of 261 (0.640), 2.88 a step, 129.9 ms a step (pass 2: 168 of 258 (0.651), 2.91 a step, 126.7 ms a step) |
|  | gg | gg: 158 of 290 (0.545), 2.61 a step, 134.9 ms a step (pass 2: 160 of 285 (0.561), 2.67 a step, 132.6 ms a step) |
|  | ph | ph: 167 of 261 (0.640), 2.88 a step, 103.2 ms a step (pass 2: 168 of 258 (0.651), 2.91 a step, 93.8 ms a step) |
|  | gh | gh: 158 of 290 (0.545), 2.61 a step, 107.7 ms a step (pass 2: 160 of 285 (0.561), 2.67 a step, 100.5 ms a step) |
|  | pu | pu1: 167 of 261 (0.640), 2.88 a step, 102.2 ms a step (pass 2: 168 of 258 (0.651), 2.91 a step, 93.3 ms a step) |
|  | gu | gu1: 158 of 290 (0.545), 2.61 a step, 106.7 ms a step (pass 2: 160 of 285 (0.561), 2.67 a step, 100.1 ms a step) |
|  | ou | ou1: 151 of 312 (0.484), 2.44 a step, 103.9 ms a step (pass 2: 152 of 309 (0.492), 2.46 a step, 99.9 ms a step) |
| 8,192 | pg | pg: 169 of 257 (0.658), 2.94 a step, 145.0 ms a step (pass 2: 172 of 248 (0.694), 3.05 a step, 144.2 ms a step) |
|  | gg | gg: 162 of 279 (0.581), 2.72 a step, 148.3 ms a step |
|  | ph | ph: 169 of 257 (0.658), 2.94 a step, 113.8 ms a step (pass 2: 172 of 248 (0.694), 3.05 a step, 108.4 ms a step) |
|  | gh | gh: 162 of 279 (0.581), 2.72 a step, 118.1 ms a step |
|  | pu | pu1: 169 of 257 (0.658), 2.94 a step, 120.9 ms a step (pass 2: 172 of 248 (0.694), 3.05 a step, 108.2 ms a step) |
|  | gu | gu1: 162 of 279 (0.581), 2.72 a step, 117.3 ms a step |
|  | ou | ou1: 159 of 286 (0.556), 2.64 a step, 119.4 ms a step |
| 9,216 | pg | pg: 170 of 252 (0.675), 2.98 a step, 139.7 ms a step |
|  | gg | gg: 180 of 224 (0.804), 3.37 a step, 147.1 ms a step |
|  | ph | ph: 170 of 252 (0.675), 2.98 a step, 112.0 ms a step |
|  | gh | gh: 180 of 224 (0.804), 3.37 a step, 119.1 ms a step |
|  | pu | pu1: 170 of 252 (0.675), 2.98 a step, 111.1 ms a step |
|  | gu | gu1: 180 of 224 (0.804), 3.37 a step, 118.4 ms a step |
|  | ou | ou1: 182 of 218 (0.835), 3.46 a step, 118.8 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | pg | pg: 21.85 tok/s, 171 of 251 (0.681), 3.01 a step, 137.8 ms a step |
|  | gg | gg: 18.92 tok/s, 157 of 294 (0.534), 2.59 a step, 136.7 ms a step |
|  | ph | ph: 31.18 tok/s, 171 of 251 (0.681), 3.01 a step, 96.6 ms a step |
|  | gh | gh: 24.28 tok/s, 157 of 294 (0.534), 2.59 a step, 106.5 ms a step |
|  | pu | pu1: 28.27 tok/s, 171 of 251 (0.681), 3.01 a step, 106.5 ms a step |
|  | gu | gu1: 24.45 tok/s, 157 of 294 (0.534), 2.59 a step, 105.8 ms a step |
|  | ou | ou1: 20.60 tok/s, 137 of 354 (0.387), 2.15 a step, 104.4 ms a step |
| 8,192 | pg | pg: 18.61 tok/s, 168 of 258 (0.651), 2.91 a step, 156.3 ms a step |
|  | gg | gg: 19.11 tok/s, 172 of 248 (0.694), 3.05 a step, 159.5 ms a step |
|  | ph | ph: 25.51 tok/s, 168 of 258 (0.651), 2.91 a step, 114.0 ms a step |
|  | gh | gh: 25.61 tok/s, 172 of 248 (0.694), 3.05 a step, 119.0 ms a step |
|  | pu | pu1: 23.76 tok/s, 168 of 258 (0.651), 2.91 a step, 122.5 ms a step |
|  | gu | gu1: 25.73 tok/s, 172 of 248 (0.694), 3.05 a step, 118.4 ms a step |
|  | ou | ou1: 25.20 tok/s, 170 of 252 (0.675), 2.98 a step, 118.1 ms a step |
| 9,216 | pg | pg: 20.06 tok/s, 172 of 246 (0.699), 3.05 a step, 151.9 ms a step |
|  | gg | gg: 16.65 tok/s, 164 of 270 (0.607), 2.78 a step, 167.1 ms a step |
|  | ph | ph: 27.27 tok/s, 172 of 246 (0.699), 3.05 a step, 111.7 ms a step |
|  | gh | gh: 23.27 tok/s, 164 of 270 (0.607), 2.78 a step, 119.6 ms a step |
|  | pu | pu1: 27.52 tok/s, 172 of 246 (0.699), 3.05 a step, 110.7 ms a step |
|  | gu | gu1: 23.36 tok/s, 164 of 270 (0.607), 2.78 a step, 119.1 ms a step |
|  | ou | ou1: 25.10 tok/s, 168 of 261 (0.644), 2.91 a step, 115.9 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 9216 ids at depth 9,216; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `pu` in gg, gh, gu, ou.**
- Greedy reply at depth 8,192: **differs from `pu` in gg, gh, gu, ou.**
- Greedy reply at depth 9,216: **differs from `pu` in gg, gh, gu, ou.**
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 9,216: 1540 on 7612 (checkpoint).
- Graph reallocations of the target, requests with one per load: pg: 0 of 12 requests; gg: 0 of 12 requests; ph: 0 of 12 requests; gh: 0 of 12 requests; pu1: 0 of 12 requests; gu1: 0 of 12 requests; ou1: 0 of 12 requests.
