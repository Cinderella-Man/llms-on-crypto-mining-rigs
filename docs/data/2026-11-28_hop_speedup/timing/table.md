## The deep lane: q8, q8t, f32t, mbdt

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13238, commit 926fea4d4f).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: q8a, q8ta, f32ta, mbdta, mbdtb, f32tb, q8tb, q8b.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| q8 (control) | q8a, q8b | on | 131072 | `LLAMA_HOP_CAST=q8_0 GGML_CUDA_HOP_STAGED=1` |
| q8t | q8ta, q8tb | on | 131072 | `LLAMA_HOP_CAST=q8_0 GGML_CUDA_HOP_STAGED=1 GGML_CUDA_HOP_TIMING=1 GGML_CUDA_HOP_TIMING_FILE=/var/tmp/hops-timing/out/hoptiming-q8t-%p.csv` |
| f32t | f32ta, f32tb | on | 131072 | `GGML_CUDA_HOP_STAGED=1 GGML_CUDA_HOP_TIMING=1 GGML_CUDA_HOP_TIMING_FILE=/var/tmp/hops-timing/out/hoptiming-f32t-%p.csv` |
| mbdt | mbdta, mbdtb | on | 131072 | `LLAMA_HOP_CAST=q8_0 GGML_CUDA_HOP_STAGED=1 GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64 GGML_CUDA_HOP_TIMING=1 GGML_CUDA_HOP_TIMING_FILE=/var/tmp/hops-timing/out/hoptiming-mbdt-%p.csv` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `q8`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 22.71, 24.04 → **23.36** (42.81 ms a token); q8b: 22.64, 24.03 → **23.31** (42.90 ms a token) | 0.04 | control | | |
|  | q8t | q8ta: 22.59, 23.92 → **23.24** (43.03 ms a token); q8tb: 22.64, 23.92 → **23.26** (42.98 ms a token) | 0.03 | -0.08 tok/s | -0.4 % | loss |
|  | f32t | f32ta: 27.37, 29.47 → **28.38** (35.24 ms a token); f32tb: 27.43, 29.33 → **28.35** (35.27 ms a token) | 0.03 | +5.03 tok/s | +21.6 % | gain |
|  | mbdt | mbdta: 22.71, 23.98 → **23.33** (42.87 ms a token); mbdtb: 22.66, 23.99 → **23.31** (42.90 ms a token) | 0.02 | -0.02 tok/s | -0.1 % | negligible |
| 8,192 | q8 | q8a: 31.39, 32.71 → **32.04** (31.21 ms a token); q8b: 31.28, 32.66 → **31.96** (31.29 ms a token) | 0.08 | control | | |
|  | q8t | q8ta: 31.14, 32.50 → **31.80** (31.44 ms a token); q8tb: 31.27, 32.54 → **31.89** (31.36 ms a token) | 0.09 | -0.15 tok/s | -0.5 % | loss |
|  | f32t | f32ta: 27.49, 28.95 → **28.20** (35.46 ms a token); f32tb: 27.53, 28.78 → **28.14** (35.53 ms a token) | 0.05 | -3.83 tok/s | -12.0 % | loss |
|  | mbdt | mbdta: 31.33, 32.58 → **31.94** (31.31 ms a token); mbdtb: 31.14, 32.58 → **31.85** (31.40 ms a token) | 0.10 | -0.10 tok/s | -0.3 % | loss |
| 32,768 | q8 | q8a: 21.86, 24.86 → **23.27** (42.98 ms a token); q8b: 23.90, 24.79 → **24.34** (41.09 ms a token) | 1.07 | control | | |
|  | q8t | q8ta: 23.90, 24.77 → **24.33** (41.11 ms a token); q8tb: 23.78, 24.64 → **24.21** (41.31 ms a token) | 0.12 | +0.47 tok/s | +2.0 % | negligible |
|  | f32t | f32ta: 22.49, 23.66 → **23.06** (43.36 ms a token); f32tb: 22.47, 23.68 → **23.06** (43.37 ms a token) | 0.00 | -0.74 tok/s | -3.1 % | negligible |
|  | mbdt | mbdta: 23.64, 24.73 → **24.17** (41.37 ms a token); mbdtb: 23.92, 24.53 → **24.22** (41.28 ms a token) | 0.05 | +0.40 tok/s | +1.7 % | negligible |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | q8 | q8a: **25.64**; q8b: **26.02** | 0.39 | control | | |
|  | q8t | q8ta: **25.96**; q8tb: **25.94** | 0.02 | +0.12 tok/s | +0.5 % | negligible |
|  | f32t | f32ta: **26.30**; f32tb: **26.28** | 0.02 | +0.46 tok/s | +1.8 % | gain |
|  | mbdt | mbdta: **25.97**; mbdtb: **25.95** | 0.01 | +0.13 tok/s | +0.5 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 103.40 (109 steps); q8b: 103.75 (109 steps) | 0.35 | control | | |
|  | q8t | q8ta: 103.96 (109 steps); q8tb: 103.72 (109 steps) | 0.24 | +0.26 ms | +0.3 % | negligible |
|  | f32t | f32ta: 119.93 (78 steps); f32tb: 119.63 (78 steps) | 0.30 | +16.21 ms | +15.6 % | loss |
|  | mbdt | mbdta: 103.43 (109 steps); mbdtb: 103.64 (109 steps) | 0.21 | -0.04 ms | -0.0 % | negligible |
| 8,192 | q8 | q8a: 111.71 (73 steps); q8b: 112.11 (73 steps) | 0.40 | control | | |
|  | q8t | q8ta: 112.62 (73 steps); q8tb: 112.16 (73 steps) | 0.46 | +0.48 ms | +0.4 % | loss |
|  | f32t | f32ta: 127.58 (73 steps); f32tb: 127.38 (73 steps) | 0.20 | +15.57 ms | +13.9 % | loss |
|  | mbdt | mbdta: 111.93 (73 steps); mbdtb: 112.61 (73 steps) | 0.68 | +0.36 ms | +0.3 % | negligible |
| 32,768 | q8 | q8a: 130.09 (90 steps); q8b: 119.02 (90 steps) | 11.08 | control | | |
|  | q8t | q8ta: 119.01 (90 steps); q8tb: 119.60 (90 steps) | 0.59 | -5.25 ms | -4.2 % | negligible |
|  | f32t | f32ta: 133.90 (85 steps); f32tb: 134.05 (85 steps) | 0.15 | +9.42 ms | +7.6 % | negligible |
|  | mbdt | mbdta: 120.32 (90 steps); mbdtb: 118.91 (90 steps) | 1.41 | -4.94 ms | -4.0 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 98.62 (108 steps); q8b: 98.65 (108 steps) | 0.03 | control | | |
|  | q8t | q8ta: 99.08 (108 steps); q8tb: 99.10 (108 steps) | 0.02 | +0.46 ms | +0.5 % | loss |
|  | f32t | f32ta: 112.82 (77 steps); f32tb: 113.34 (77 steps) | 0.52 | +14.44 ms | +14.6 % | loss |
|  | mbdt | mbdta: 98.84 (108 steps); mbdtb: 98.80 (108 steps) | 0.04 | +0.19 ms | +0.2 % | loss |
| 8,192 | q8 | q8a: 108.70 (72 steps); q8b: 108.86 (72 steps) | 0.16 | control | | |
|  | q8t | q8ta: 109.40 (72 steps); q8tb: 109.26 (72 steps) | 0.14 | +0.55 ms | +0.5 % | loss |
|  | f32t | f32ta: 122.84 (72 steps); f32tb: 123.52 (72 steps) | 0.68 | +14.40 ms | +13.2 % | loss |
|  | mbdt | mbdta: 109.13 (72 steps); mbdtb: 109.12 (72 steps) | 0.02 | +0.35 ms | +0.3 % | loss |
| 32,768 | q8 | q8a: 114.43 (90 steps); q8b: 114.74 (90 steps) | 0.31 | control | | |
|  | q8t | q8ta: 114.83 (90 steps); q8tb: 115.43 (90 steps) | 0.59 | +0.55 ms | +0.5 % | negligible |
|  | f32t | f32ta: 130.37 (83 steps); f32tb: 130.24 (83 steps) | 0.13 | +15.72 ms | +13.7 % | loss |
|  | mbdt | mbdta: 115.00 (90 steps); mbdtb: 115.94 (90 steps) | 0.94 | +0.89 ms | +0.8 % | negligible |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 53.3 (64 read on 0 cached); q8b: 51.7 (64 read on 0 cached) | 1.6 | control | | |
|  | q8t | q8ta: 53.1 (64 read on 0 cached); q8tb: 52.9 (64 read on 0 cached) | 0.2 | +0.4 tok/s | +0.8 % | negligible |
|  | f32t | f32ta: 45.9 (64 read on 0 cached); f32tb: 44.8 (64 read on 0 cached) | 1.1 | -7.2 tok/s | -13.7 % | loss |
|  | mbdt | mbdta: 52.2 (64 read on 0 cached); mbdtb: 52.3 (64 read on 0 cached) | 0.1 | -0.3 tok/s | -0.6 % | negligible |
| 8,192 | q8 | q8a: 212.8 (8128 read on 0 cached); q8b: 214.5 (8128 read on 0 cached) | 1.6 | control | | |
|  | q8t | q8ta: 215.9 (8128 read on 0 cached); q8tb: 202.3 (8128 read on 0 cached) | 13.6 | -4.5 tok/s | -2.1 % | negligible |
|  | f32t | f32ta: 176.3 (8128 read on 0 cached); f32tb: 175.1 (8128 read on 0 cached) | 1.1 | -37.9 tok/s | -17.8 % | loss |
|  | mbdt | mbdta: 215.9 (8128 read on 0 cached); mbdtb: 212.9 (8128 read on 0 cached) | 2.9 | +0.7 tok/s | +0.3 % | negligible |
| 32,768 | q8 | q8a: 185.1 (24836 read on 7868 cached); q8b: 185.2 (24836 read on 7868 cached) | 0.1 | control | | |
|  | q8t | q8ta: 184.3 (24836 read on 7868 cached); q8tb: 187.8 (24836 read on 7868 cached) | 3.5 | +0.9 tok/s | +0.5 % | negligible |
|  | f32t | f32ta: 160.9 (24836 read on 7868 cached); f32tb: 161.3 (24836 read on 7868 cached) | 0.3 | -24.0 tok/s | -13.0 % | loss |
|  | mbdt | mbdta: 186.1 (24836 read on 7868 cached); mbdtb: 184.6 (24836 read on 7868 cached) | 1.6 | +0.2 tok/s | +0.1 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 147 of 321 (0.458), 2.35 a step, 103.4 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step); q8b: 147 of 321 (0.458), 2.35 a step, 103.7 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step) |
|  | q8t | q8ta: 147 of 321 (0.458), 2.35 a step, 104.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.1 ms a step); q8tb: 147 of 321 (0.458), 2.35 a step, 103.7 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.1 ms a step) |
|  | f32t | f32ta: 178 of 230 (0.774), 3.28 a step, 119.9 ms a step (pass 2: 179 of 227 (0.789), 3.32 a step, 112.8 ms a step); f32tb: 178 of 230 (0.774), 3.28 a step, 119.6 ms a step (pass 2: 179 of 227 (0.789), 3.32 a step, 113.3 ms a step) |
|  | mbdt | mbdta: 147 of 321 (0.458), 2.35 a step, 103.4 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.8 ms a step); mbdtb: 147 of 321 (0.458), 2.35 a step, 103.6 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.8 ms a step) |
| 8,192 | q8 | q8a: 183 of 216 (0.847), 3.51 a step, 111.7 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.7 ms a step); q8b: 183 of 216 (0.847), 3.51 a step, 112.1 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step) |
|  | q8t | q8ta: 183 of 216 (0.847), 3.51 a step, 112.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.4 ms a step); q8tb: 183 of 216 (0.847), 3.51 a step, 112.2 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.3 ms a step) |
|  | f32t | f32ta: 183 of 213 (0.859), 3.51 a step, 127.6 ms a step (pass 2: 184 of 210 (0.876), 3.56 a step, 122.8 ms a step); f32tb: 183 of 213 (0.859), 3.51 a step, 127.4 ms a step (pass 2: 184 of 210 (0.876), 3.56 a step, 123.5 ms a step) |
|  | mbdt | mbdta: 183 of 216 (0.847), 3.51 a step, 111.9 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.1 ms a step); mbdtb: 183 of 216 (0.847), 3.51 a step, 112.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.1 ms a step) |
| 32,768 | q8 | q8a: 166 of 265 (0.626), 2.84 a step, 130.1 ms a step; q8b: 166 of 265 (0.626), 2.84 a step, 119.0 ms a step |
|  | q8t | q8ta: 166 of 265 (0.626), 2.84 a step, 119.0 ms a step; q8tb: 166 of 265 (0.626), 2.84 a step, 119.6 ms a step |
|  | f32t | f32ta: 171 of 251 (0.681), 3.01 a step, 133.9 ms a step (pass 2: 173 of 245 (0.706), 3.08 a step, 130.4 ms a step); f32tb: 171 of 251 (0.681), 3.01 a step, 134.1 ms a step (pass 2: 173 of 245 (0.706), 3.08 a step, 130.2 ms a step) |
|  | mbdt | mbdta: 166 of 265 (0.626), 2.84 a step, 120.3 ms a step; mbdtb: 166 of 265 (0.626), 2.84 a step, 118.9 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 26.01 tok/s, 159 of 285 (0.558), 2.64 a step, 101.5 ms a step; q8b: 25.97 tok/s, 159 of 285 (0.558), 2.64 a step, 101.6 ms a step |
|  | q8t | q8ta: 25.86 tok/s, 159 of 285 (0.558), 2.64 a step, 102.1 ms a step; q8tb: 22.41 tok/s, 159 of 285 (0.558), 2.64 a step, 117.8 ms a step |
|  | f32t | f32ta: 24.17 tok/s, 166 of 263 (0.631), 2.84 a step, 117.7 ms a step; f32tb: 24.22 tok/s, 166 of 263 (0.631), 2.84 a step, 117.4 ms a step |
|  | mbdt | mbdta: 25.97 tok/s, 159 of 285 (0.558), 2.64 a step, 101.6 ms a step; mbdtb: 25.97 tok/s, 159 of 285 (0.558), 2.64 a step, 101.6 ms a step |
| 8,192 | q8 | q8a: 23.11 tok/s, 159 of 284 (0.560), 2.64 a step, 114.2 ms a step; q8b: 23.10 tok/s, 159 of 284 (0.560), 2.64 a step, 114.2 ms a step |
|  | q8t | q8ta: 22.93 tok/s, 159 of 284 (0.560), 2.64 a step, 115.1 ms a step; q8tb: 22.91 tok/s, 159 of 284 (0.560), 2.64 a step, 115.2 ms a step |
|  | f32t | f32ta: 23.17 tok/s, 171 of 250 (0.684), 3.01 a step, 130.0 ms a step; f32tb: 23.16 tok/s, 171 of 250 (0.684), 3.01 a step, 130.0 ms a step |
|  | mbdt | mbdta: 23.08 tok/s, 159 of 284 (0.560), 2.64 a step, 114.4 ms a step; mbdtb: 23.02 tok/s, 159 of 284 (0.560), 2.64 a step, 114.7 ms a step |
| 32,768 | q8 | q8a: 19.90 tok/s, 156 of 294 (0.531), 2.56 a step, 128.6 ms a step; q8b: 21.61 tok/s, 156 of 294 (0.531), 2.56 a step, 118.5 ms a step |
|  | q8t | q8ta: 21.44 tok/s, 156 of 294 (0.531), 2.56 a step, 119.4 ms a step; q8tb: 21.47 tok/s, 156 of 294 (0.531), 2.56 a step, 119.2 ms a step |
|  | f32t | f32ta: 18.24 tok/s, 171 of 252 (0.679), 3.01 a step, 165.1 ms a step; f32tb: 22.79 tok/s, 171 of 252 (0.679), 3.01 a step, 132.2 ms a step |
|  | mbdt | mbdta: 21.52 tok/s, 156 of 294 (0.531), 2.56 a step, 119.0 ms a step; mbdtb: 21.49 tok/s, 156 of 294 (0.531), 2.56 a step, 119.1 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 32768 ids at depth 32,768; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `q8` in f32t.**
- Greedy reply at depth 8,192: **differs from `q8` in f32t.**
- Greedy reply at depth 32,768: **differs from `q8` in f32t.**
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 32,768: 24836 on 7868 (checkpoint).
- Graph reallocations of the target, requests with one per load: q8a: 0 of 12 requests; q8ta: 0 of 12 requests; f32ta: 0 of 12 requests; mbdta: 0 of 12 requests; mbdtb: 0 of 12 requests; f32tb: 0 of 12 requests; q8tb: 0 of 12 requests; q8b: 0 of 12 requests.
