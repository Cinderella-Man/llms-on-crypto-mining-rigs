## The deep lane: q8, q8t, f32t, mbdt

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13241, commit c38235f989).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: q8a, q8ta, f32ta, mbdta, mbdtb, f32tb, q8tb, q8b.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| q8 (control) | q8a, q8b | on | 131072 | `LLAMA_HOP_CAST=q8_0 GGML_CUDA_HOP_STAGED=1` |
| q8t | q8ta, q8tb | on | 131072 | `LLAMA_HOP_CAST=q8_0 GGML_CUDA_HOP_STAGED=1 GGML_CUDA_HOP_TIMING=1 GGML_CUDA_HOP_TIMING_FILE=/var/tmp/hops-timing2/out/hoptiming-q8t-%p.csv` |
| f32t | f32ta, f32tb | on | 131072 | `GGML_CUDA_HOP_STAGED=1 GGML_CUDA_HOP_TIMING=1 GGML_CUDA_HOP_TIMING_FILE=/var/tmp/hops-timing2/out/hoptiming-f32t-%p.csv` |
| mbdt | mbdta, mbdtb | on | 131072 | `LLAMA_HOP_CAST=q8_0 GGML_CUDA_HOP_STAGED=1 GGML_CUDA_HOP_MAILBOX=1 GGML_CUDA_HOP_MAILBOX_MAX_KB=64 GGML_CUDA_HOP_TIMING=1 GGML_CUDA_HOP_TIMING_FILE=/var/tmp/hops-timing2/out/hoptiming-mbdt-%p.csv` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `q8`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 22.77, 24.01 → **23.37** (42.78 ms a token); q8b: 22.77, 23.99 → **23.36** (42.80 ms a token) | 0.01 | control | | |
|  | q8t | q8ta: 22.61, 23.90 → **23.24** (43.03 ms a token); q8tb: 22.70, 23.91 → **23.29** (42.93 ms a token) | 0.05 | -0.10 tok/s | -0.4 % | loss |
|  | f32t | f32ta: 27.43, 29.42 → **28.39** (35.22 ms a token); f32tb: 27.42, 29.44 → **28.40** (35.22 ms a token) | 0.00 | +5.03 tok/s | +21.5 % | gain |
|  | mbdt | mbdta: 22.74, 23.95 → **23.33** (42.87 ms a token); mbdtb: 22.76, 23.96 → **23.35** (42.83 ms a token) | 0.02 | -0.03 tok/s | -0.1 % | loss |
| 8,192 | q8 | q8a: 29.47, 32.66 → **30.98** (32.27 ms a token); q8b: 26.45, 32.63 → **29.22** (34.23 ms a token) | 1.77 | control | | |
|  | q8t | q8ta: 31.31, 32.58 → **31.93** (31.32 ms a token); q8tb: 31.34, 32.50 → **31.91** (31.34 ms a token) | 0.02 | +1.82 tok/s | +6.0 % | gain |
|  | f32t | f32ta: 25.72, 28.48 → **27.03** (37.00 ms a token); f32tb: 24.75, 28.96 → **26.69** (37.47 ms a token) | 0.34 | -3.24 tok/s | -10.8 % | loss |
|  | mbdt | mbdta: 31.39, 32.63 → **32.00** (31.25 ms a token); mbdtb: 30.15, 32.62 → **31.34** (31.91 ms a token) | 0.66 | +1.57 tok/s | +5.2 % | negligible |
| 32,768 | q8 | q8a: 24.06, 24.82 → **24.44** (40.92 ms a token); q8b: 23.99, 24.82 → **24.40** (40.98 ms a token) | 0.04 | control | | |
|  | q8t | q8ta: 23.77, 24.76 → **24.26** (41.23 ms a token); q8tb: 23.95, 24.73 → **24.33** (41.10 ms a token) | 0.08 | -0.12 tok/s | -0.5 % | loss |
|  | f32t | f32ta: 22.17, 23.91 → **23.01** (43.46 ms a token); f32tb: 22.48, 23.92 → **23.17** (43.15 ms a token) | 0.17 | -1.33 tok/s | -5.4 % | loss |
|  | mbdt | mbdta: 23.90, 24.78 → **24.33** (41.10 ms a token); mbdtb: 23.96, 24.68 → **24.32** (41.13 ms a token) | 0.01 | -0.09 tok/s | -0.4 % | loss |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | q8 | q8a: **25.87**; q8b: **25.42** | 0.44 | control | | |
|  | q8t | q8ta: **25.96**; q8tb: **26.00** | 0.05 | +0.34 tok/s | +1.3 % | negligible |
|  | f32t | f32ta: **25.93**; f32tb: **25.90** | 0.03 | +0.27 tok/s | +1.1 % | negligible |
|  | mbdt | mbdta: **26.04**; mbdtb: **25.89** | 0.15 | +0.32 tok/s | +1.3 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 103.14 (109 steps); q8b: 103.16 (109 steps) | 0.02 | control | | |
|  | q8t | q8ta: 103.85 (109 steps); q8tb: 103.45 (109 steps) | 0.40 | +0.50 ms | +0.5 % | loss |
|  | f32t | f32ta: 119.64 (78 steps); f32tb: 119.68 (78 steps) | 0.04 | +16.51 ms | +16.0 % | loss |
|  | mbdt | mbdta: 103.29 (109 steps); mbdtb: 103.17 (109 steps) | 0.12 | +0.08 ms | +0.1 % | negligible |
| 8,192 | q8 | q8a: 118.99 (73 steps); q8b: 132.59 (73 steps) | 13.60 | control | | |
|  | q8t | q8ta: 112.02 (73 steps); q8tb: 111.91 (73 steps) | 0.11 | -13.83 ms | -11.0 % | gain |
|  | f32t | f32ta: 136.37 (73 steps); f32tb: 141.68 (73 steps) | 5.31 | +13.24 ms | +10.5 % | negligible |
|  | mbdt | mbdta: 111.73 (73 steps); mbdtb: 116.30 (73 steps) | 4.58 | -11.77 ms | -9.4 % | negligible |
| 32,768 | q8 | q8a: 118.23 (90 steps); q8b: 118.56 (90 steps) | 0.33 | control | | |
|  | q8t | q8ta: 119.64 (90 steps); q8tb: 118.77 (90 steps) | 0.88 | +0.81 ms | +0.7 % | negligible |
|  | f32t | f32ta: 135.84 (85 steps); f32tb: 133.99 (85 steps) | 1.85 | +16.52 ms | +14.0 % | loss |
|  | mbdt | mbdta: 119.04 (90 steps); mbdtb: 118.71 (90 steps) | 0.33 | +0.48 ms | +0.4 % | loss |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 98.73 (108 steps); q8b: 98.79 (108 steps) | 0.06 | control | | |
|  | q8t | q8ta: 99.17 (108 steps); q8tb: 99.12 (108 steps) | 0.05 | +0.38 ms | +0.4 % | loss |
|  | f32t | f32ta: 112.99 (77 steps); f32tb: 112.94 (77 steps) | 0.05 | +14.21 ms | +14.4 % | loss |
|  | mbdt | mbdta: 98.97 (108 steps); mbdtb: 98.92 (108 steps) | 0.05 | +0.19 ms | +0.2 % | loss |
| 8,192 | q8 | q8a: 108.86 (72 steps); q8b: 108.96 (72 steps) | 0.10 | control | | |
|  | q8t | q8ta: 109.12 (72 steps); q8tb: 109.40 (72 steps) | 0.28 | +0.35 ms | +0.3 % | loss |
|  | f32t | f32ta: 124.86 (72 steps); f32tb: 122.78 (72 steps) | 2.07 | +14.91 ms | +13.7 % | loss |
|  | mbdt | mbdta: 108.96 (72 steps); mbdtb: 109.00 (72 steps) | 0.05 | +0.07 ms | +0.1 % | negligible |
| 32,768 | q8 | q8a: 114.59 (90 steps); q8b: 114.59 (90 steps) | 0.00 | control | | |
|  | q8t | q8ta: 114.89 (90 steps); q8tb: 115.03 (90 steps) | 0.14 | +0.37 ms | +0.3 % | loss |
|  | f32t | f32ta: 128.99 (83 steps); f32tb: 128.97 (83 steps) | 0.01 | +14.39 ms | +12.6 % | loss |
|  | mbdt | mbdta: 114.78 (90 steps); mbdtb: 115.25 (90 steps) | 0.47 | +0.42 ms | +0.4 % | negligible |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 51.8 (64 read on 0 cached); q8b: 53.2 (64 read on 0 cached) | 1.5 | control | | |
|  | q8t | q8ta: 52.4 (64 read on 0 cached); q8tb: 52.3 (64 read on 0 cached) | 0.1 | -0.2 tok/s | -0.3 % | negligible |
|  | f32t | f32ta: 46.1 (64 read on 0 cached); f32tb: 45.3 (64 read on 0 cached) | 0.8 | -6.8 tok/s | -12.9 % | loss |
|  | mbdt | mbdta: 51.7 (64 read on 0 cached); mbdtb: 53.5 (64 read on 0 cached) | 1.7 | +0.1 tok/s | +0.2 % | negligible |
| 8,192 | q8 | q8a: 211.6 (8128 read on 0 cached); q8b: 219.4 (8128 read on 0 cached) | 7.8 | control | | |
|  | q8t | q8ta: 220.8 (8128 read on 0 cached); q8tb: 220.4 (8128 read on 0 cached) | 0.3 | +5.1 tok/s | +2.4 % | negligible |
|  | f32t | f32ta: 180.6 (8128 read on 0 cached); f32tb: 178.3 (8128 read on 0 cached) | 2.3 | -36.0 tok/s | -16.7 % | loss |
|  | mbdt | mbdta: 219.8 (8128 read on 0 cached); mbdtb: 220.0 (8128 read on 0 cached) | 0.2 | +4.4 tok/s | +2.1 % | negligible |
| 32,768 | q8 | q8a: 188.6 (24836 read on 7868 cached); q8b: 188.4 (24836 read on 7868 cached) | 0.2 | control | | |
|  | q8t | q8ta: 185.8 (24836 read on 7868 cached); q8tb: 186.3 (24836 read on 7868 cached) | 0.5 | -2.5 tok/s | -1.3 % | loss |
|  | f32t | f32ta: 164.2 (24836 read on 7868 cached); f32tb: 164.3 (24836 read on 7868 cached) | 0.1 | -24.3 tok/s | -12.9 % | loss |
|  | mbdt | mbdta: 185.7 (24836 read on 7868 cached); mbdtb: 185.0 (24836 read on 7868 cached) | 0.6 | -3.2 tok/s | -1.7 % | loss |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 147 of 321 (0.458), 2.35 a step, 103.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.7 ms a step); q8b: 147 of 321 (0.458), 2.35 a step, 103.2 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.8 ms a step) |
|  | q8t | q8ta: 147 of 321 (0.458), 2.35 a step, 103.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.2 ms a step); q8tb: 147 of 321 (0.458), 2.35 a step, 103.5 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.1 ms a step) |
|  | f32t | f32ta: 178 of 230 (0.774), 3.28 a step, 119.6 ms a step (pass 2: 179 of 227 (0.789), 3.32 a step, 113.0 ms a step); f32tb: 178 of 230 (0.774), 3.28 a step, 119.7 ms a step (pass 2: 179 of 227 (0.789), 3.32 a step, 112.9 ms a step) |
|  | mbdt | mbdta: 147 of 321 (0.458), 2.35 a step, 103.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.0 ms a step); mbdtb: 147 of 321 (0.458), 2.35 a step, 103.2 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.9 ms a step) |
| 8,192 | q8 | q8a: 183 of 216 (0.847), 3.51 a step, 119.0 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step); q8b: 183 of 216 (0.847), 3.51 a step, 132.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.0 ms a step) |
|  | q8t | q8ta: 183 of 216 (0.847), 3.51 a step, 112.0 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.1 ms a step); q8tb: 183 of 216 (0.847), 3.51 a step, 111.9 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.4 ms a step) |
|  | f32t | f32ta: 183 of 213 (0.859), 3.51 a step, 136.4 ms a step (pass 2: 184 of 210 (0.876), 3.56 a step, 124.9 ms a step); f32tb: 183 of 213 (0.859), 3.51 a step, 141.7 ms a step (pass 2: 184 of 210 (0.876), 3.56 a step, 122.8 ms a step) |
|  | mbdt | mbdta: 183 of 216 (0.847), 3.51 a step, 111.7 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.0 ms a step); mbdtb: 183 of 216 (0.847), 3.51 a step, 116.3 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.0 ms a step) |
| 32,768 | q8 | q8a: 166 of 265 (0.626), 2.84 a step, 118.2 ms a step; q8b: 166 of 265 (0.626), 2.84 a step, 118.6 ms a step |
|  | q8t | q8ta: 166 of 265 (0.626), 2.84 a step, 119.6 ms a step; q8tb: 166 of 265 (0.626), 2.84 a step, 118.8 ms a step |
|  | f32t | f32ta: 171 of 251 (0.681), 3.01 a step, 135.8 ms a step (pass 2: 173 of 245 (0.706), 3.08 a step, 129.0 ms a step); f32tb: 171 of 251 (0.681), 3.01 a step, 134.0 ms a step (pass 2: 173 of 245 (0.706), 3.08 a step, 129.0 ms a step) |
|  | mbdt | mbdta: 166 of 265 (0.626), 2.84 a step, 119.0 ms a step; mbdtb: 166 of 265 (0.626), 2.84 a step, 118.7 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 26.08 tok/s, 159 of 285 (0.558), 2.64 a step, 101.2 ms a step; q8b: 26.02 tok/s, 159 of 285 (0.558), 2.64 a step, 101.4 ms a step |
|  | q8t | q8ta: 25.84 tok/s, 159 of 285 (0.558), 2.64 a step, 102.1 ms a step; q8tb: 25.92 tok/s, 159 of 285 (0.558), 2.64 a step, 101.8 ms a step |
|  | f32t | f32ta: 24.22 tok/s, 166 of 263 (0.631), 2.84 a step, 117.4 ms a step; f32tb: 24.27 tok/s, 166 of 263 (0.631), 2.84 a step, 117.2 ms a step |
|  | mbdt | mbdta: 26.02 tok/s, 159 of 285 (0.558), 2.64 a step, 101.4 ms a step; mbdtb: 26.01 tok/s, 159 of 285 (0.558), 2.64 a step, 101.5 ms a step |
| 8,192 | q8 | q8a: 22.72 tok/s, 159 of 284 (0.560), 2.64 a step, 116.2 ms a step; q8b: 21.34 tok/s, 159 of 284 (0.560), 2.64 a step, 123.7 ms a step |
|  | q8t | q8ta: 23.11 tok/s, 159 of 284 (0.560), 2.64 a step, 114.2 ms a step; q8tb: 23.05 tok/s, 159 of 284 (0.560), 2.64 a step, 114.5 ms a step |
|  | f32t | f32ta: 21.50 tok/s, 171 of 250 (0.684), 3.01 a step, 140.1 ms a step; f32tb: 21.51 tok/s, 171 of 250 (0.684), 3.01 a step, 140.0 ms a step |
|  | mbdt | mbdta: 23.11 tok/s, 159 of 284 (0.560), 2.64 a step, 114.2 ms a step; mbdtb: 23.15 tok/s, 159 of 284 (0.560), 2.64 a step, 114.0 ms a step |
| 32,768 | q8 | q8a: 20.19 tok/s, 156 of 294 (0.531), 2.56 a step, 126.8 ms a step; q8b: 20.19 tok/s, 156 of 294 (0.531), 2.56 a step, 126.8 ms a step |
|  | q8t | q8ta: 21.56 tok/s, 156 of 294 (0.531), 2.56 a step, 118.8 ms a step; q8tb: 21.58 tok/s, 156 of 294 (0.531), 2.56 a step, 118.6 ms a step |
|  | f32t | f32ta: 22.95 tok/s, 171 of 252 (0.679), 3.01 a step, 131.2 ms a step; f32tb: 22.96 tok/s, 171 of 252 (0.679), 3.01 a step, 131.2 ms a step |
|  | mbdt | mbdta: 19.91 tok/s, 156 of 294 (0.531), 2.56 a step, 128.6 ms a step; mbdtb: 21.57 tok/s, 156 of 294 (0.531), 2.56 a step, 118.7 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 32768 ids at depth 32,768; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `q8` in f32t.**
- Greedy reply at depth 8,192: **differs from `q8` in f32t.**
- Greedy reply at depth 32,768: **differs from `q8` in f32t.**
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 32,768: 24836 on 7868 (checkpoint).
- Graph reallocations of the target, requests with one per load: q8a: 0 of 12 requests; q8ta: 0 of 12 requests; f32ta: 0 of 12 requests; mbdta: 0 of 12 requests; mbdtb: 0 of 12 requests; f32tb: 0 of 12 requests; q8tb: 0 of 12 requests; q8b: 0 of 12 requests.
