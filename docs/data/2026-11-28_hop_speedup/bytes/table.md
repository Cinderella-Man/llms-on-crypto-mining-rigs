## The deep lane: q8, f16, f32, drv

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13218, commit eee615cdb9).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: q8a, f16a, f32a, drva, drvb, f32b, f16b, q8b.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| q8 (control) | q8a, q8b | on | 131072 | `LLAMA_HOP_CAST=q8_0 GGML_CUDA_HOP_STAGED=1` |
| f16 | f16a, f16b | on | 131072 | `LLAMA_HOP_CAST=f16 GGML_CUDA_HOP_STAGED=1` |
| f32 | f32a, f32b | on | 131072 | `GGML_CUDA_HOP_STAGED=1` |
| drv | drva, drvb | on | 131072 | `LLAMA_HOP_CAST=q8_0 GGML_CUDA_HOP_STAGED=0` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `q8`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 22.80, 24.01 → **23.39** (42.75 ms a token); q8b: 22.77, 23.99 → **23.36** (42.80 ms a token) | 0.03 | control | | |
|  | f16 | f16a: 25.61, 28.12 → **26.81** (37.30 ms a token); f16b: 25.62, 28.11 → **26.81** (37.30 ms a token) | 0.00 | +3.43 tok/s | +14.7 % | gain |
|  | f32 | f32a: 27.58, 29.62 → **28.56** (35.01 ms a token); f32b: 27.62, 29.63 → **28.59** (34.97 ms a token) | 0.03 | +5.20 tok/s | +22.3 % | gain |
|  | drv | drva: 22.56, 23.81 → **23.17** (43.17 ms a token); drvb: 22.57, 23.75 → **23.14** (43.21 ms a token) | 0.02 | -0.22 tok/s | -0.9 % | loss |
| 8,192 | q8 | q8a: 31.36, 32.65 → **31.99** (31.26 ms a token); q8b: 31.45, 32.61 → **32.02** (31.23 ms a token) | 0.03 | control | | |
|  | f16 | f16a: 23.52, 27.71 → **25.44** (39.31 ms a token); f16b: 23.57, 27.67 → **25.45** (39.29 ms a token) | 0.01 | -6.56 tok/s | -20.5 % | loss |
|  | f32 | f32a: 27.80, 29.08 → **28.43** (35.18 ms a token); f32b: 26.14, 29.10 → **27.54** (36.31 ms a token) | 0.89 | -4.02 tok/s | -12.6 % | loss |
|  | drv | drva: 30.08, 32.47 → **31.23** (32.02 ms a token); drvb: 31.21, 32.44 → **31.81** (31.44 ms a token) | 0.58 | -0.49 tok/s | -1.5 % | negligible |
| 32,768 | q8 | q8a: 23.72, 24.84 → **24.27** (41.21 ms a token); q8b: 23.89, 24.84 → **24.36** (41.06 ms a token) | 0.09 | control | | |
|  | f16 | f16a: 25.90, 26.79 → **26.33** (37.97 ms a token); f16b: 25.77, 26.74 → **26.25** (38.10 ms a token) | 0.09 | +1.98 tok/s | +8.1 % | gain |
|  | f32 | f32a: 22.60, 24.05 → **23.30** (42.92 ms a token); f32b: 20.99, 24.01 → **22.40** (44.64 ms a token) | 0.90 | -1.46 tok/s | -6.0 % | loss |
|  | drv | drva: 23.79, 24.60 → **24.19** (41.34 ms a token); drvb: 23.86, 24.67 → **24.26** (41.23 ms a token) | 0.07 | -0.09 tok/s | -0.4 % | loss |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | q8 | q8a: **26.04**; q8b: **26.07** | 0.03 | control | | |
|  | f16 | f16a: **26.18**; f16b: **26.16** | 0.02 | +0.12 tok/s | +0.4 % | gain |
|  | f32 | f32a: **26.52**; f32b: **25.88** | 0.64 | +0.15 tok/s | +0.6 % | negligible |
|  | drv | drva: **25.75**; drvb: **25.89** | 0.15 | -0.23 tok/s | -0.9 % | loss |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 103.03 (109 steps); q8b: 103.17 (109 steps) | 0.14 | control | | |
|  | f16 | f16a: 105.23 (95 steps); f16b: 105.19 (95 steps) | 0.04 | +2.11 ms | +2.0 % | loss |
|  | f32 | f32a: 119.01 (78 steps); f32b: 118.81 (78 steps) | 0.20 | +15.81 ms | +15.3 % | loss |
|  | drv | drva: 104.13 (109 steps); drvb: 104.04 (109 steps) | 0.08 | +0.99 ms | +1.0 % | loss |
| 8,192 | q8 | q8a: 111.84 (73 steps); q8b: 111.49 (73 steps) | 0.34 | control | | |
|  | f16 | f16a: 122.32 (89 steps); f16b: 122.05 (89 steps) | 0.27 | +10.52 ms | +9.4 % | loss |
|  | f32 | f32a: 126.14 (73 steps); f32b: 134.17 (73 steps) | 8.03 | +18.49 ms | +16.6 % | loss |
|  | drv | drva: 116.57 (73 steps); drvb: 112.37 (73 steps) | 4.20 | +2.81 ms | +2.5 % | negligible |
| 32,768 | q8 | q8a: 119.91 (90 steps); q8b: 119.05 (90 steps) | 0.86 | control | | |
|  | f16 | f16a: 120.55 (82 steps); f16b: 121.14 (82 steps) | 0.59 | +1.37 ms | +1.1 % | loss |
|  | f32 | f32a: 133.29 (85 steps); f32b: 143.45 (85 steps) | 10.16 | +18.89 ms | +15.8 % | loss |
|  | drv | drva: 119.55 (90 steps); drvb: 119.24 (90 steps) | 0.32 | -0.08 ms | -0.1 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `q8`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 98.71 (108 steps); q8b: 98.79 (108 steps) | 0.09 | control | | |
|  | f16 | f16a: 101.14 (90 steps); f16b: 101.19 (90 steps) | 0.05 | +2.41 ms | +2.4 % | loss |
|  | f32 | f32a: 112.24 (77 steps); f32b: 112.20 (77 steps) | 0.04 | +13.47 ms | +13.6 % | loss |
|  | drv | drva: 99.56 (108 steps); drvb: 99.83 (108 steps) | 0.27 | +0.94 ms | +1.0 % | loss |
| 8,192 | q8 | q8a: 108.88 (72 steps); q8b: 109.03 (72 steps) | 0.15 | control | | |
|  | f16 | f16a: 111.32 (83 steps); f16b: 111.47 (83 steps) | 0.15 | +2.44 ms | +2.2 % | loss |
|  | f32 | f32a: 122.26 (72 steps); f32b: 122.19 (72 steps) | 0.08 | +13.27 ms | +12.2 % | loss |
|  | drv | drva: 109.50 (72 steps); drvb: 109.61 (72 steps) | 0.11 | +0.60 ms | +0.6 % | loss |
| 32,768 | q8 | q8a: 114.50 (90 steps); q8b: 114.51 (90 steps) | 0.01 | control | | |
|  | f16 | f16a: 116.55 (82 steps); f16b: 116.74 (82 steps) | 0.19 | +2.14 ms | +1.9 % | loss |
|  | f32 | f32a: 128.26 (83 steps); f32b: 128.46 (83 steps) | 0.19 | +13.85 ms | +12.1 % | loss |
|  | drv | drva: 115.62 (90 steps); drvb: 115.30 (90 steps) | 0.32 | +0.95 ms | +0.8 % | loss |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `q8` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | q8 | q8a: 52.4 (64 read on 0 cached); q8b: 51.7 (64 read on 0 cached) | 0.7 | control | | |
|  | f16 | f16a: 52.2 (64 read on 0 cached); f16b: 52.3 (64 read on 0 cached) | 0.1 | +0.2 tok/s | +0.4 % | negligible |
|  | f32 | f32a: 43.4 (64 read on 0 cached); f32b: 44.1 (64 read on 0 cached) | 0.7 | -8.3 tok/s | -16.0 % | loss |
|  | drv | drva: 51.2 (64 read on 0 cached); drvb: 52.2 (64 read on 0 cached) | 1.0 | -0.4 tok/s | -0.7 % | negligible |
| 8,192 | q8 | q8a: 215.9 (8128 read on 0 cached); q8b: 216.7 (8128 read on 0 cached) | 0.8 | control | | |
|  | f16 | f16a: 214.0 (8128 read on 0 cached); f16b: 214.6 (8128 read on 0 cached) | 0.7 | -2.0 tok/s | -0.9 % | loss |
|  | f32 | f32a: 177.8 (8128 read on 0 cached); f32b: 177.7 (8128 read on 0 cached) | 0.1 | -38.6 tok/s | -17.8 % | loss |
|  | drv | drva: 217.4 (8128 read on 0 cached); drvb: 219.0 (8128 read on 0 cached) | 1.6 | +1.9 tok/s | +0.9 % | gain |
| 32,768 | q8 | q8a: 188.3 (24836 read on 7868 cached); q8b: 187.8 (24836 read on 7868 cached) | 0.5 | control | | |
|  | f16 | f16a: 183.3 (24836 read on 7868 cached); f16b: 182.4 (24836 read on 7868 cached) | 0.9 | -5.2 tok/s | -2.8 % | loss |
|  | f32 | f32a: 164.1 (24836 read on 7868 cached); f32b: 163.4 (24836 read on 7868 cached) | 0.8 | -24.3 tok/s | -12.9 % | loss |
|  | drv | drva: 186.3 (24836 read on 7868 cached); drvb: 184.9 (24836 read on 7868 cached) | 1.4 | -2.4 tok/s | -1.3 % | loss |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 147 of 321 (0.458), 2.35 a step, 103.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.7 ms a step); q8b: 147 of 321 (0.458), 2.35 a step, 103.2 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.8 ms a step) |
|  | f16 | f16a: 161 of 282 (0.571), 2.69 a step, 105.2 ms a step (pass 2: 166 of 267 (0.622), 2.84 a step, 101.1 ms a step); f16b: 161 of 282 (0.571), 2.69 a step, 105.2 ms a step (pass 2: 166 of 267 (0.622), 2.84 a step, 101.2 ms a step) |
|  | f32 | f32a: 178 of 230 (0.774), 3.28 a step, 119.0 ms a step (pass 2: 179 of 227 (0.789), 3.32 a step, 112.2 ms a step); f32b: 178 of 230 (0.774), 3.28 a step, 118.8 ms a step (pass 2: 179 of 227 (0.789), 3.32 a step, 112.2 ms a step) |
|  | drv | drva: 147 of 321 (0.458), 2.35 a step, 104.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.6 ms a step); drvb: 147 of 321 (0.458), 2.35 a step, 104.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.8 ms a step) |
| 8,192 | q8 | q8a: 183 of 216 (0.847), 3.51 a step, 111.8 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 108.9 ms a step); q8b: 183 of 216 (0.847), 3.51 a step, 111.5 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.0 ms a step) |
|  | f16 | f16a: 167 of 261 (0.640), 2.88 a step, 122.3 ms a step (pass 2: 173 of 243 (0.712), 3.08 a step, 111.3 ms a step); f16b: 167 of 261 (0.640), 2.88 a step, 122.0 ms a step (pass 2: 173 of 243 (0.712), 3.08 a step, 111.5 ms a step) |
|  | f32 | f32a: 183 of 213 (0.859), 3.51 a step, 126.1 ms a step (pass 2: 184 of 210 (0.876), 3.56 a step, 122.3 ms a step); f32b: 183 of 213 (0.859), 3.51 a step, 134.2 ms a step (pass 2: 184 of 210 (0.876), 3.56 a step, 122.2 ms a step) |
|  | drv | drva: 183 of 216 (0.847), 3.51 a step, 116.6 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.5 ms a step); drvb: 183 of 216 (0.847), 3.51 a step, 112.4 ms a step (pass 2: 184 of 213 (0.864), 3.56 a step, 109.6 ms a step) |
| 32,768 | q8 | q8a: 166 of 265 (0.626), 2.84 a step, 119.9 ms a step; q8b: 166 of 265 (0.626), 2.84 a step, 119.1 ms a step |
|  | f16 | f16a: 174 of 242 (0.719), 3.12 a step, 120.6 ms a step; f16b: 174 of 242 (0.719), 3.12 a step, 121.1 ms a step |
|  | f32 | f32a: 171 of 251 (0.681), 3.01 a step, 133.3 ms a step (pass 2: 173 of 245 (0.706), 3.08 a step, 128.3 ms a step); f32b: 171 of 251 (0.681), 3.01 a step, 143.5 ms a step (pass 2: 173 of 245 (0.706), 3.08 a step, 128.5 ms a step) |
|  | drv | drva: 166 of 265 (0.626), 2.84 a step, 119.6 ms a step; drvb: 166 of 265 (0.626), 2.84 a step, 119.2 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | q8 | q8a: 25.98 tok/s, 159 of 285 (0.558), 2.64 a step, 101.6 ms a step; q8b: 25.99 tok/s, 159 of 285 (0.558), 2.64 a step, 101.6 ms a step |
|  | f16 | f16a: 20.74 tok/s, 141 of 340 (0.415), 2.23 a step, 107.3 ms a step; f16b: 20.73 tok/s, 141 of 340 (0.415), 2.23 a step, 107.4 ms a step |
|  | f32 | f32a: 24.36 tok/s, 166 of 263 (0.631), 2.84 a step, 116.8 ms a step; f32b: 24.40 tok/s, 166 of 263 (0.631), 2.84 a step, 116.6 ms a step |
|  | drv | drva: 25.83 tok/s, 159 of 285 (0.558), 2.64 a step, 102.2 ms a step; drvb: 25.80 tok/s, 159 of 285 (0.558), 2.64 a step, 102.3 ms a step |
| 8,192 | q8 | q8a: 21.29 tok/s, 159 of 284 (0.560), 2.64 a step, 124.0 ms a step; q8b: 21.13 tok/s, 159 of 284 (0.560), 2.64 a step, 124.9 ms a step |
|  | f16 | f16a: 22.75 tok/s, 165 of 267 (0.618), 2.81 a step, 123.7 ms a step; f16b: 24.45 tok/s, 165 of 267 (0.618), 2.81 a step, 115.1 ms a step |
|  | f32 | f32a: 21.66 tok/s, 171 of 250 (0.684), 3.01 a step, 139.1 ms a step; f32b: 23.33 tok/s, 171 of 250 (0.684), 3.01 a step, 129.1 ms a step |
|  | drv | drva: 23.00 tok/s, 159 of 284 (0.560), 2.64 a step, 114.7 ms a step; drvb: 22.98 tok/s, 159 of 284 (0.560), 2.64 a step, 114.9 ms a step |
| 32,768 | q8 | q8a: 21.67 tok/s, 156 of 294 (0.531), 2.56 a step, 118.2 ms a step; q8b: 21.65 tok/s, 156 of 294 (0.531), 2.56 a step, 118.3 ms a step |
|  | f16 | f16a: 22.03 tok/s, 159 of 286 (0.556), 2.64 a step, 119.8 ms a step; f16b: 21.93 tok/s, 159 of 286 (0.556), 2.64 a step, 120.4 ms a step |
|  | f32 | f32a: 21.36 tok/s, 171 of 252 (0.679), 3.01 a step, 141.0 ms a step; f32b: 23.02 tok/s, 171 of 252 (0.679), 3.01 a step, 130.9 ms a step |
|  | drv | drva: 18.76 tok/s, 156 of 294 (0.531), 2.56 a step, 136.5 ms a step; drvb: 21.50 tok/s, 156 of 294 (0.531), 2.56 a step, 119.1 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 8192 ids at depth 8,192, 32768 ids at depth 32,768; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `q8` in f16, f32.**
- Greedy reply at depth 8,192: **differs from `q8` in f16, f32.**
- Greedy reply at depth 32,768: **differs from `q8` in f16, f32.**
- Primes (read on cached, the cache's source): 8,192: 8128 on 0 (none); 32,768: 24836 on 7868 (checkpoint).
- Graph reallocations of the target, requests with one per load: q8a: 0 of 12 requests; f16a: 0 of 12 requests; f32a: 0 of 12 requests; drva: 0 of 12 requests; drvb: 0 of 12 requests; f32b: 0 of 12 requests; f16b: 0 of 12 requests; q8b: 0 of 12 requests.
