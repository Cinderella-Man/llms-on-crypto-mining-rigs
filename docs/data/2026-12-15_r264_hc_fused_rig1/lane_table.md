## The deep lane: pu, fu, pg, fg, fr, p1, f1

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13289, commit d9493e5742).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: pu1, fu1, pg, fg, fr, p1, f1, fu2, pu2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| pu (control) | pu1, pu2 | on | 131072 | — |
| fu | fu1, fu2 | on | 131072 | `GGML_CUDA_HC_FUSED=1` |
| pg | pg | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-pg.csv GGML_CUDA_PROFILE_MODE=group` |
| fg | fg | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-fg.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_HC_FUSED=1` |
| fr | fr | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-fr.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_HC_FUSED=1 GGML_CUDA_HC_FUSED_RW=2` |
| p1 | p1 | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-p1.csv GGML_CUDA_PROFILE_MODE=group` |
| f1 | f1 | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-f1.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_HC_FUSED=1` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `pu`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pu | pu1: 22.95, 23.99 → **23.46** (42.63 ms a token); pu2: 22.68, 23.97 → **23.31** (42.91 ms a token) | 0.15 | control | | |
|  | fu | fu1: 24.31, 25.31 → **24.80** (40.32 ms a token); fu2: 24.39, 25.33 → **24.85** (40.24 ms a token) | 0.05 | +1.44 tok/s | +6.2 % | gain |
|  | pg | pg: 17.67, 18.10 → **17.89** (55.91 ms a token) | — | -5.50 tok/s | -23.5 % | no class (one load) |
|  | fg | fg: 18.81, 20.67 → **19.70** (50.77 ms a token) | — | -3.69 tok/s | -15.8 % | no class (one load) |
|  | fr | fr: 20.14, 20.56 → **20.35** (49.14 ms a token) | — | -3.03 tok/s | -13.0 % | no class (one load) |
|  | p1 | p1: 12.79, 12.85 → **12.82** (77.99 ms a token) | — | -10.56 tok/s | -45.2 % | no class (one load) |
|  | f1 | f1: 13.47, 13.99 → **13.73** (72.85 ms a token) | — | -9.66 tok/s | -41.3 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | pu | pu1: **23.46**; pu2: **23.31** | 0.15 | control | | |
|  | fu | fu1: **24.80**; fu2: **24.85** | 0.05 | +1.44 tok/s | +6.2 % | gain |
|  | pg | pg: **17.89** | — | -5.50 tok/s | -23.5 % | no class (one load) |
|  | fg | fg: **19.70** | — | -3.69 tok/s | -15.8 % | no class (one load) |
|  | fr | fr: **20.35** | — | -3.03 tok/s | -13.0 % | no class (one load) |
|  | p1 | p1: **12.82** | — | -10.56 tok/s | -45.2 % | no class (one load) |
|  | f1 | f1: **13.73** | — | -9.66 tok/s | -41.3 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pu`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pu | pu1: 102.34 (109 steps); pu2: 103.55 (109 steps) | 1.21 | control | | |
|  | fu | fu1: 108.56 (97 steps); fu2: 108.23 (97 steps) | 0.33 | +5.44 ms | +5.3 % | loss |
|  | pg | pg: 132.89 (109 steps) | — | +29.94 ms | +29.1 % | no class (one load) |
|  | fg | fg: 140.30 (97 steps) | — | +37.35 ms | +36.3 % | no class (one load) |
|  | fr | fr: 131.05 (97 steps) | — | +28.10 ms | +27.3 % | no class (one load) |
|  | p1 | p1: 78.18 (256 steps) | — | -24.77 ms | -24.1 % | no class (the draft differs) |
|  | f1 | f1: 74.23 (256 steps) | — | -28.71 ms | -27.9 % | no class (the draft differs) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pu`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pu | pu1: 98.80 (108 steps); pu2: 98.90 (108 steps) | 0.10 | control | | |
|  | fu | fu1: 104.28 (97 steps); fu2: 104.19 (97 steps) | 0.09 | +5.38 ms | +5.4 % | loss |
|  | pg | pg: 130.94 (108 steps) | — | +32.09 ms | +32.5 % | no class (one load) |
|  | fg | fg: 127.68 (97 steps) | — | +28.83 ms | +29.2 % | no class (one load) |
|  | fr | fr: 128.35 (97 steps) | — | +29.50 ms | +29.8 % | no class (one load) |
|  | p1 | p1: 77.80 (256 steps) | — | -21.05 ms | -21.3 % | no class (the draft differs) |
|  | f1 | f1: 71.48 (256 steps) | — | -27.37 ms | -27.7 % | no class (the draft differs) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pu | pu1: 50.1 (64 read on 0 cached); pu2: 52.5 (64 read on 0 cached) | 2.5 | control | | |
|  | fu | fu1: 53.1 (64 read on 0 cached); fu2: 50.0 (64 read on 0 cached) | 3.1 | +0.2 tok/s | +0.5 % | negligible |
|  | pg | pg: 48.5 (64 read on 0 cached) | — | -2.8 tok/s | -5.5 % | no class (one load) |
|  | fg | fg: 46.5 (64 read on 0 cached) | — | -4.8 tok/s | -9.4 % | no class (one load) |
|  | fr | fr: 48.9 (64 read on 0 cached) | — | -2.4 tok/s | -4.8 % | no class (one load) |
|  | p1 | p1: 47.8 (64 read on 0 cached) | — | -3.5 tok/s | -6.8 % | no class (one load) |
|  | f1 | f1: 50.8 (64 read on 0 cached) | — | -0.5 tok/s | -1.1 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | pu | pu1: 147 of 321 (0.458), 2.35 a step, 102.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.8 ms a step); pu2: 147 of 321 (0.458), 2.35 a step, 103.6 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.9 ms a step) |
|  | fu | fu1: 159 of 288 (0.552), 2.64 a step, 108.6 ms a step (pass 2: 159 of 286 (0.556), 2.64 a step, 104.3 ms a step); fu2: 159 of 288 (0.552), 2.64 a step, 108.2 ms a step (pass 2: 159 of 286 (0.556), 2.64 a step, 104.2 ms a step) |
|  | pg | pg: 147 of 321 (0.458), 2.35 a step, 132.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 130.9 ms a step) |
|  | fg | fg: 159 of 288 (0.552), 2.64 a step, 140.3 ms a step (pass 2: 159 of 286 (0.556), 2.64 a step, 127.7 ms a step) |
|  | fr | fr: 159 of 288 (0.552), 2.64 a step, 131.1 ms a step (pass 2: 159 of 286 (0.556), 2.64 a step, 128.4 ms a step) |
|  | p1 | p1: no draft, 1.00 a step, 78.2 ms a step |
|  | f1 | f1: no draft, 1.00 a step, 74.2 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `pu` in fu, fg, fr, p1, f1.**
- Graph reallocations of the target, requests with one per load: pu1: 0 of 3 requests; fu1: 0 of 3 requests; pg: 0 of 3 requests; fg: 0 of 3 requests; fr: 0 of 3 requests; p1: 0 of 3 requests; f1: 0 of 3 requests; fu2: 0 of 3 requests; pu2: 0 of 3 requests.
