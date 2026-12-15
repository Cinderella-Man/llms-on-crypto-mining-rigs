## The deep lane: pg, g1, g2, g4, p1, b1

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13291, commit c29b65366a).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: pg, g1, g2, g4, p1, b1.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| pg (control) | pg | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-pg.csv GGML_CUDA_PROFILE_MODE=group` |
| g1 | g1 | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-g1.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_FLOOR_CG=1 GGML_CUDA_GDN_AB=1` |
| g2 | g2 | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-g2.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_FLOOR_CG=2 GGML_CUDA_GDN_AB=1` |
| g4 | g4 | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-g4.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_FLOOR_CG=4 GGML_CUDA_GDN_AB=1` |
| p1 | p1 | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-p1.csv GGML_CUDA_PROFILE_MODE=group` |
| b1 | b1 | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-b1.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_FLOOR_CG=2 GGML_CUDA_GDN_AB=1` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `pg`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `pg` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 17.53, 17.55 → **17.54** (57.00 ms a token) | — | control | | |
|  | g1 | g1: 17.55, 18.75 → **18.13** (55.16 ms a token) | — | +0.59 tok/s | +3.3 % | no class (one load) |
|  | g2 | g2: 18.35, 18.71 → **18.53** (53.97 ms a token) | — | +0.98 tok/s | +5.6 % | no class (one load) |
|  | g4 | g4: 18.13, 18.22 → **18.17** (55.02 ms a token) | — | +0.63 tok/s | +3.6 % | no class (one load) |
|  | p1 | p1: 12.22, 12.90 → **12.55** (79.66 ms a token) | — | -4.99 tok/s | -28.4 % | no class (one load) |
|  | b1 | b1: 13.21, 13.21 → **13.21** (75.70 ms a token) | — | -4.33 tok/s | -24.7 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `pg` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | pg | pg: **17.54** | — | control | | |
|  | g1 | g1: **18.13** | — | +0.59 tok/s | +3.3 % | no class (one load) |
|  | g2 | g2: **18.53** | — | +0.98 tok/s | +5.6 % | no class (one load) |
|  | g4 | g4: **18.17** | — | +0.63 tok/s | +3.6 % | no class (one load) |
|  | p1 | p1: **12.55** | — | -4.99 tok/s | -28.4 % | no class (one load) |
|  | b1 | b1: **13.21** | — | -4.33 tok/s | -24.7 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pg`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pg` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 133.94 (109 steps) | — | control | | |
|  | g1 | g1: 133.85 (109 steps) | — | -0.09 ms | -0.1 % | no class (one load) |
|  | g2 | g2: 128.02 (109 steps) | — | -5.92 ms | -4.4 % | no class (one load) |
|  | g4 | g4: 129.54 (109 steps) | — | -4.41 ms | -3.3 % | no class (one load) |
|  | p1 | p1: 81.82 (256 steps) | — | -52.13 ms | -38.9 % | no class (the draft differs) |
|  | b1 | b1: 75.68 (256 steps) | — | -58.27 ms | -43.5 % | no class (the draft differs) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pg`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pg` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 135.06 (108 steps) | — | control | | |
|  | g1 | g1: 126.42 (108 steps) | — | -8.64 ms | -6.4 % | no class (one load) |
|  | g2 | g2: 126.67 (108 steps) | — | -8.39 ms | -6.2 % | no class (one load) |
|  | g4 | g4: 130.12 (108 steps) | — | -4.94 ms | -3.7 % | no class (one load) |
|  | p1 | p1: 77.50 (256 steps) | — | -57.56 ms | -42.6 % | no class (the draft differs) |
|  | b1 | b1: 75.73 (256 steps) | — | -59.33 ms | -43.9 % | no class (the draft differs) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `pg` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 45.6 (64 read on 0 cached) | — | control | | |
|  | g1 | g1: 46.5 (64 read on 0 cached) | — | +0.9 tok/s | +2.0 % | no class (one load) |
|  | g2 | g2: 46.6 (64 read on 0 cached) | — | +0.9 tok/s | +2.1 % | no class (one load) |
|  | g4 | g4: 46.9 (64 read on 0 cached) | — | +1.2 tok/s | +2.7 % | no class (one load) |
|  | p1 | p1: 46.6 (64 read on 0 cached) | — | +1.0 tok/s | +2.1 % | no class (one load) |
|  | b1 | b1: 52.0 (64 read on 0 cached) | — | +6.3 tok/s | +13.9 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | pg | pg: 147 of 321 (0.458), 2.35 a step, 133.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 135.1 ms a step) |
|  | g1 | g1: 147 of 321 (0.458), 2.35 a step, 133.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 126.4 ms a step) |
|  | g2 | g2: 147 of 321 (0.458), 2.35 a step, 128.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 126.7 ms a step) |
|  | g4 | g4: 147 of 321 (0.458), 2.35 a step, 129.5 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 130.1 ms a step) |
|  | p1 | p1: no draft, 1.00 a step, 81.8 ms a step |
|  | b1 | b1: no draft, 1.00 a step, 75.7 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `pg` in p1, b1.**
- Graph reallocations of the target, requests with one per load: pg: 0 of 3 requests; g1: 0 of 3 requests; g2: 0 of 3 requests; g4: 0 of 3 requests; p1: 0 of 3 requests; b1: 0 of 3 requests.
