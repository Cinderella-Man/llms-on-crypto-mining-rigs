## The deep lane: pg, fg, ag, rp, rg, b1

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13291, commit c29b65366a).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: pg, fg, ag, rp, rg, b1.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| pg (control) | pg | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-pg.csv GGML_CUDA_PROFILE_MODE=group` |
| fg | fg | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-fg.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_FLOOR_CG=1` |
| ag | ag | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-ag.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_GDN_AB=1` |
| rp | rp | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-rp.csv GGML_CUDA_PROFILE_MODE=group LLAMA_RS_REPLAY=1` |
| rg | rg | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-rg.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_FLOOR_CG=1 GGML_CUDA_GDN_AB=1 LLAMA_RS_REPLAY=1` |
| b1 | b1 | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-b1.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_FLOOR_CG=1 GGML_CUDA_GDN_AB=1` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `pg`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `pg` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 17.70, 18.29 → **17.99** (55.59 ms a token) | — | control | | |
|  | fg | fg: 16.66, 18.29 → **17.44** (57.35 ms a token) | — | -0.55 tok/s | -3.1 % | no class (one load) |
|  | ag | ag: 18.08, 18.55 → **18.31** (54.61 ms a token) | — | +0.32 tok/s | +1.8 % | no class (one load) |
|  | rp | rp: 15.24, 17.73 → **16.39** (61.00 ms a token) | — | -1.60 tok/s | -8.9 % | no class (one load) |
|  | rg | rg: 17.79, 18.21 → **18.00** (55.56 ms a token) | — | +0.01 tok/s | +0.0 % | no class (one load) |
|  | b1 | b1: 12.45, 13.21 → **12.82** (77.99 ms a token) | — | -5.17 tok/s | -28.7 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `pg` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | pg | pg: **17.99** | — | control | | |
|  | fg | fg: **17.44** | — | -0.55 tok/s | -3.1 % | no class (one load) |
|  | ag | ag: **18.31** | — | +0.32 tok/s | +1.8 % | no class (one load) |
|  | rp | rp: **16.39** | — | -1.60 tok/s | -8.9 % | no class (one load) |
|  | rg | rg: **18.00** | — | +0.01 tok/s | +0.0 % | no class (one load) |
|  | b1 | b1: **12.82** | — | -5.17 tok/s | -28.7 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pg`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pg` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 132.72 (109 steps) | — | control | | |
|  | fg | fg: 140.97 (109 steps) | — | +8.25 ms | +6.2 % | no class (one load) |
|  | ag | ag: 129.88 (109 steps) | — | -2.84 ms | -2.1 % | no class (one load) |
|  | rp | rp: 154.07 (109 steps) | — | +21.35 ms | +16.1 % | no class (one load) |
|  | rg | rg: 132.03 (109 steps) | — | -0.70 ms | -0.5 % | no class (one load) |
|  | b1 | b1: 80.29 (256 steps) | — | -52.43 ms | -39.5 % | no class (the draft differs) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pg`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pg` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 129.57 (108 steps) | — | control | | |
|  | fg | fg: 129.62 (108 steps) | — | +0.05 ms | +0.0 % | no class (one load) |
|  | ag | ag: 127.78 (108 steps) | — | -1.79 ms | -1.4 % | no class (one load) |
|  | rp | rp: 133.70 (108 steps) | — | +4.13 ms | +3.2 % | no class (one load) |
|  | rg | rg: 130.15 (108 steps) | — | +0.58 ms | +0.4 % | no class (one load) |
|  | b1 | b1: 75.69 (256 steps) | — | -53.88 ms | -41.6 % | no class (the draft differs) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `pg` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pg | pg: 45.4 (64 read on 0 cached) | — | control | | |
|  | fg | fg: 46.9 (64 read on 0 cached) | — | +1.6 tok/s | +3.4 % | no class (one load) |
|  | ag | ag: 46.8 (64 read on 0 cached) | — | +1.4 tok/s | +3.1 % | no class (one load) |
|  | rp | rp: 43.9 (64 read on 0 cached) | — | -1.4 tok/s | -3.2 % | no class (one load) |
|  | rg | rg: 46.8 (64 read on 0 cached) | — | +1.4 tok/s | +3.0 % | no class (one load) |
|  | b1 | b1: 47.6 (64 read on 0 cached) | — | +2.2 tok/s | +4.8 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | pg | pg: 147 of 321 (0.458), 2.35 a step, 132.7 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 129.6 ms a step) |
|  | fg | fg: 147 of 321 (0.458), 2.35 a step, 141.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 129.6 ms a step) |
|  | ag | ag: 147 of 321 (0.458), 2.35 a step, 129.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 127.8 ms a step) |
|  | rp | rp: 147 of 321 (0.458), 2.35 a step, 154.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 133.7 ms a step) |
|  | rg | rg: 147 of 321 (0.458), 2.35 a step, 132.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 130.1 ms a step) |
|  | b1 | b1: no draft, 1.00 a step, 80.3 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `pg` in b1.**
- Graph reallocations of the target, requests with one per load: pg: 0 of 3 requests; fg: 0 of 3 requests; ag: 0 of 3 requests; rp: 0 of 3 requests; rg: 0 of 3 requests; b1: 0 of 3 requests.
