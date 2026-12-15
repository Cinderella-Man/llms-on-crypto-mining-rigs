## The deep lane: pu, hu, pg, hg, p1, h1

Model files `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf` (pu, pg, p1); `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-hcq8-00001-of-00003.gguf` (hu, hg, h1), llama-server version: 1.0.0-dev (build 13218, commit eee615cdb9).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: pu1, hu1, pg, hg, p1, h1, hu2, pu2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| pu (control) | pu1, pu2 | on | 131072 | — |
| hu | hu1, hu2 | on | 131072 | — |
| pg | pg | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-pg.csv GGML_CUDA_PROFILE_MODE=group` |
| hg | hg | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-hg.csv GGML_CUDA_PROFILE_MODE=group` |
| p1 | p1 | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-p1.csv GGML_CUDA_PROFILE_MODE=group` |
| h1 | h1 | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-h1.csv GGML_CUDA_PROFILE_MODE=group` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `pu`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pu | pu1: 22.80, 24.04 → **23.40** (42.73 ms a token); pu2: 22.79, 24.06 → **23.41** (42.72 ms a token) | 0.01 | control | | |
|  | hu | hu1: 18.52, 19.57 → **19.03** (52.55 ms a token); hu2: 18.55, 19.58 → **19.05** (52.49 ms a token) | 0.02 | -4.37 tok/s | -18.7 % | loss |
|  | pg | pg: 17.78, 18.35 → **18.06** (55.38 ms a token) | — | -5.35 tok/s | -22.8 % | no class (one load) |
|  | hg | hg: 14.82, 15.02 → **14.92** (67.02 ms a token) | — | -8.48 tok/s | -36.3 % | no class (one load) |
|  | p1 | p1: 12.81, 13.01 → **12.91** (77.48 ms a token) | — | -10.50 tok/s | -44.9 % | no class (one load) |
|  | h1 | h1: 12.30, 12.69 → **12.49** (80.05 ms a token) | — | -10.91 tok/s | -46.6 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | pu | pu1: **23.40**; pu2: **23.41** | 0.01 | control | | |
|  | hu | hu1: **19.03**; hu2: **19.05** | 0.02 | -4.37 tok/s | -18.7 % | loss |
|  | pg | pg: **18.06** | — | -5.35 tok/s | -22.8 % | no class (one load) |
|  | hg | hg: **14.92** | — | -8.48 tok/s | -36.3 % | no class (one load) |
|  | p1 | p1: **12.91** | — | -10.50 tok/s | -44.9 % | no class (one load) |
|  | h1 | h1: **12.49** | — | -10.91 tok/s | -46.6 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pu`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pu | pu1: 103.00 (109 steps); pu2: 103.07 (109 steps) | 0.06 | control | | |
|  | hu | hu1: 115.17 (120 steps); hu2: 115.03 (120 steps) | 0.14 | +12.07 ms | +11.7 % | loss |
|  | pg | pg: 132.13 (109 steps) | — | +29.09 ms | +28.2 % | no class (one load) |
|  | hg | hg: 143.96 (120 steps) | — | +40.93 ms | +39.7 % | no class (one load) |
|  | p1 | p1: 78.07 (256 steps) | — | -24.97 ms | -24.2 % | no class (the draft differs) |
|  | h1 | h1: 81.29 (256 steps) | — | -21.75 ms | -21.1 % | no class (the draft differs) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pu`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pu | pu1: 98.62 (108 steps); pu2: 98.51 (108 steps) | 0.11 | control | | |
|  | hu | hu1: 109.04 (120 steps); hu2: 108.94 (120 steps) | 0.10 | +10.43 ms | +10.6 % | loss |
|  | pg | pg: 129.17 (108 steps) | — | +30.61 ms | +31.1 % | no class (one load) |
|  | hg | hg: 142.00 (120 steps) | — | +43.44 ms | +44.1 % | no class (one load) |
|  | p1 | p1: 76.89 (256 steps) | — | -21.68 ms | -22.0 % | no class (the draft differs) |
|  | h1 | h1: 78.81 (256 steps) | — | -19.75 ms | -20.0 % | no class (the draft differs) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `pu` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pu | pu1: 50.9 (64 read on 0 cached); pu2: 52.5 (64 read on 0 cached) | 1.6 | control | | |
|  | hu | hu1: 55.9 (64 read on 0 cached); hu2: 57.5 (64 read on 0 cached) | 1.6 | +5.0 tok/s | +9.8 % | gain |
|  | pg | pg: 49.1 (64 read on 0 cached) | — | -2.6 tok/s | -5.0 % | no class (one load) |
|  | hg | hg: 50.8 (64 read on 0 cached) | — | -0.9 tok/s | -1.8 % | no class (one load) |
|  | p1 | p1: 48.9 (64 read on 0 cached) | — | -2.8 tok/s | -5.5 % | no class (one load) |
|  | h1 | h1: 54.4 (64 read on 0 cached) | — | +2.7 tok/s | +5.2 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | pu | pu1: 147 of 321 (0.458), 2.35 a step, 103.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step); pu2: 147 of 321 (0.458), 2.35 a step, 103.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.5 ms a step) |
|  | hu | hu1: 136 of 354 (0.384), 2.13 a step, 115.2 ms a step; hu2: 136 of 354 (0.384), 2.13 a step, 115.0 ms a step |
|  | pg | pg: 147 of 321 (0.458), 2.35 a step, 132.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 129.2 ms a step) |
|  | hg | hg: 136 of 354 (0.384), 2.13 a step, 144.0 ms a step |
|  | p1 | p1: no draft, 1.00 a step, 78.1 ms a step |
|  | h1 | h1: no draft, 1.00 a step, 81.3 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `pu` in hu, hg, p1, h1.**
- Graph reallocations of the target, requests with one per load: pu1: 0 of 3 requests; hu1: 0 of 3 requests; pg: 0 of 3 requests; hg: 0 of 3 requests; p1: 0 of 3 requests; h1: 0 of 3 requests; hu2: 0 of 3 requests; pu2: 0 of 3 requests.
