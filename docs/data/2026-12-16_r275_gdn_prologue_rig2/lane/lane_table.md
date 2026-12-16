## The deep lane: gref1, gpro, gpro0, grp, grpro, gref2, dref1, dpro, dnf, dnfpro

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.1.1-dev (build 13961, commit 9db04e32ee).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: gref1, gpro, gpro0, grp, grpro, gref2, dref1, dpro, dnf, dnfpro.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| gref1 (control) | gref1 | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-gref1.csv GGML_CUDA_PROFILE_MODE=group` |
| gpro | gpro | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-gpro.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_GDN_PROLOGUE=1` |
| gpro0 | gpro0 | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-gpro0.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1` |
| grp | grp | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-grp.csv GGML_CUDA_PROFILE_MODE=group LLAMA_RS_REPLAY=1` |
| grpro | grpro | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-grpro.csv GGML_CUDA_PROFILE_MODE=group LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_PROLOGUE=1` |
| gref2 | gref2 | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-gref2.csv GGML_CUDA_PROFILE_MODE=group` |
| dref1 | dref1 | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-dref1.csv GGML_CUDA_PROFILE_MODE=group` |
| dpro | dpro | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-dpro.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_GDN_PROLOGUE=1` |
| dnf | dnf | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-dnf.csv GGML_CUDA_PROFILE_MODE=group LLAMA_GDN_FUSE=0` |
| dnfpro | dnfpro | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-dnfpro.csv GGML_CUDA_PROFILE_MODE=group LLAMA_GDN_FUSE=0 GGML_CUDA_GDN_PROLOGUE=1` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `gref1`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `gref1` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gref1 | gref1: 21.02, 22.28 → **21.63** (46.23 ms a token) | — | control | | |
|  | gpro | gpro: 21.52, 22.16 → **21.83** (45.80 ms a token) | — | +0.20 tok/s | +0.9 % | no class (one load) |
|  | gpro0 | gpro0: 21.07, 20.22 → **20.64** (48.45 ms a token) | — | -0.99 tok/s | -4.6 % | no class (one load) |
|  | grp | grp: 21.32, 22.10 → **21.70** (46.09 ms a token) | — | +0.07 tok/s | +0.3 % | no class (one load) |
|  | grpro | grpro: 19.97, 22.04 → **20.95** (47.72 ms a token) | — | -0.68 tok/s | -3.1 % | no class (one load) |
|  | gref2 | gref2: 21.42, 22.19 → **21.80** (45.87 ms a token) | — | +0.17 tok/s | +0.8 % | no class (one load) |
|  | dref1 | dref1: 12.58, 13.29 → **12.93** (77.36 ms a token) | — | -8.70 tok/s | -40.2 % | no class (one load) |
|  | dpro | dpro: 13.30, 13.30 → **13.30** (75.21 ms a token) | — | -8.34 tok/s | -38.5 % | no class (one load) |
|  | dnf | dnf: 12.96, 13.00 → **12.98** (77.05 ms a token) | — | -8.65 tok/s | -40.0 % | no class (one load) |
|  | dnfpro | dnfpro: 13.05, 12.98 → **13.02** (76.82 ms a token) | — | -8.61 tok/s | -39.8 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `gref1` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | gref1 | gref1: **21.63** | — | control | | |
|  | gpro | gpro: **21.83** | — | +0.20 tok/s | +0.9 % | no class (one load) |
|  | gpro0 | gpro0: **20.64** | — | -0.99 tok/s | -4.6 % | no class (one load) |
|  | grp | grp: **21.70** | — | +0.07 tok/s | +0.3 % | no class (one load) |
|  | grpro | grpro: **20.95** | — | -0.68 tok/s | -3.1 % | no class (one load) |
|  | gref2 | gref2: **21.80** | — | +0.17 tok/s | +0.8 % | no class (one load) |
|  | dref1 | dref1: **12.93** | — | -8.70 tok/s | -40.2 % | no class (one load) |
|  | dpro | dpro: **13.30** | — | -8.34 tok/s | -38.5 % | no class (one load) |
|  | dnf | dnf: **12.98** | — | -8.65 tok/s | -40.0 % | no class (one load) |
|  | dnfpro | dnfpro: **13.02** | — | -8.61 tok/s | -39.8 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `gref1`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `gref1` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gref1 | gref1: 132.37 (92 steps) | — | control | | |
|  | gpro | gpro: 129.32 (92 steps) | — | -3.04 ms | -2.3 % | no class (one load) |
|  | gpro0 | gpro0: 132.06 (92 steps) | — | -0.31 ms | -0.2 % | no class (one load) |
|  | grp | grp: 130.54 (92 steps) | — | -1.82 ms | -1.4 % | no class (one load) |
|  | grpro | grpro: 139.36 (92 steps) | — | +6.99 ms | +5.3 % | no class (one load) |
|  | gref2 | gref2: 129.92 (92 steps) | — | -2.45 ms | -1.8 % | no class (one load) |
|  | dref1 | dref1: 79.49 (256 steps) | — | -52.87 ms | -39.9 % | no class (the draft differs) |
|  | dpro | dpro: 75.21 (256 steps) | — | -57.15 ms | -43.2 % | no class (the draft differs) |
|  | dnf | dnf: 77.16 (256 steps) | — | -55.21 ms | -41.7 % | no class (the draft differs) |
|  | dnfpro | dnfpro: 76.61 (256 steps) | — | -55.75 ms | -42.1 % | no class (the draft differs) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `gref1`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `gref1` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gref1 | gref1: 124.91 (92 steps) | — | control | | |
|  | gpro | gpro: 125.56 (92 steps) | — | +0.65 ms | +0.5 % | no class (one load) |
|  | gpro0 | gpro0: 137.60 (92 steps) | — | +12.69 ms | +10.2 % | no class (one load) |
|  | grp | grp: 125.93 (92 steps) | — | +1.02 ms | +0.8 % | no class (one load) |
|  | grpro | grpro: 126.24 (92 steps) | — | +1.33 ms | +1.1 % | no class (one load) |
|  | gref2 | gref2: 125.38 (92 steps) | — | +0.47 ms | +0.4 % | no class (one load) |
|  | dref1 | dref1: 75.22 (256 steps) | — | -49.69 ms | -39.8 % | no class (the draft differs) |
|  | dpro | dpro: 75.22 (256 steps) | — | -49.70 ms | -39.8 % | no class (the draft differs) |
|  | dnf | dnf: 76.93 (256 steps) | — | -47.98 ms | -38.4 % | no class (the draft differs) |
|  | dnfpro | dnfpro: 77.03 (256 steps) | — | -47.88 ms | -38.3 % | no class (the draft differs) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `gref1` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gref1 | gref1: 45.4 (64 read on 0 cached) | — | control | | |
|  | gpro | gpro: 50.2 (64 read on 0 cached) | — | +4.8 tok/s | +10.5 % | no class (one load) |
|  | gpro0 | gpro0: 45.9 (64 read on 0 cached) | — | +0.5 tok/s | +1.1 % | no class (one load) |
|  | grp | grp: 48.8 (64 read on 0 cached) | — | +3.4 tok/s | +7.4 % | no class (one load) |
|  | grpro | grpro: 45.2 (64 read on 0 cached) | — | -0.1 tok/s | -0.3 % | no class (one load) |
|  | gref2 | gref2: 46.9 (64 read on 0 cached) | — | +1.5 tok/s | +3.3 % | no class (one load) |
|  | dref1 | dref1: 48.2 (64 read on 0 cached) | — | +2.8 tok/s | +6.2 % | no class (one load) |
|  | dpro | dpro: 51.4 (64 read on 0 cached) | — | +6.0 tok/s | +13.2 % | no class (one load) |
|  | dnf | dnf: 49.8 (64 read on 0 cached) | — | +4.4 tok/s | +9.7 % | no class (one load) |
|  | dnfpro | dnfpro: 48.7 (64 read on 0 cached) | — | +3.4 tok/s | +7.4 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | gref1 | gref1: 164 of 269 (0.610), 2.78 a step, 132.4 ms a step |
|  | gpro | gpro: 164 of 269 (0.610), 2.78 a step, 129.3 ms a step |
|  | gpro0 | gpro0: 164 of 269 (0.610), 2.78 a step, 132.1 ms a step |
|  | grp | grp: 164 of 269 (0.610), 2.78 a step, 130.5 ms a step |
|  | grpro | grpro: 164 of 269 (0.610), 2.78 a step, 139.4 ms a step |
|  | gref2 | gref2: 164 of 269 (0.610), 2.78 a step, 129.9 ms a step |
|  | dref1 | dref1: no draft, 1.00 a step, 79.5 ms a step |
|  | dpro | dpro: no draft, 1.00 a step, 75.2 ms a step |
|  | dnf | dnf: no draft, 1.00 a step, 77.2 ms a step |
|  | dnfpro | dnfpro: no draft, 1.00 a step, 76.6 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `gref1` in dref1, dpro, dnf, dnfpro.**
- Graph reallocations of the target, requests with one per load: gref1: 0 of 3 requests; gpro: 0 of 3 requests; gpro0: 0 of 3 requests; grp: 0 of 3 requests; grpro: 0 of 3 requests; gref2: 0 of 3 requests; dref1: 0 of 3 requests; dpro: 0 of 3 requests; dnf: 0 of 3 requests; dnfpro: 0 of 3 requests.
