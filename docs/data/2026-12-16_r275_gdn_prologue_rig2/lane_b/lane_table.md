## The deep lane: grpro0, grp2, grpro02, dnfpro0

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.1.1-dev (build 13961, commit 9db04e32ee).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: grpro0, grp2, grpro02, dnfpro0.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| grpro0 (control) | grpro0 | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-grpro0.csv GGML_CUDA_PROFILE_MODE=group LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1` |
| grp2 | grp2 | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-grp2.csv GGML_CUDA_PROFILE_MODE=group LLAMA_RS_REPLAY=1` |
| grpro02 | grpro02 | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-grpro02.csv GGML_CUDA_PROFILE_MODE=group LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1` |
| dnfpro0 | dnfpro0 | off | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-dnfpro0.csv GGML_CUDA_PROFILE_MODE=group LLAMA_GDN_FUSE=0 GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `grpro0`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `grpro0` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | grpro0 | grpro0: 20.89, 22.17 → **21.51** (46.49 ms a token) | — | control | | |
|  | grp2 | grp2: 21.65, 22.36 → **22.00** (45.45 ms a token) | — | +0.49 tok/s | +2.3 % | no class (one load) |
|  | grpro02 | grpro02: 19.60, 22.04 → **20.75** (48.19 ms a token) | — | -0.76 tok/s | -3.5 % | no class (one load) |
|  | dnfpro0 | dnfpro0: 12.12, 13.15 → **12.61** (79.27 ms a token) | — | -8.90 tok/s | -41.4 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `grpro0` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | grpro0 | grpro0: **21.51** | — | control | | |
|  | grp2 | grp2: **22.00** | — | +0.49 tok/s | +2.3 % | no class (one load) |
|  | grpro02 | grpro02: **20.75** | — | -0.76 tok/s | -3.5 % | no class (one load) |
|  | dnfpro0 | dnfpro0: **12.61** | — | -8.90 tok/s | -41.4 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `grpro0`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `grpro0` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | grpro0 | grpro0: 133.23 (92 steps) | — | control | | |
|  | grp2 | grp2: 128.50 (92 steps) | — | -4.73 ms | -3.6 % | no class (one load) |
|  | grpro02 | grpro02: 141.98 (92 steps) | — | +8.75 ms | +6.6 % | no class (one load) |
|  | dnfpro0 | dnfpro0: 82.50 (256 steps) | — | -50.73 ms | -38.1 % | no class (the draft differs) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `grpro0`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `grpro0` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | grpro0 | grpro0: 125.50 (92 steps) | — | control | | |
|  | grp2 | grp2: 124.42 (92 steps) | — | -1.08 ms | -0.9 % | no class (one load) |
|  | grpro02 | grpro02: 126.23 (92 steps) | — | +0.73 ms | +0.6 % | no class (one load) |
|  | dnfpro0 | dnfpro0: 76.05 (256 steps) | — | -49.45 ms | -39.4 % | no class (the draft differs) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `grpro0` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | grpro0 | grpro0: 44.0 (64 read on 0 cached) | — | control | | |
|  | grp2 | grp2: 48.6 (64 read on 0 cached) | — | +4.6 tok/s | +10.4 % | no class (one load) |
|  | grpro02 | grpro02: 45.5 (64 read on 0 cached) | — | +1.5 tok/s | +3.3 % | no class (one load) |
|  | dnfpro0 | dnfpro0: 50.9 (64 read on 0 cached) | — | +6.9 tok/s | +15.6 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | grpro0 | grpro0: 164 of 269 (0.610), 2.78 a step, 133.2 ms a step |
|  | grp2 | grp2: 164 of 269 (0.610), 2.78 a step, 128.5 ms a step |
|  | grpro02 | grpro02: 164 of 269 (0.610), 2.78 a step, 142.0 ms a step |
|  | dnfpro0 | dnfpro0: no draft, 1.00 a step, 82.5 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `grpro0` in dnfpro0.**
- Graph reallocations of the target, requests with one per load: grpro0: 0 of 3 requests; grp2: 0 of 3 requests; grpro02: 0 of 3 requests; dnfpro0: 0 of 3 requests.
