## The deep lane: gref, gshort, dshort, dref

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.1.1-dev (build 13961, commit 9db04e32ee).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: gref1, gshort1, dshort1, dref1.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| gref (control) | gref1 | on | 131072 | `GGML_CUDA_PROFILE=/var/tmp/r276lb/out/gp-gref.csv GGML_CUDA_PROFILE_MODE=group` |
| gshort | gshort1 | on | 131072 | `GGML_CUDA_PROFILE=/var/tmp/r276lb/out/gp-gshort.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_SHORT_ROWS=1` |
| dshort | dshort1 | off | 131072 | `GGML_CUDA_PROFILE=/var/tmp/r276lb/out/gp-dshort.csv GGML_CUDA_PROFILE_MODE=group GGML_CUDA_SHORT_ROWS=1` |
| dref | dref1 | off | 131072 | `GGML_CUDA_PROFILE=/var/tmp/r276lb/out/gp-dref.csv GGML_CUDA_PROFILE_MODE=group` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `gref`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `gref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gref | gref1: 21.20, 22.22 → **21.70** (46.08 ms a token) | — | control | | |
|  | gshort | gshort1: 21.22, 22.15 → **21.67** (46.14 ms a token) | — | -0.03 tok/s | -0.1 % | no class (one load) |
|  | dshort | dshort1: 12.78, 13.30 → **13.03** (76.74 ms a token) | — | -8.67 tok/s | -40.0 % | no class (one load) |
|  | dref | dref1: 13.27, 13.31 → **13.29** (75.24 ms a token) | — | -8.41 tok/s | -38.8 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `gref` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | gref | gref1: **21.70** | — | control | | |
|  | gshort | gshort1: **21.67** | — | -0.03 tok/s | -0.1 % | no class (one load) |
|  | dshort | dshort1: **13.03** | — | -8.67 tok/s | -40.0 % | no class (one load) |
|  | dref | dref1: **13.29** | — | -8.41 tok/s | -38.8 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `gref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `gref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gref | gref1: 131.24 (92 steps) | — | control | | |
|  | gshort | gshort1: 131.15 (92 steps) | — | -0.09 ms | -0.1 % | no class (one load) |
|  | dshort | dshort1: 78.28 (256 steps) | — | -52.96 ms | -40.4 % | no class (the draft differs) |
|  | dref | dref1: 75.37 (256 steps) | — | -55.87 ms | -42.6 % | no class (the draft differs) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `gref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `gref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gref | gref1: 125.22 (92 steps) | — | control | | |
|  | gshort | gshort1: 125.61 (92 steps) | — | +0.40 ms | +0.3 % | no class (one load) |
|  | dshort | dshort1: 75.21 (256 steps) | — | -50.01 ms | -39.9 % | no class (the draft differs) |
|  | dref | dref1: 75.12 (256 steps) | — | -50.10 ms | -40.0 % | no class (the draft differs) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `gref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gref | gref1: 48.0 (64 read on 0 cached) | — | control | | |
|  | gshort | gshort1: 48.8 (64 read on 0 cached) | — | +0.8 tok/s | +1.6 % | no class (one load) |
|  | dshort | dshort1: 48.8 (64 read on 0 cached) | — | +0.7 tok/s | +1.6 % | no class (one load) |
|  | dref | dref1: 50.7 (64 read on 0 cached) | — | +2.7 tok/s | +5.6 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | gref | gref1: 164 of 269 (0.610), 2.78 a step, 131.2 ms a step |
|  | gshort | gshort1: 164 of 269 (0.610), 2.78 a step, 131.2 ms a step |
|  | dshort | dshort1: no draft, 1.00 a step, 78.3 ms a step |
|  | dref | dref1: no draft, 1.00 a step, 75.4 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: **differs from `gref` in dshort, dref.**
- Graph reallocations of the target, requests with one per load: gref1: 0 of 3 requests; gshort1: 0 of 3 requests; dshort1: 0 of 3 requests; dref1: 0 of 3 requests.
