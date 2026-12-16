## The deep lane: ref, pro, pro0, rp, rpro

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.1.1-dev (build 13961, commit 9db04e32ee).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: ref1, pro1, pro01, rp1, rpro1.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| ref (control) | ref1 | on | 131072 | `-lv 4` |
| pro | pro1 | on | 131072 | `GGML_CUDA_GDN_PROLOGUE=1`, `-lv 4` |
| pro0 | pro01 | on | 131072 | `GGML_CUDA_GDN_AB=0 GGML_CUDA_GDN_PROLOGUE=1`, `-lv 4` |
| rp | rp1 | on | 131072 | `LLAMA_RS_REPLAY=1`, `-lv 4` |
| rpro | rpro1 | on | 131072 | `LLAMA_RS_REPLAY=1 GGML_CUDA_GDN_PROLOGUE=1`, `-lv 4` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `ref`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 26.76, 28.78 → **27.74** (36.05 ms a token) | — | control | | |
|  | pro | pro1: 26.51, 28.79 → **27.60** (36.23 ms a token) | — | -0.13 tok/s | -0.5 % | no class (one load) |
|  | pro0 | pro01: 27.15, 28.68 → **27.89** (35.85 ms a token) | — | +0.16 tok/s | +0.6 % | no class (one load) |
|  | rp | rp1: 27.83, 29.33 → **28.56** (35.01 ms a token) | — | +0.82 tok/s | +3.0 % | no class (one load) |
|  | rpro | rpro1: 28.08, 29.73 → **28.88** (34.63 ms a token) | — | +1.14 tok/s | +4.1 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | ref | ref1: **27.74** | — | control | | |
|  | pro | pro1: **27.60** | — | -0.13 tok/s | -0.5 % | no class (one load) |
|  | pro0 | pro01: **27.89** | — | +0.16 tok/s | +0.6 % | no class (one load) |
|  | rp | rp1: **28.56** | — | +0.82 tok/s | +3.0 % | no class (one load) |
|  | rpro | rpro1: **28.88** | — | +1.14 tok/s | +4.1 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `ref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 103.97 (92 steps) | — | control | | |
|  | pro | pro1: 104.95 (92 steps) | — | +0.98 ms | +0.9 % | no class (one load) |
|  | pro0 | pro01: 102.51 (92 steps) | — | -1.46 ms | -1.4 % | no class (one load) |
|  | rp | rp1: 99.99 (92 steps) | — | -3.98 ms | -3.8 % | no class (one load) |
|  | rpro | rpro1: 99.11 (92 steps) | — | -4.86 ms | -4.7 % | no class (one load) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `ref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 96.67 (92 steps) | — | control | | |
|  | pro | pro1: 96.66 (92 steps) | — | -0.01 ms | -0.0 % | no class (one load) |
|  | pro0 | pro01: 97.02 (92 steps) | — | +0.35 ms | +0.4 % | no class (one load) |
|  | rp | rp1: 94.87 (92 steps) | — | -1.80 ms | -1.9 % | no class (one load) |
|  | rpro | rpro1: 93.59 (92 steps) | — | -3.08 ms | -3.2 % | no class (one load) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 48.7 (64 read on 0 cached) | — | control | | |
|  | pro | pro1: 50.1 (64 read on 0 cached) | — | +1.4 tok/s | +2.8 % | no class (one load) |
|  | pro0 | pro01: 54.3 (64 read on 0 cached) | — | +5.6 tok/s | +11.5 % | no class (one load) |
|  | rp | rp1: 53.0 (64 read on 0 cached) | — | +4.3 tok/s | +8.9 % | no class (one load) |
|  | rpro | rpro1: 49.5 (64 read on 0 cached) | — | +0.8 tok/s | +1.7 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: 164 of 269 (0.610), 2.78 a step, 104.0 ms a step |
|  | pro | pro1: 164 of 269 (0.610), 2.78 a step, 104.9 ms a step |
|  | pro0 | pro01: 164 of 269 (0.610), 2.78 a step, 102.5 ms a step |
|  | rp | rp1: 164 of 269 (0.610), 2.78 a step, 100.0 ms a step |
|  | rpro | rpro1: 164 of 269 (0.610), 2.78 a step, 99.1 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Graph reallocations of the target, requests with one per load: ref1: 0 of 3 requests; pro1: 0 of 3 requests; pro01: 0 of 3 requests; rp1: 0 of 3 requests; rpro1: 0 of 3 requests.
