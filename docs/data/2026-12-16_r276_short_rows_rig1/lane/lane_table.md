## The deep lane: ref, short

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.1.1-dev (build 13961, commit 9db04e32ee).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: ref1, short1, short2, ref2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| ref (control) | ref1, ref2 | on | 131072 | — |
| short | short1, short2 | on | 131072 | `GGML_CUDA_SHORT_ROWS=1` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `ref`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 27.31, 28.76 → **28.02** (35.69 ms a token); ref2: 26.97, 28.73 → **27.82** (35.94 ms a token) | 0.19 | control | | |
|  | short | short1: 27.03, 28.70 → **27.84** (35.92 ms a token); short2: 26.95, 28.73 → **27.81** (35.95 ms a token) | 0.03 | -0.09 tok/s | -0.3 % | negligible |
| 16,384 | ref | ref1: 29.25, 31.36 → **30.27** (33.04 ms a token); ref2: 30.30, 31.37 → **30.82** (32.44 ms a token) | 0.56 | control | | |
|  | short | short1: 27.47, 31.36 → **29.29** (34.14 ms a token); short2: 30.28, 31.27 → **30.76** (32.51 ms a token) | 1.48 | -0.52 tok/s | -1.7 % | negligible |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | ref | ref1: **29.10**; ref2: **29.25** | 0.15 | control | | |
|  | short | short1: **28.55**; short2: **29.21** | 0.67 | -0.29 tok/s | -1.0 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `ref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 101.89 (92 steps); ref2: 103.18 (92 steps) | 1.29 | control | | |
|  | short | short1: 102.93 (92 steps); short2: 103.24 (92 steps) | 0.30 | +0.55 ms | +0.5 % | negligible |
| 16,384 | ref | ref1: 116.70 (75 steps); ref2: 112.67 (75 steps) | 4.03 | control | | |
|  | short | short1: 124.25 (75 steps); short2: 112.73 (75 steps) | 11.52 | +3.80 ms | +3.3 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `ref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 96.75 (92 steps); ref2: 96.84 (92 steps) | 0.09 | control | | |
|  | short | short1: 96.94 (92 steps); short2: 96.85 (92 steps) | 0.09 | +0.10 ms | +0.1 % | loss |
| 16,384 | ref | ref1: 108.86 (75 steps); ref2: 108.81 (75 steps) | 0.05 | control | | |
|  | short | short1: 108.83 (75 steps); short2: 109.17 (75 steps) | 0.34 | +0.17 ms | +0.2 % | negligible |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 54.3 (64 read on 0 cached); ref2: 52.6 (64 read on 0 cached) | 1.7 | control | | |
|  | short | short1: 53.6 (64 read on 0 cached); short2: 53.2 (64 read on 0 cached) | 0.4 | -0.0 tok/s | -0.1 % | negligible |
| 16,384 | ref | ref1: 224.7 (16320 read on 0 cached); ref2: 223.5 (16320 read on 0 cached) | 1.1 | control | | |
|  | short | short1: 224.5 (16320 read on 0 cached); short2: 224.6 (16320 read on 0 cached) | 0.2 | +0.5 tok/s | +0.2 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: 164 of 269 (0.610), 2.78 a step, 101.9 ms a step; ref2: 164 of 269 (0.610), 2.78 a step, 103.2 ms a step |
|  | short | short1: 164 of 269 (0.610), 2.78 a step, 102.9 ms a step; short2: 164 of 269 (0.610), 2.78 a step, 103.2 ms a step |
| 16,384 | ref | ref1: 181 of 219 (0.826), 3.41 a step, 116.7 ms a step; ref2: 181 of 219 (0.826), 3.41 a step, 112.7 ms a step |
|  | short | short1: 181 of 219 (0.826), 3.41 a step, 124.2 ms a step; short2: 181 of 219 (0.826), 3.41 a step, 112.7 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 16384 ids at depth 16,384; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 16,384: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 16,384: 16320 on 0 (none).
- Graph reallocations of the target, requests with one per load: ref1: 0 of 6 requests; short1: 0 of 6 requests; short2: 0 of 6 requests; ref2: 0 of 6 requests.
