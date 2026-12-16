## The deep lane: ref, fast

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.1.1-dev (build 13961, commit 9db04e32ee).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: ref1, fast1, fast2, ref2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| ref (control) | ref1, ref2 | on | 131072 | — |
| fast | fast1, fast2 | on | 131072 | `GGML_SCHED_FAST_HOST_INPUT=1` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `ref`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 26.98, 28.28 → **27.62** (36.21 ms a token); ref2: 26.80, 28.65 → **27.70** (36.10 ms a token) | 0.08 | control | | |
|  | fast | fast1: 26.91, 28.77 → **27.81** (35.96 ms a token); fast2: 26.90, 28.76 → **27.80** (35.97 ms a token) | 0.01 | +0.15 tok/s | +0.5 % | gain |
| 16,384 | ref | ref1: 28.37, 31.24 → **29.74** (33.63 ms a token); ref2: 30.18, 31.26 → **30.71** (32.56 ms a token) | 0.98 | control | | |
|  | fast | fast1: 30.28, 31.33 → **30.79** (32.47 ms a token); fast2: 30.20, 31.33 → **30.75** (32.52 ms a token) | 0.04 | +0.55 tok/s | +1.8 % | negligible |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | ref | ref1: **28.64**; ref2: **29.13** | 0.49 | control | | |
|  | fast | fast1: **29.22**; fast2: **29.20** | 0.02 | +0.33 tok/s | +1.1 % | negligible |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `ref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 103.13 (92 steps); ref2: 103.82 (92 steps) | 0.69 | control | | |
|  | fast | fast1: 103.40 (92 steps); fast2: 103.42 (92 steps) | 0.03 | -0.06 ms | -0.1 % | negligible |
| 16,384 | ref | ref1: 120.32 (75 steps); ref2: 113.09 (75 steps) | 7.22 | control | | |
|  | fast | fast1: 112.74 (75 steps); fast2: 113.03 (75 steps) | 0.29 | -3.83 ms | -3.3 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `ref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 98.40 (92 steps); ref2: 97.11 (92 steps) | 1.29 | control | | |
|  | fast | fast1: 96.73 (92 steps); fast2: 96.76 (92 steps) | 0.03 | -1.01 ms | -1.0 % | negligible |
| 16,384 | ref | ref1: 109.26 (75 steps); ref2: 109.20 (75 steps) | 0.07 | control | | |
|  | fast | fast1: 108.95 (75 steps); fast2: 108.96 (75 steps) | 0.01 | -0.27 ms | -0.2 % | gain |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 54.4 (64 read on 0 cached); ref2: 53.2 (64 read on 0 cached) | 1.2 | control | | |
|  | fast | fast1: 51.7 (64 read on 0 cached); fast2: 54.0 (64 read on 0 cached) | 2.3 | -0.9 tok/s | -1.7 % | negligible |
| 16,384 | ref | ref1: 223.8 (16320 read on 0 cached); ref2: 220.7 (16320 read on 0 cached) | 3.1 | control | | |
|  | fast | fast1: 222.0 (16320 read on 0 cached); fast2: 221.4 (16320 read on 0 cached) | 0.6 | -0.6 tok/s | -0.3 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: 164 of 269 (0.610), 2.78 a step, 103.1 ms a step; ref2: 164 of 269 (0.610), 2.78 a step, 103.8 ms a step |
|  | fast | fast1: 164 of 269 (0.610), 2.78 a step, 103.4 ms a step; fast2: 164 of 269 (0.610), 2.78 a step, 103.4 ms a step |
| 16,384 | ref | ref1: 181 of 219 (0.826), 3.41 a step, 120.3 ms a step; ref2: 181 of 219 (0.826), 3.41 a step, 113.1 ms a step |
|  | fast | fast1: 181 of 219 (0.826), 3.41 a step, 112.7 ms a step; fast2: 181 of 219 (0.826), 3.41 a step, 113.0 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 16384 ids at depth 16,384; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 16,384: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 16,384: 16320 on 0 (none).
- Graph reallocations of the target, requests with one per load: ref1: 0 of 6 requests; fast1: 0 of 6 requests; fast2: 0 of 6 requests; ref2: 0 of 6 requests.
