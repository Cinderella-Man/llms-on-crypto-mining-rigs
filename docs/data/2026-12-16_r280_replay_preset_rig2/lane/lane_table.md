## The deep lane: ref, rp

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.1.1-dev (build 13961, commit 9db04e32ee).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: ref1, rp1, rp2, ref2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| ref (control) | ref1, ref2 | on | 131072 | — |
| rp | rp1, rp2 | on | 131072 | `LLAMA_RS_REPLAY=1` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `ref`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 27.40, 28.83 → **28.10** (35.59 ms a token); ref2: 27.11, 28.65 → **27.86** (35.89 ms a token) | 0.23 | control | | |
|  | rp | rp1: 27.89, 29.72 → **28.78** (34.75 ms a token); rp2: 27.81, 29.80 → **28.77** (34.76 ms a token) | 0.01 | +0.79 tok/s | +2.8 % | gain |
| 16,384 | ref | ref1: 30.37, 31.43 → **30.89** (32.37 ms a token); ref2: 30.40, 31.46 → **30.92** (32.34 ms a token) | 0.03 | control | | |
|  | rp | rp1: 30.14, 32.36 → **31.21** (32.04 ms a token); rp2: 31.21, 32.41 → **31.80** (31.45 ms a token) | 0.59 | +0.60 tok/s | +1.9 % | gain |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | ref | ref1: **29.43**; ref2: **29.31** | 0.12 | control | | |
|  | rp | rp1: **29.94**; rp2: **30.21** | 0.26 | +0.70 tok/s | +2.4 % | gain |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `ref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 101.57 (92 steps); ref2: 102.63 (92 steps) | 1.06 | control | | |
|  | rp | rp1: 99.76 (92 steps); rp2: 100.08 (92 steps) | 0.31 | -2.18 ms | -2.1 % | gain |
| 16,384 | ref | ref1: 112.39 (75 steps); ref2: 112.30 (75 steps) | 0.09 | control | | |
|  | rp | rp1: 113.26 (75 steps); rp2: 109.38 (75 steps) | 3.88 | -1.02 ms | -0.9 % | negligible |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `ref`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 96.50 (92 steps); ref2: 97.11 (92 steps) | 0.61 | control | | |
|  | rp | rp1: 93.64 (92 steps); rp2: 93.38 (92 steps) | 0.26 | -3.30 ms | -3.4 % | gain |
| 16,384 | ref | ref1: 108.60 (75 steps); ref2: 108.49 (75 steps) | 0.11 | control | | |
|  | rp | rp1: 105.49 (75 steps); rp2: 105.33 (75 steps) | 0.17 | -3.13 ms | -2.9 % | gain |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `ref` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | ref | ref1: 54.5 (64 read on 0 cached); ref2: 52.3 (64 read on 0 cached) | 2.2 | control | | |
|  | rp | rp1: 51.5 (64 read on 0 cached); rp2: 52.1 (64 read on 0 cached) | 0.6 | -1.6 tok/s | -3.0 % | negligible |
| 16,384 | ref | ref1: 222.5 (16320 read on 0 cached); ref2: 223.9 (16320 read on 0 cached) | 1.4 | control | | |
|  | rp | rp1: 220.0 (16320 read on 0 cached); rp2: 222.9 (16320 read on 0 cached) | 2.8 | -1.7 tok/s | -0.8 % | negligible |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | ref | ref1: 164 of 269 (0.610), 2.78 a step, 101.6 ms a step; ref2: 164 of 269 (0.610), 2.78 a step, 102.6 ms a step |
|  | rp | rp1: 164 of 269 (0.610), 2.78 a step, 99.8 ms a step; rp2: 164 of 269 (0.610), 2.78 a step, 100.1 ms a step |
| 16,384 | ref | ref1: 181 of 219 (0.826), 3.41 a step, 112.4 ms a step; ref2: 181 of 219 (0.826), 3.41 a step, 112.3 ms a step |
|  | rp | rp1: 181 of 219 (0.826), 3.41 a step, 113.3 ms a step; rp2: 181 of 219 (0.826), 3.41 a step, 109.4 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 16384 ids at depth 16,384; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 16,384: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 16,384: 16320 on 0 (none).
- Graph reallocations of the target, requests with one per load: ref1: 0 of 6 requests; rp1: 0 of 6 requests; rp2: 0 of 6 requests; ref2: 0 of 6 requests.
