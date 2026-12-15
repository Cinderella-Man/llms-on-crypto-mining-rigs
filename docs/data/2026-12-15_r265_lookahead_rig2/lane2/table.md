## The deep lane: la5, pre, hla51

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13295, commit 239a146a4b).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: la51, pre3, hla51, la52, pre4.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| la5 (control) | la51, la52 | on | 131072 | `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0.5` |
| pre | pre3, pre4 | on | 131072 | — |
| hla51 | hla51 | on | 131072 | `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0.5 GGML_CUDA_PROFILE_HOST=/var/tmp/r265b/out/hp-hla51.csv LLAMA_STEP_TRACE=/var/tmp/r265b/out/st-hla51.jsonl` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `la5`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `la5` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | la5 | la51: 20.24, 21.36 → **20.78** (48.12 ms a token); la52: 20.24, 21.33 → **20.77** (48.15 ms a token) | 0.01 | control | | |
|  | pre | pre3: 22.67, 24.00 → **23.31** (42.89 ms a token); pre4: 22.72, 24.03 → **23.36** (42.81 ms a token) | 0.04 | +2.56 tok/s | +12.3 % | gain |
|  | hla51 | hla51: 20.03, 21.18 → **20.59** (48.57 ms a token) | — | -0.19 tok/s | -0.9 % | no class (one load) |
| 4,096 | la5 | la51: 21.03, 22.91 → **21.93** (45.60 ms a token); la52: 21.01, 22.92 → **21.92** (45.62 ms a token) | 0.01 | control | | |
|  | pre | pre3: 24.43, 26.04 → **25.21** (39.67 ms a token); pre4: 24.51, 26.35 → **25.40** (39.38 ms a token) | 0.19 | +3.38 tok/s | +15.4 % | gain |
|  | hla51 | hla51: 20.86, 22.59 → **21.69** (46.10 ms a token) | — | -0.23 tok/s | -1.1 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `la5` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | la5 | la51: **21.34**; la52: **21.33** | 0.01 | control | | |
|  | pre | pre3: **24.23**; pre4: **24.33** | 0.11 | +2.94 tok/s | +13.8 % | gain |
|  | hla51 | hla51: **21.13** | — | -0.21 tok/s | -1.0 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `la5`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `la5` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | la5 | la51: 126.49 (100 steps); la52: 126.48 (100 steps) | 0.01 | control | | |
|  | pre | pre3: 103.62 (109 steps); pre4: 103.36 (109 steps) | 0.26 | -23.00 ms | -18.2 % | gain |
|  | hla51 | hla51: 127.83 (100 steps) | — | +1.34 ms | +1.1 % | no class (one load) |
| 4,096 | la5 | la51: 150.28 (81 steps); la52: 150.46 (81 steps) | 0.18 | control | | |
|  | pre | pre3: 116.44 (90 steps); pre4: 116.07 (90 steps) | 0.37 | -34.11 ms | -22.7 % | gain |
|  | hla51 | hla51: 151.51 (81 steps) | — | +1.14 ms | +0.8 % | no class (one load) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `la5`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `la5` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | la5 | la51: 121.08 (99 steps); la52: 121.24 (99 steps) | 0.16 | control | | |
|  | pre | pre3: 98.76 (108 steps); pre4: 98.65 (108 steps) | 0.12 | -22.46 ms | -18.5 % | gain |
|  | hla51 | hla51: 122.07 (99 steps) | — | +0.91 ms | +0.7 % | no class (one load) |
| 4,096 | la5 | la51: 137.96 (81 steps); la52: 137.90 (81 steps) | 0.06 | control | | |
|  | pre | pre3: 109.22 (90 steps); pre4: 107.94 (90 steps) | 1.28 | -29.35 ms | -21.3 % | gain |
|  | hla51 | hla51: 139.88 (81 steps) | — | +1.95 ms | +1.4 % | no class (one load) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `la5` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | la5 | la51: 50.7 (64 read on 0 cached); la52: 51.2 (64 read on 0 cached) | 0.5 | control | | |
|  | pre | pre3: 52.2 (64 read on 0 cached); pre4: 52.9 (64 read on 0 cached) | 0.8 | +1.6 tok/s | +3.2 % | gain |
|  | hla51 | hla51: 50.8 (64 read on 0 cached) | — | -0.1 tok/s | -0.3 % | no class (one load) |
| 4,096 | la5 | la51: 193.2 (4032 read on 0 cached); la52: 189.2 (4032 read on 0 cached) | 4.1 | control | | |
|  | pre | pre3: 186.3 (4032 read on 0 cached); pre4: 191.4 (4032 read on 0 cached) | 5.1 | -2.3 tok/s | -1.2 % | negligible |
|  | hla51 | hla51: 114.4 (4032 read on 0 cached) | — | -76.8 tok/s | -40.1 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | la5 | la51: 156 of 390 (0.400), 2.56 a step, 126.5 ms a step (pass 2: 157 of 387 (0.406), 2.59 a step, 121.1 ms a step); la52: 156 of 390 (0.400), 2.56 a step, 126.5 ms a step (pass 2: 157 of 387 (0.406), 2.59 a step, 121.2 ms a step) |
|  | pre | pre3: 147 of 321 (0.458), 2.35 a step, 103.6 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.8 ms a step); pre4: 147 of 321 (0.458), 2.35 a step, 103.4 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.6 ms a step) |
|  | hla51 | hla51: 156 of 390 (0.400), 2.56 a step, 127.8 ms a step (pass 2: 157 of 387 (0.406), 2.59 a step, 122.1 ms a step) |
| 4,096 | la5 | la51: 175 of 373 (0.469), 3.16 a step, 150.3 ms a step (pass 2: 175 of 365 (0.479), 3.16 a step, 138.0 ms a step); la52: 175 of 373 (0.469), 3.16 a step, 150.5 ms a step (pass 2: 175 of 365 (0.479), 3.16 a step, 137.9 ms a step) |
|  | pre | pre3: 166 of 264 (0.629), 2.84 a step, 116.4 ms a step; pre4: 166 of 264 (0.629), 2.84 a step, 116.1 ms a step |
|  | hla51 | hla51: 175 of 373 (0.469), 3.16 a step, 151.5 ms a step (pass 2: 175 of 365 (0.479), 3.16 a step, 139.9 ms a step) |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | la5 | la51: 24.49 tok/s, 173 of 338 (0.512), 3.08 a step, 126.0 ms a step; la52: 24.49 tok/s, 173 of 338 (0.512), 3.08 a step, 126.0 ms a step |
|  | pre | pre3: 25.98 tok/s, 159 of 285 (0.558), 2.64 a step, 101.6 ms a step; pre4: 26.03 tok/s, 159 of 285 (0.558), 2.64 a step, 101.4 ms a step |
|  | hla51 | hla51: 24.32 tok/s, 173 of 338 (0.512), 3.08 a step, 126.8 ms a step |
| 4,096 | la5 | la51: 33.44 tok/s, 203 of 264 (0.769), 4.83 a step, 144.5 ms a step; la52: 33.51 tok/s, 203 of 264 (0.769), 4.83 a step, 144.1 ms a step |
|  | pre | pre3: 30.14 tok/s, 179 of 228 (0.785), 3.32 a step, 110.3 ms a step; pre4: 30.05 tok/s, 179 of 228 (0.785), 3.32 a step, 110.7 ms a step |
|  | hla51 | hla51: 32.60 tok/s, 203 of 264 (0.769), 4.83 a step, 148.2 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 4096 ids at depth 4,096; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 4,096: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 4,096: 4032 on 0 (none).
- Graph reallocations of the target, requests with one per load: la51: 0 of 8 requests; pre3: 0 of 8 requests; hla51: 0 of 8 requests; la52: 0 of 8 requests; pre4: 0 of 8 requests.
