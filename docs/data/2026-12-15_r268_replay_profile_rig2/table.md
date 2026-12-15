## The deep lane: gpre1, grsr1, pre, rsr, hpre1, hrsr1, grsr2, gpre2, hrsr2, hpre2

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13289, commit 5a1238905f).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: gpre1, grsr1, pre1, rsr1, hpre1, hrsr1, grsr2, gpre2, rsr2, pre2, hrsr2, hpre2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| gpre1 (control) | gpre1 | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-gpre1.csv GGML_CUDA_PROFILE_MODE=group` |
| grsr1 | grsr1 | on | 131072 | `LLAMA_RS_REPLAY=1 GGML_CUDA_PROFILE=$WORK/out/gp-grsr1.csv GGML_CUDA_PROFILE_MODE=group` |
| pre | pre1, pre2 | on | 131072 | — |
| rsr | rsr1, rsr2 | on | 131072 | `LLAMA_RS_REPLAY=1` |
| hpre1 | hpre1 | on | 131072 | `GGML_CUDA_PROFILE_HOST=$WORK/out/hp-hpre1.csv LLAMA_STEP_TRACE=$WORK/out/st-hpre1.jsonl` |
| hrsr1 | hrsr1 | on | 131072 | `LLAMA_RS_REPLAY=1 GGML_CUDA_PROFILE_HOST=$WORK/out/hp-hrsr1.csv LLAMA_STEP_TRACE=$WORK/out/st-hrsr1.jsonl` |
| grsr2 | grsr2 | on | 131072 | `LLAMA_RS_REPLAY=1 GGML_CUDA_PROFILE=$WORK/out/gp-grsr2.csv GGML_CUDA_PROFILE_MODE=group` |
| gpre2 | gpre2 | on | 131072 | `GGML_CUDA_PROFILE=$WORK/out/gp-gpre2.csv GGML_CUDA_PROFILE_MODE=group` |
| hrsr2 | hrsr2 | on | 131072 | `LLAMA_RS_REPLAY=1 GGML_CUDA_PROFILE_HOST=$WORK/out/hp-hrsr2.csv LLAMA_STEP_TRACE=$WORK/out/st-hrsr2.jsonl` |
| hpre2 | hpre2 | on | 131072 | `GGML_CUDA_PROFILE_HOST=$WORK/out/hp-hpre2.csv LLAMA_STEP_TRACE=$WORK/out/st-hpre2.jsonl` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `gpre1`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `gpre1` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gpre1 | gpre1: 17.62, 17.09 → **17.35** (57.64 ms a token) | — | control | | |
|  | grsr1 | grsr1: 17.18, 16.44 → **16.80** (59.52 ms a token) | — | -0.55 tok/s | -3.2 % | no class (one load) |
|  | pre | pre1: 22.72, 24.02 → **23.35** (42.83 ms a token); pre2: 22.72, 24.03 → **23.36** (42.81 ms a token) | 0.01 | +6.00 tok/s | +34.6 % | no class (one load) |
|  | rsr | rsr1: 22.66, 23.97 → **23.30** (42.93 ms a token); rsr2: 22.69, 23.99 → **23.32** (42.88 ms a token) | 0.02 | +5.96 tok/s | +34.3 % | no class (one load) |
|  | hpre1 | hpre1: 22.56, 23.91 → **23.21** (43.08 ms a token) | — | +5.86 tok/s | +33.8 % | no class (one load) |
|  | hrsr1 | hrsr1: 22.62, 23.87 → **23.23** (43.05 ms a token) | — | +5.88 tok/s | +33.9 % | no class (one load) |
|  | grsr2 | grsr2: 17.31, 17.53 → **17.42** (57.40 ms a token) | — | +0.07 tok/s | +0.4 % | no class (one load) |
|  | gpre2 | gpre2: 17.76, 18.18 → **17.97** (55.66 ms a token) | — | +0.62 tok/s | +3.6 % | no class (one load) |
|  | hrsr2 | hrsr2: 22.71, 23.87 → **23.28** (42.96 ms a token) | — | +5.93 tok/s | +34.2 % | no class (one load) |
|  | hpre2 | hpre2: 22.61, 23.90 → **23.24** (43.04 ms a token) | — | +5.89 tok/s | +33.9 % | no class (one load) |
| 4,096 | gpre1 | gpre1: 19.63, 20.55 → **20.08** (49.81 ms a token) | — | control | | |
|  | grsr1 | grsr1: 19.30, 18.42 → **18.85** (53.05 ms a token) | — | -1.23 tok/s | -6.1 % | no class (one load) |
|  | pre | pre1: 24.59, 26.42 → **25.47** (39.26 ms a token); pre2: 22.40, 26.12 → **24.12** (41.46 ms a token) | 1.35 | +4.72 tok/s | +23.5 % | no class (one load) |
|  | rsr | rsr1: 24.39, 26.09 → **25.21** (39.66 ms a token); rsr2: 24.36, 25.98 → **25.14** (39.77 ms a token) | 0.07 | +5.10 tok/s | +25.4 % | no class (one load) |
|  | hpre1 | hpre1: 24.09, 25.87 → **24.95** (40.08 ms a token) | — | +4.88 tok/s | +24.3 % | no class (one load) |
|  | hrsr1 | hrsr1: 24.26, 26.04 → **25.12** (39.81 ms a token) | — | +5.04 tok/s | +25.1 % | no class (one load) |
|  | grsr2 | grsr2: 19.29, 19.61 → **19.45** (51.42 ms a token) | — | -0.63 tok/s | -3.1 % | no class (one load) |
|  | gpre2 | gpre2: 19.84, 20.32 → **20.08** (49.81 ms a token) | — | +0.00 tok/s | +0.0 % | no class (one load) |
|  | hrsr2 | hrsr2: 24.29, 25.98 → **25.10** (39.83 ms a token) | — | +5.03 tok/s | +25.0 % | no class (one load) |
|  | hpre2 | hpre2: 24.36, 25.54 → **24.94** (40.10 ms a token) | — | +4.86 tok/s | +24.2 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `gpre1` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | gpre1 | gpre1: **18.61** | — | control | | |
|  | grsr1 | grsr1: **17.77** | — | -0.85 tok/s | -4.6 % | no class (one load) |
|  | pre | pre1: **24.36**; pre2: **23.73** | 0.63 | +5.43 tok/s | +29.2 % | no class (one load) |
|  | rsr | rsr1: **24.22**; rsr2: **24.20** | 0.02 | +5.59 tok/s | +30.0 % | no class (one load) |
|  | hpre1 | hpre1: **24.05** | — | +5.44 tok/s | +29.2 % | no class (one load) |
|  | hrsr1 | hrsr1: **24.14** | — | +5.52 tok/s | +29.7 % | no class (one load) |
|  | grsr2 | grsr2: **18.38** | — | -0.23 tok/s | -1.3 % | no class (one load) |
|  | gpre2 | gpre2: **18.96** | — | +0.35 tok/s | +1.9 % | no class (one load) |
|  | hrsr2 | hrsr2: **24.16** | — | +5.54 tok/s | +29.8 % | no class (one load) |
|  | hpre2 | hpre2: **24.06** | — | +5.44 tok/s | +29.2 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `gpre1`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `gpre1` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gpre1 | gpre1: 133.27 (109 steps) | — | control | | |
|  | grsr1 | grsr1: 136.72 (109 steps) | — | +3.45 ms | +2.6 % | no class (one load) |
|  | pre | pre1: 103.39 (109 steps); pre2: 103.36 (109 steps) | 0.03 | -29.90 ms | -22.4 % | no class (one load) |
|  | rsr | rsr1: 103.66 (109 steps); rsr2: 103.53 (109 steps) | 0.13 | -29.68 ms | -22.3 % | no class (one load) |
|  | hpre1 | hpre1: 104.10 (109 steps) | — | -29.17 ms | -21.9 % | no class (one load) |
|  | hrsr1 | hrsr1: 103.82 (109 steps) | — | -29.45 ms | -22.1 % | no class (one load) |
|  | grsr2 | grsr2: 135.66 (109 steps) | — | +2.39 ms | +1.8 % | no class (one load) |
|  | gpre2 | gpre2: 132.25 (109 steps) | — | -1.02 ms | -0.8 % | no class (one load) |
|  | hrsr2 | hrsr2: 103.42 (109 steps) | — | -29.85 ms | -22.4 % | no class (one load) |
|  | hpre2 | hpre2: 103.87 (109 steps) | — | -29.40 ms | -22.1 % | no class (one load) |
| 4,096 | gpre1 | gpre1: 144.93 (90 steps) | — | control | | |
|  | grsr1 | grsr1: 147.38 (90 steps) | — | +2.45 ms | +1.7 % | no class (one load) |
|  | pre | pre1: 115.69 (90 steps); pre2: 126.96 (90 steps) | 11.26 | -23.60 ms | -16.3 % | no class (one load) |
|  | rsr | rsr1: 116.60 (90 steps); rsr2: 116.77 (90 steps) | 0.16 | -28.24 ms | -19.5 % | no class (one load) |
|  | hpre1 | hpre1: 118.05 (90 steps) | — | -26.88 ms | -18.5 % | no class (one load) |
|  | hrsr1 | hrsr1: 117.24 (90 steps) | — | -27.69 ms | -19.1 % | no class (one load) |
|  | grsr2 | grsr2: 147.46 (90 steps) | — | +2.53 ms | +1.7 % | no class (one load) |
|  | gpre2 | gpre2: 143.35 (90 steps) | — | -1.57 ms | -1.1 % | no class (one load) |
|  | hrsr2 | hrsr2: 117.12 (90 steps) | — | -27.81 ms | -19.2 % | no class (one load) |
|  | hpre2 | hpre2: 116.77 (90 steps) | — | -28.16 ms | -19.4 % | no class (one load) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `gpre1`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `gpre1` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gpre1 | gpre1: 138.73 (108 steps) | — | control | | |
|  | grsr1 | grsr1: 144.16 (108 steps) | — | +5.43 ms | +3.9 % | no class (one load) |
|  | pre | pre1: 98.70 (108 steps); pre2: 98.65 (108 steps) | 0.05 | -40.06 ms | -28.9 % | no class (one load) |
|  | rsr | rsr1: 98.89 (108 steps); rsr2: 98.82 (108 steps) | 0.07 | -39.88 ms | -28.7 % | no class (one load) |
|  | hpre1 | hpre1: 99.15 (108 steps) | — | -39.58 ms | -28.5 % | no class (one load) |
|  | hrsr1 | hrsr1: 99.29 (108 steps) | — | -39.44 ms | -28.4 % | no class (one load) |
|  | grsr2 | grsr2: 135.21 (108 steps) | — | -3.52 ms | -2.5 % | no class (one load) |
|  | gpre2 | gpre2: 130.37 (108 steps) | — | -8.36 ms | -6.0 % | no class (one load) |
|  | hrsr2 | hrsr2: 99.29 (108 steps) | — | -39.44 ms | -28.4 % | no class (one load) |
|  | hpre2 | hpre2: 99.20 (108 steps) | — | -39.53 ms | -28.5 % | no class (one load) |
| 4,096 | gpre1 | gpre1: 138.44 (90 steps) | — | control | | |
|  | grsr1 | grsr1: 154.43 (90 steps) | — | +15.99 ms | +11.6 % | no class (one load) |
|  | pre | pre1: 107.68 (90 steps); pre2: 108.91 (90 steps) | 1.23 | -30.15 ms | -21.8 % | no class (one load) |
|  | rsr | rsr1: 109.02 (90 steps); rsr2: 109.50 (90 steps) | 0.48 | -29.19 ms | -21.1 % | no class (one load) |
|  | hpre1 | hpre1: 109.95 (90 steps) | — | -28.50 ms | -20.6 % | no class (one load) |
|  | hrsr1 | hrsr1: 109.24 (90 steps) | — | -29.20 ms | -21.1 % | no class (one load) |
|  | grsr2 | grsr2: 145.05 (90 steps) | — | +6.61 ms | +4.8 % | no class (one load) |
|  | gpre2 | gpre2: 139.99 (90 steps) | — | +1.55 ms | +1.1 % | no class (one load) |
|  | hrsr2 | hrsr2: 109.49 (90 steps) | — | -28.95 ms | -20.9 % | no class (one load) |
|  | hpre2 | hpre2: 111.38 (90 steps) | — | -27.07 ms | -19.5 % | no class (one load) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `gpre1` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | gpre1 | gpre1: 45.7 (64 read on 0 cached) | — | control | | |
|  | grsr1 | grsr1: 45.1 (64 read on 0 cached) | — | -0.6 tok/s | -1.4 % | no class (one load) |
|  | pre | pre1: 50.8 (64 read on 0 cached); pre2: 50.7 (64 read on 0 cached) | 0.1 | +5.0 tok/s | +10.9 % | no class (one load) |
|  | rsr | rsr1: 49.2 (64 read on 0 cached); rsr2: 50.0 (64 read on 0 cached) | 0.9 | +3.8 tok/s | +8.4 % | no class (one load) |
|  | hpre1 | hpre1: 50.9 (64 read on 0 cached) | — | +5.2 tok/s | +11.3 % | no class (one load) |
|  | hrsr1 | hrsr1: 51.7 (64 read on 0 cached) | — | +5.9 tok/s | +13.0 % | no class (one load) |
|  | grsr2 | grsr2: 46.5 (64 read on 0 cached) | — | +0.7 tok/s | +1.6 % | no class (one load) |
|  | gpre2 | gpre2: 47.4 (64 read on 0 cached) | — | +1.6 tok/s | +3.6 % | no class (one load) |
|  | hrsr2 | hrsr2: 51.8 (64 read on 0 cached) | — | +6.1 tok/s | +13.3 % | no class (one load) |
|  | hpre2 | hpre2: 50.8 (64 read on 0 cached) | — | +5.1 tok/s | +11.0 % | no class (one load) |
| 4,096 | gpre1 | gpre1: 66.5 (4032 read on 0 cached) | — | control | | |
|  | grsr1 | grsr1: 65.8 (4032 read on 0 cached) | — | -0.7 tok/s | -1.1 % | no class (one load) |
|  | pre | pre1: 188.3 (4032 read on 0 cached); pre2: 183.1 (4032 read on 0 cached) | 5.2 | +119.2 tok/s | +179.1 % | no class (one load) |
|  | rsr | rsr1: 183.7 (4032 read on 0 cached); rsr2: 186.5 (4032 read on 0 cached) | 2.8 | +118.6 tok/s | +178.2 % | no class (one load) |
|  | hpre1 | hpre1: 111.9 (4032 read on 0 cached) | — | +45.4 tok/s | +68.2 % | no class (one load) |
|  | hrsr1 | hrsr1: 113.0 (4032 read on 0 cached) | — | +46.5 tok/s | +69.9 % | no class (one load) |
|  | grsr2 | grsr2: 65.5 (4032 read on 0 cached) | — | -1.0 tok/s | -1.5 % | no class (one load) |
|  | gpre2 | gpre2: 67.0 (4032 read on 0 cached) | — | +0.5 tok/s | +0.7 % | no class (one load) |
|  | hrsr2 | hrsr2: 113.5 (4032 read on 0 cached) | — | +46.9 tok/s | +70.5 % | no class (one load) |
|  | hpre2 | hpre2: 114.5 (4032 read on 0 cached) | — | +48.0 tok/s | +72.1 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | gpre1 | gpre1: 147 of 321 (0.458), 2.35 a step, 133.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 138.7 ms a step) |
|  | grsr1 | grsr1: 147 of 321 (0.458), 2.35 a step, 136.7 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 144.2 ms a step) |
|  | pre | pre1: 147 of 321 (0.458), 2.35 a step, 103.4 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.7 ms a step); pre2: 147 of 321 (0.458), 2.35 a step, 103.4 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.7 ms a step) |
|  | rsr | rsr1: 147 of 321 (0.458), 2.35 a step, 103.7 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.9 ms a step); rsr2: 147 of 321 (0.458), 2.35 a step, 103.5 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.8 ms a step) |
|  | hpre1 | hpre1: 147 of 321 (0.458), 2.35 a step, 104.1 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.1 ms a step) |
|  | hrsr1 | hrsr1: 147 of 321 (0.458), 2.35 a step, 103.8 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.3 ms a step) |
|  | grsr2 | grsr2: 147 of 321 (0.458), 2.35 a step, 135.7 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 135.2 ms a step) |
|  | gpre2 | gpre2: 147 of 321 (0.458), 2.35 a step, 132.3 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 130.4 ms a step) |
|  | hrsr2 | hrsr2: 147 of 321 (0.458), 2.35 a step, 103.4 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.3 ms a step) |
|  | hpre2 | hpre2: 147 of 321 (0.458), 2.35 a step, 103.9 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.2 ms a step) |
| 4,096 | gpre1 | gpre1: 166 of 264 (0.629), 2.84 a step, 144.9 ms a step |
|  | grsr1 | grsr1: 166 of 264 (0.629), 2.84 a step, 147.4 ms a step |
|  | pre | pre1: 166 of 264 (0.629), 2.84 a step, 115.7 ms a step; pre2: 166 of 264 (0.629), 2.84 a step, 127.0 ms a step |
|  | rsr | rsr1: 166 of 264 (0.629), 2.84 a step, 116.6 ms a step; rsr2: 166 of 264 (0.629), 2.84 a step, 116.8 ms a step |
|  | hpre1 | hpre1: 166 of 264 (0.629), 2.84 a step, 118.1 ms a step |
|  | hrsr1 | hrsr1: 166 of 264 (0.629), 2.84 a step, 117.2 ms a step |
|  | grsr2 | grsr2: 166 of 264 (0.629), 2.84 a step, 147.5 ms a step |
|  | gpre2 | gpre2: 166 of 264 (0.629), 2.84 a step, 143.4 ms a step |
|  | hrsr2 | hrsr2: 166 of 264 (0.629), 2.84 a step, 117.1 ms a step |
|  | hpre2 | hpre2: 166 of 264 (0.629), 2.84 a step, 116.8 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | gpre1 | gpre1: 17.29 tok/s, 159 of 285 (0.558), 2.64 a step, 152.6 ms a step |
|  | grsr1 | grsr1: 19.28 tok/s, 159 of 285 (0.558), 2.64 a step, 136.9 ms a step |
|  | pre | pre1: 25.99 tok/s, 159 of 285 (0.558), 2.64 a step, 101.5 ms a step; pre2: 24.63 tok/s, 159 of 285 (0.558), 2.64 a step, 107.2 ms a step |
|  | rsr | rsr1: 25.96 tok/s, 159 of 285 (0.558), 2.64 a step, 101.7 ms a step; rsr2: 26.03 tok/s, 159 of 285 (0.558), 2.64 a step, 101.4 ms a step |
|  | hpre1 | hpre1: 25.70 tok/s, 159 of 285 (0.558), 2.64 a step, 102.7 ms a step |
|  | hrsr1 | hrsr1: 25.78 tok/s, 159 of 285 (0.558), 2.64 a step, 102.4 ms a step |
|  | grsr2 | grsr2: 19.28 tok/s, 159 of 285 (0.558), 2.64 a step, 136.9 ms a step |
|  | gpre2 | gpre2: 19.81 tok/s, 159 of 285 (0.558), 2.64 a step, 133.2 ms a step |
|  | hrsr2 | hrsr2: 26.03 tok/s, 159 of 285 (0.558), 2.64 a step, 101.4 ms a step |
|  | hpre2 | hpre2: 25.90 tok/s, 159 of 285 (0.558), 2.64 a step, 101.9 ms a step |
| 4,096 | gpre1 | gpre1: 23.58 tok/s, 179 of 228 (0.785), 3.32 a step, 141.0 ms a step |
|  | grsr1 | grsr1: 22.87 tok/s, 179 of 228 (0.785), 3.32 a step, 145.4 ms a step |
|  | pre | pre1: 30.13 tok/s, 179 of 228 (0.785), 3.32 a step, 110.3 ms a step; pre2: 27.43 tok/s, 179 of 228 (0.785), 3.32 a step, 121.2 ms a step |
|  | rsr | rsr1: 30.03 tok/s, 179 of 228 (0.785), 3.32 a step, 110.7 ms a step; rsr2: 30.00 tok/s, 179 of 228 (0.785), 3.32 a step, 110.8 ms a step |
|  | hpre1 | hpre1: 30.12 tok/s, 179 of 228 (0.785), 3.32 a step, 110.4 ms a step |
|  | hrsr1 | hrsr1: 29.98 tok/s, 179 of 228 (0.785), 3.32 a step, 110.9 ms a step |
|  | grsr2 | grsr2: 22.89 tok/s, 179 of 228 (0.785), 3.32 a step, 145.2 ms a step |
|  | gpre2 | gpre2: 23.46 tok/s, 179 of 228 (0.785), 3.32 a step, 141.7 ms a step |
|  | hrsr2 | hrsr2: 29.94 tok/s, 179 of 228 (0.785), 3.32 a step, 111.0 ms a step |
|  | hpre2 | hpre2: 30.01 tok/s, 179 of 228 (0.785), 3.32 a step, 110.8 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 4096 ids at depth 4,096; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 4,096: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 4,096: 4032 on 0 (none).
- Graph reallocations of the target, requests with one per load: gpre1: 0 of 8 requests; grsr1: 0 of 8 requests; pre1: 0 of 8 requests; rsr1: 0 of 8 requests; hpre1: 0 of 8 requests; hrsr1: 0 of 8 requests; grsr2: 0 of 8 requests; gpre2: 0 of 8 requests; rsr2: 0 of 8 requests; pre2: 0 of 8 requests; hrsr2: 0 of 8 requests; hpre2: 0 of 8 requests.
