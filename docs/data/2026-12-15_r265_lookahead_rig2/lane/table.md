## The deep lane: pre, la, la0, hpre1, hla1, hla01, gpre, gla, gla0, hla02, hla2, hpre2

Model file `Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf`, llama-server version: 1.0.0-dev (build 13295, commit 239a146a4b).

256 tokens per request at temperature 0, each request twice per load (pass 1 is the first request at a new depth, pass 2 the same request again). Timed loads, in their order: pre1, la1, la01, hpre1, hla1, hla01, gpre, gla, gla0, la02, la2, pre2, hla02, hla2, hpre2.

| Arm | Loads | Draft | Context | Its own variables and flags |
|---|---|---|---:|---|
| pre (control) | pre1, pre2 | on | 131072 | — |
| la | la1, la2 | on | 131072 | `LLAMA_SPEC_LOOKAHEAD=1` |
| la0 | la01, la02 | on | 131072 | `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0` |
| hpre1 | hpre1 | on | 131072 | `GGML_CUDA_PROFILE_HOST=/var/tmp/r265/out/hp-hpre1.csv LLAMA_STEP_TRACE=/var/tmp/r265/out/st-hpre1.jsonl` |
| hla1 | hla1 | on | 131072 | `LLAMA_SPEC_LOOKAHEAD=1 GGML_CUDA_PROFILE_HOST=/var/tmp/r265/out/hp-hla1.csv LLAMA_STEP_TRACE=/var/tmp/r265/out/st-hla1.jsonl` |
| hla01 | hla01 | on | 131072 | `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 GGML_CUDA_PROFILE_HOST=/var/tmp/r265/out/hp-hla01.csv LLAMA_STEP_TRACE=/var/tmp/r265/out/st-hla01.jsonl` |
| gpre | gpre | on | 131072 | `GGML_CUDA_PROFILE=/var/tmp/r265/out/gp-gpre.csv GGML_CUDA_PROFILE_MODE=group` |
| gla | gla | on | 131072 | `LLAMA_SPEC_LOOKAHEAD=1 GGML_CUDA_PROFILE=/var/tmp/r265/out/gp-gla.csv GGML_CUDA_PROFILE_MODE=group` |
| gla0 | gla0 | on | 131072 | `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 GGML_CUDA_PROFILE=/var/tmp/r265/out/gp-gla0.csv GGML_CUDA_PROFILE_MODE=group` |
| hla02 | hla02 | on | 131072 | `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 GGML_CUDA_PROFILE_HOST=/var/tmp/r265/out/hp-hla02.csv LLAMA_STEP_TRACE=/var/tmp/r265/out/st-hla02.jsonl` |
| hla2 | hla2 | on | 131072 | `LLAMA_SPEC_LOOKAHEAD=1 GGML_CUDA_PROFILE_HOST=/var/tmp/r265/out/hp-hla2.csv LLAMA_STEP_TRACE=/var/tmp/r265/out/st-hla2.jsonl` |
| hpre2 | hpre2 | on | 131072 | `GGML_CUDA_PROFILE_HOST=/var/tmp/r265/out/hp-hpre2.csv LLAMA_STEP_TRACE=/var/tmp/r265/out/st-hpre2.jsonl` |

### Generation, tok/s

Per load: pass 1, pass 2 → the load, with the load's time per token. A load's speed is its two passes' tokens over their time. Spread: the difference between the arm's fastest and slowest load. Class against `pre`: gain when the mean is above the control's by more than the larger of the two spreads, loss when below by more than it, else negligible.

| Depth (tokens) | Arm | Per load | Spread | Against `pre` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pre | pre1: 22.64, 24.07 → **23.33** (42.86 ms a token); pre2: 22.66, 24.07 → **23.34** (42.84 ms a token) | 0.01 | control | | |
|  | la | la1: 19.15, 20.12 → **19.62** (50.96 ms a token); la2: 19.21, 20.20 → **19.69** (50.78 ms a token) | 0.07 | -3.68 tok/s | -15.8 % | loss |
|  | la0 | la01: 17.26, 18.32 → **17.78** (56.26 ms a token); la02: 17.30, 18.35 → **17.81** (56.15 ms a token) | 0.03 | -5.55 tok/s | -23.8 % | loss |
|  | hpre1 | hpre1: 22.59, 23.87 → **23.21** (43.08 ms a token) | — | -0.12 tok/s | -0.5 % | no class (one load) |
|  | hla1 | hla1: 18.97, 19.97 → **19.46** (51.39 ms a token) | — | -3.88 tok/s | -16.6 % | no class (one load) |
|  | hla01 | hla01: 17.11, 18.15 → **17.61** (56.77 ms a token) | — | -5.72 tok/s | -24.5 % | no class (one load) |
|  | gpre | gpre: 17.72, 18.33 → **18.02** (55.49 ms a token) | — | -5.32 tok/s | -22.8 % | no class (one load) |
|  | gla | gla: 11.50, 11.28 → **11.39** (87.82 ms a token) | — | -11.95 tok/s | -51.2 % | no class (one load) |
|  | gla0 | gla0: 9.49, 9.50 → **9.50** (105.30 ms a token) | — | -13.84 tok/s | -59.3 % | no class (one load) |
|  | hla02 | hla02: 17.12, 18.16 → **17.62** (56.74 ms a token) | — | -5.71 tok/s | -24.5 % | no class (one load) |
|  | hla2 | hla2: 18.45, 19.99 → **19.19** (52.12 ms a token) | — | -4.15 tok/s | -17.8 % | no class (one load) |
|  | hpre2 | hpre2: 22.63, 23.92 → **23.26** (43.00 ms a token) | — | -0.08 tok/s | -0.3 % | no class (one load) |
| 4,096 | pre | pre1: 24.01, 26.21 → **25.06** (39.91 ms a token); pre2: 24.52, 26.31 → **25.39** (39.39 ms a token) | 0.33 | control | | |
|  | la | la1: 19.88, 21.76 → **20.78** (48.13 ms a token); la2: 19.95, 21.81 → **20.84** (47.99 ms a token) | 0.06 | -4.41 tok/s | -17.5 % | loss |
|  | la0 | la01: 19.01, 20.80 → **19.86** (50.34 ms a token); la02: 19.03, 20.75 → **19.85** (50.37 ms a token) | 0.01 | -5.36 tok/s | -21.3 % | loss |
|  | hpre1 | hpre1: 24.35, 26.13 → **25.21** (39.67 ms a token) | — | -0.01 tok/s | -0.0 % | no class (one load) |
|  | hla1 | hla1: 19.68, 21.63 → **20.61** (48.52 ms a token) | — | -4.61 tok/s | -18.3 % | no class (one load) |
|  | hla01 | hla01: 17.52, 20.34 → **18.82** (53.13 ms a token) | — | -6.40 tok/s | -25.4 % | no class (one load) |
|  | gpre | gpre: 19.78, 20.19 → **19.99** (50.03 ms a token) | — | -5.23 tok/s | -20.8 % | no class (one load) |
|  | gla | gla: 11.53, 11.68 → **11.61** (86.15 ms a token) | — | -13.61 tok/s | -54.0 % | no class (one load) |
|  | gla0 | gla0: 10.36, 11.23 → **10.77** (92.83 ms a token) | — | -14.45 tok/s | -57.3 % | no class (one load) |
|  | hla02 | hla02: 18.78, 20.56 → **19.63** (50.95 ms a token) | — | -5.59 tok/s | -22.2 % | no class (one load) |
|  | hla2 | hla2: 19.62, 21.48 → **20.51** (48.75 ms a token) | — | -4.71 tok/s | -18.7 % | no class (one load) |
|  | hpre2 | hpre2: 24.40, 26.06 → **25.21** (39.67 ms a token) | — | -0.02 tok/s | -0.1 % | no class (one load) |

### Generation over all depths, tok/s

Every depth's tokens over their time, per load.

| Depth (tokens) | Arm | Per load | Spread | Against `pre` | | Class |
|---:|---|---|---:|---:|---:|---|
| all | pre | pre1: **24.17**; pre2: **24.32** | 0.15 | control | | |
|  | la | la1: **20.18**; la2: **20.25** | 0.07 | -4.03 tok/s | -16.6 % | loss |
|  | la0 | la01: **18.76**; la02: **18.78** | 0.01 | -5.47 tok/s | -22.6 % | loss |
|  | hpre1 | hpre1: **24.17** | — | -0.07 tok/s | -0.3 % | no class (one load) |
|  | hla1 | hla1: **20.02** | — | -4.22 tok/s | -17.4 % | no class (one load) |
|  | hla01 | hla01: **18.20** | — | -6.05 tok/s | -24.9 % | no class (one load) |
|  | gpre | gpre: **18.95** | — | -5.29 tok/s | -21.8 % | no class (one load) |
|  | gla | gla: **11.50** | — | -12.75 tok/s | -52.6 % | no class (one load) |
|  | gla0 | gla0: **10.09** | — | -14.15 tok/s | -58.4 % | no class (one load) |
|  | hla02 | hla02: **18.57** | — | -5.67 tok/s | -23.4 % | no class (one load) |
|  | hla2 | hla2: **19.83** | — | -4.42 tok/s | -18.2 % | no class (one load) |
|  | hpre2 | hpre2: **24.19** | — | -0.05 tok/s | -0.2 % | no class (one load) |

### The step on pass 1 (the first request at a new depth), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pre`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pre` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pre | pre1: 103.73 (109 steps); pre2: 103.65 (109 steps) | 0.08 | control | | |
|  | la | la1: 140.74 (95 steps); la2: 140.31 (95 steps) | 0.43 | +36.84 ms | +35.5 % | loss |
|  | la0 | la01: 162.96 (91 steps); la02: 162.61 (91 steps) | 0.35 | +59.10 ms | +57.0 % | loss |
|  | hpre1 | hpre1: 103.97 (109 steps) | — | +0.29 ms | +0.3 % | no class (one load) |
|  | hla1 | hla1: 142.02 (95 steps) | — | +38.33 ms | +37.0 % | no class (one load) |
|  | hla01 | hla01: 164.41 (91 steps) | — | +60.72 ms | +58.6 % | no class (one load) |
|  | gpre | gpre: 132.57 (109 steps) | — | +28.88 ms | +27.9 % | no class (one load) |
|  | gla | gla: 234.37 (95 steps) | — | +130.69 ms | +126.0 % | no class (one load) |
|  | gla0 | gla0: 296.30 (91 steps) | — | +192.61 ms | +185.8 % | no class (one load) |
|  | hla02 | hla02: 164.33 (91 steps) | — | +60.65 ms | +58.5 % | no class (one load) |
|  | hla2 | hla2: 146.08 (95 steps) | — | +42.39 ms | +40.9 % | no class (one load) |
|  | hpre2 | hpre2: 103.79 (109 steps) | — | +0.10 ms | +0.1 % | no class (one load) |
| 4,096 | pre | pre1: 118.49 (90 steps); pre2: 116.00 (90 steps) | 2.48 | control | | |
|  | la | la1: 167.23 (77 steps); la2: 166.62 (77 steps) | 0.61 | +49.68 ms | +42.4 % | loss |
|  | la0 | la01: 177.23 (76 steps); la02: 177.02 (76 steps) | 0.21 | +59.88 ms | +51.1 % | loss |
|  | hpre1 | hpre1: 116.81 (90 steps) | — | -0.43 ms | -0.4 % | no class (one load) |
|  | hla1 | hla1: 168.92 (77 steps) | — | +51.67 ms | +44.1 % | no class (one load) |
|  | hla01 | hla01: 192.29 (76 steps) | — | +75.05 ms | +64.0 % | no class (one load) |
|  | gpre | gpre: 143.77 (90 steps) | — | +26.53 ms | +22.6 % | no class (one load) |
|  | gla | gla: 288.29 (77 steps) | — | +171.05 ms | +145.9 % | no class (one load) |
|  | gla0 | gla0: 325.28 (76 steps) | — | +208.03 ms | +177.4 % | no class (one load) |
|  | hla02 | hla02: 179.38 (76 steps) | — | +62.14 ms | +53.0 % | no class (one load) |
|  | hla2 | hla2: 169.42 (77 steps) | — | +52.18 ms | +44.5 % | no class (one load) |
|  | hpre2 | hpre2: 116.55 (90 steps) | — | -0.69 ms | -0.6 % | no class (one load) |

### The step on pass 2 (the same request again), ms

A step is one pass of the main model: it yields one token of its own and the draft tokens it accepts, so a request's steps are its generated tokens minus the accepted ones, and the time of a step is the request's generation time over its steps. Loads that write different replies accept different shares of the draft, so their tok/s differ by more than their steps do. Per load: the request of this pass, with its steps. Class against `pre`: gain when the mean is below the control's by more than the larger of the two spreads, loss when above by more than it, else negligible; none for an arm whose draft is not in the control's state, since its steps yield other tokens.

| Depth (tokens) | Arm | Per load | Spread | Against `pre` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pre | pre1: 98.48 (108 steps); pre2: 98.50 (108 steps) | 0.02 | control | | |
|  | la | la1: 135.36 (94 steps); la2: 134.79 (94 steps) | 0.56 | +36.59 ms | +37.1 % | loss |
|  | la0 | la01: 157.02 (89 steps); la02: 156.78 (89 steps) | 0.24 | +58.41 ms | +59.3 % | loss |
|  | hpre1 | hpre1: 99.29 (108 steps) | — | +0.80 ms | +0.8 % | no class (one load) |
|  | hla1 | hla1: 136.37 (94 steps) | — | +37.89 ms | +38.5 % | no class (one load) |
|  | hla01 | hla01: 158.49 (89 steps) | — | +60.01 ms | +60.9 % | no class (one load) |
|  | gpre | gpre: 129.29 (108 steps) | — | +30.80 ms | +31.3 % | no class (one load) |
|  | gla | gla: 241.48 (94 steps) | — | +142.99 ms | +145.2 % | no class (one load) |
|  | gla0 | gla0: 302.83 (89 steps) | — | +204.35 ms | +207.5 % | no class (one load) |
|  | hla02 | hla02: 158.38 (89 steps) | — | +59.89 ms | +60.8 % | no class (one load) |
|  | hla2 | hla2: 136.27 (94 steps) | — | +37.78 ms | +38.4 % | no class (one load) |
|  | hpre2 | hpre2: 99.08 (108 steps) | — | +0.59 ms | +0.6 % | no class (one load) |
| 4,096 | pre | pre1: 108.53 (90 steps); pre2: 108.10 (90 steps) | 0.43 | control | | |
|  | la | la1: 156.88 (75 steps); la2: 156.52 (75 steps) | 0.36 | +48.39 ms | +44.7 % | loss |
|  | la0 | la01: 166.28 (74 steps); la02: 166.70 (74 steps) | 0.42 | +58.18 ms | +53.7 % | loss |
|  | hpre1 | hpre1: 108.84 (90 steps) | — | +0.52 ms | +0.5 % | no class (one load) |
|  | hla1 | hla1: 157.81 (75 steps) | — | +49.49 ms | +45.7 % | no class (one load) |
|  | hla01 | hla01: 170.11 (74 steps) | — | +61.79 ms | +57.0 % | no class (one load) |
|  | gpre | gpre: 140.85 (90 steps) | — | +32.54 ms | +30.0 % | no class (one load) |
|  | gla | gla: 292.14 (75 steps) | — | +183.83 ms | +169.7 % | no class (one load) |
|  | gla0 | gla0: 308.18 (74 steps) | — | +199.87 ms | +184.5 % | no class (one load) |
|  | hla02 | hla02: 168.26 (74 steps) | — | +59.94 ms | +55.3 % | no class (one load) |
|  | hla2 | hla2: 158.89 (75 steps) | — | +50.58 ms | +46.7 % | no class (one load) |
|  | hpre2 | hpre2: 109.14 (90 steps) | — | +0.82 ms | +0.8 % | no class (one load) |

### Prompt reading, tok/s

Per load: the tokens read at that depth over their time (a prime request reads a chunk on top of the cache; without primes each decode request reads its prompt), with the tokens read and the tokens reused. Requests that read under 32 tokens are left out.

| Depth (tokens) | Arm | Per load | Spread | Against `pre` | | Class |
|---:|---|---|---:|---:|---:|---|
| 0 | pre | pre1: 49.7 (64 read on 0 cached); pre2: 49.2 (64 read on 0 cached) | 0.5 | control | | |
|  | la | la1: 51.0 (64 read on 0 cached); la2: 49.7 (64 read on 0 cached) | 1.3 | +0.9 tok/s | +1.8 % | negligible |
|  | la0 | la01: 50.1 (64 read on 0 cached); la02: 50.0 (64 read on 0 cached) | 0.0 | +0.6 tok/s | +1.1 % | gain |
|  | hpre1 | hpre1: 50.3 (64 read on 0 cached) | — | +0.8 tok/s | +1.6 % | no class (one load) |
|  | hla1 | hla1: 50.6 (64 read on 0 cached) | — | +1.1 tok/s | +2.3 % | no class (one load) |
|  | hla01 | hla01: 50.4 (64 read on 0 cached) | — | +0.9 tok/s | +1.9 % | no class (one load) |
|  | gpre | gpre: 47.1 (64 read on 0 cached) | — | -2.4 tok/s | -4.8 % | no class (one load) |
|  | gla | gla: 46.5 (64 read on 0 cached) | — | -3.0 tok/s | -6.0 % | no class (one load) |
|  | gla0 | gla0: 45.6 (64 read on 0 cached) | — | -3.9 tok/s | -7.8 % | no class (one load) |
|  | hla02 | hla02: 49.4 (64 read on 0 cached) | — | -0.1 tok/s | -0.1 % | no class (one load) |
|  | hla2 | hla2: 50.1 (64 read on 0 cached) | — | +0.6 tok/s | +1.3 % | no class (one load) |
|  | hpre2 | hpre2: 52.7 (64 read on 0 cached) | — | +3.2 tok/s | +6.5 % | no class (one load) |
| 4,096 | pre | pre1: 149.4 (4032 read on 0 cached); pre2: 190.7 (4032 read on 0 cached) | 41.3 | control | | |
|  | la | la1: 195.6 (4032 read on 0 cached); la2: 194.1 (4032 read on 0 cached) | 1.5 | +24.9 tok/s | +14.6 % | negligible |
|  | la0 | la01: 192.2 (4032 read on 0 cached); la02: 196.2 (4032 read on 0 cached) | 3.9 | +24.2 tok/s | +14.2 % | negligible |
|  | hpre1 | hpre1: 114.7 (4032 read on 0 cached) | — | -55.3 tok/s | -32.6 % | no class (one load) |
|  | hla1 | hla1: 116.8 (4032 read on 0 cached) | — | -53.2 tok/s | -31.3 % | no class (one load) |
|  | hla01 | hla01: 113.9 (4032 read on 0 cached) | — | -56.2 tok/s | -33.0 % | no class (one load) |
|  | gpre | gpre: 65.3 (4032 read on 0 cached) | — | -104.7 tok/s | -61.6 % | no class (one load) |
|  | gla | gla: 65.3 (4032 read on 0 cached) | — | -104.7 tok/s | -61.6 % | no class (one load) |
|  | gla0 | gla0: 65.3 (4032 read on 0 cached) | — | -104.8 tok/s | -61.6 % | no class (one load) |
|  | hla02 | hla02: 117.4 (4032 read on 0 cached) | — | -52.6 tok/s | -31.0 % | no class (one load) |
|  | hla2 | hla2: 113.4 (4032 read on 0 cached) | — | -56.6 tok/s | -33.3 % | no class (one load) |
|  | hpre2 | hpre2: 115.2 (4032 read on 0 cached) | — | -54.9 tok/s | -32.3 % | no class (one load) |

### The draft and the step

Per load, pass 1: draft tokens accepted of drafted (the share), tokens a step (generated tokens over steps, a step being one pass of the main model: generated minus accepted), and the time of a step. Pass 2 is listed where its counters differ.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | pre | pre1: 147 of 321 (0.458), 2.35 a step, 103.7 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.5 ms a step); pre2: 147 of 321 (0.458), 2.35 a step, 103.6 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 98.5 ms a step) |
|  | la | la1: 161 of 491 (0.328), 2.69 a step, 140.7 ms a step (pass 2: 162 of 488 (0.332), 2.72 a step, 135.4 ms a step); la2: 161 of 491 (0.328), 2.69 a step, 140.3 ms a step (pass 2: 162 of 488 (0.332), 2.72 a step, 134.8 ms a step) |
|  | la0 | la01: 165 of 619 (0.267), 2.81 a step, 163.0 ms a step (pass 2: 167 of 605 (0.276), 2.88 a step, 157.0 ms a step); la02: 165 of 619 (0.267), 2.81 a step, 162.6 ms a step (pass 2: 167 of 605 (0.276), 2.88 a step, 156.8 ms a step) |
|  | hpre1 | hpre1: 147 of 321 (0.458), 2.35 a step, 104.0 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.3 ms a step) |
|  | hla1 | hla1: 161 of 491 (0.328), 2.69 a step, 142.0 ms a step (pass 2: 162 of 488 (0.332), 2.72 a step, 136.4 ms a step) |
|  | hla01 | hla01: 165 of 619 (0.267), 2.81 a step, 164.4 ms a step (pass 2: 167 of 605 (0.276), 2.88 a step, 158.5 ms a step) |
|  | gpre | gpre: 147 of 321 (0.458), 2.35 a step, 132.6 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 129.3 ms a step) |
|  | gla | gla: 161 of 491 (0.328), 2.69 a step, 234.4 ms a step (pass 2: 162 of 488 (0.332), 2.72 a step, 241.5 ms a step) |
|  | gla0 | gla0: 165 of 619 (0.267), 2.81 a step, 296.3 ms a step (pass 2: 167 of 605 (0.276), 2.88 a step, 302.8 ms a step) |
|  | hla02 | hla02: 165 of 619 (0.267), 2.81 a step, 164.3 ms a step (pass 2: 167 of 605 (0.276), 2.88 a step, 158.4 ms a step) |
|  | hla2 | hla2: 161 of 491 (0.328), 2.69 a step, 146.1 ms a step (pass 2: 162 of 488 (0.332), 2.72 a step, 136.3 ms a step) |
|  | hpre2 | hpre2: 147 of 321 (0.458), 2.35 a step, 103.8 ms a step (pass 2: 148 of 318 (0.465), 2.37 a step, 99.1 ms a step) |
| 4,096 | pre | pre1: 166 of 264 (0.629), 2.84 a step, 118.5 ms a step; pre2: 166 of 264 (0.629), 2.84 a step, 116.0 ms a step |
|  | la | la1: 179 of 465 (0.385), 3.32 a step, 167.2 ms a step (pass 2: 181 of 455 (0.398), 3.41 a step, 156.9 ms a step); la2: 179 of 465 (0.385), 3.32 a step, 166.6 ms a step (pass 2: 181 of 455 (0.398), 3.41 a step, 156.5 ms a step) |
|  | la0 | la01: 180 of 510 (0.353), 3.37 a step, 177.2 ms a step (pass 2: 182 of 496 (0.367), 3.46 a step, 166.3 ms a step); la02: 180 of 510 (0.353), 3.37 a step, 177.0 ms a step (pass 2: 182 of 496 (0.367), 3.46 a step, 166.7 ms a step) |
|  | hpre1 | hpre1: 166 of 264 (0.629), 2.84 a step, 116.8 ms a step |
|  | hla1 | hla1: 179 of 465 (0.385), 3.32 a step, 168.9 ms a step (pass 2: 181 of 455 (0.398), 3.41 a step, 157.8 ms a step) |
|  | hla01 | hla01: 180 of 510 (0.353), 3.37 a step, 192.3 ms a step (pass 2: 182 of 496 (0.367), 3.46 a step, 170.1 ms a step) |
|  | gpre | gpre: 166 of 264 (0.629), 2.84 a step, 143.8 ms a step |
|  | gla | gla: 179 of 465 (0.385), 3.32 a step, 288.3 ms a step (pass 2: 181 of 455 (0.398), 3.41 a step, 292.1 ms a step) |
|  | gla0 | gla0: 180 of 510 (0.353), 3.37 a step, 325.3 ms a step (pass 2: 182 of 496 (0.367), 3.46 a step, 308.2 ms a step) |
|  | hla02 | hla02: 180 of 510 (0.353), 3.37 a step, 179.4 ms a step (pass 2: 182 of 496 (0.367), 3.46 a step, 168.3 ms a step) |
|  | hla2 | hla2: 179 of 465 (0.385), 3.32 a step, 169.4 ms a step (pass 2: 181 of 455 (0.398), 3.41 a step, 158.9 ms a step) |
|  | hpre2 | hpre2: 166 of 264 (0.629), 2.84 a step, 116.6 ms a step |

### The sampler pass

One request per depth and load with the server line's own sampler and a fixed seed: tok/s, the draft counters and the step.

| Depth (tokens) | Arm | Per load |
|---:|---|---|
| 0 | pre | pre1: 23.89 tok/s, 159 of 285 (0.558), 2.64 a step, 110.5 ms a step; pre2: 26.00 tok/s, 159 of 285 (0.558), 2.64 a step, 101.5 ms a step |
|  | la | la1: 28.14 tok/s, 189 of 315 (0.600), 3.82 a step, 135.8 ms a step; la2: 28.21 tok/s, 189 of 315 (0.600), 3.82 a step, 135.4 ms a step |
|  | la0 | la01: 21.23 tok/s, 182 of 501 (0.363), 3.46 a step, 163.0 ms a step; la02: 21.29 tok/s, 182 of 501 (0.363), 3.46 a step, 162.5 ms a step |
|  | hpre1 | hpre1: 25.89 tok/s, 159 of 285 (0.558), 2.64 a step, 101.9 ms a step |
|  | hla1 | hla1: 27.89 tok/s, 189 of 315 (0.600), 3.82 a step, 137.0 ms a step |
|  | hla01 | hla01: 20.99 tok/s, 182 of 501 (0.363), 3.46 a step, 164.9 ms a step |
|  | gpre | gpre: 19.75 tok/s, 159 of 285 (0.558), 2.64 a step, 133.6 ms a step |
|  | gla | gla: 17.41 tok/s, 189 of 315 (0.600), 3.82 a step, 219.4 ms a step |
|  | gla0 | gla0: 11.61 tok/s, 182 of 501 (0.363), 3.46 a step, 298.1 ms a step |
|  | hla02 | hla02: 21.03 tok/s, 182 of 501 (0.363), 3.46 a step, 164.5 ms a step |
|  | hla2 | hla2: 25.77 tok/s, 189 of 315 (0.600), 3.82 a step, 148.3 ms a step |
|  | hpre2 | hpre2: 25.84 tok/s, 159 of 285 (0.558), 2.64 a step, 102.1 ms a step |
| 4,096 | pre | pre1: 30.31 tok/s, 179 of 228 (0.785), 3.32 a step, 109.7 ms a step; pre2: 30.15 tok/s, 179 of 228 (0.785), 3.32 a step, 110.3 ms a step |
|  | la | la1: 24.52 tok/s, 183 of 348 (0.526), 3.51 a step, 143.0 ms a step; la2: 24.46 tok/s, 183 of 348 (0.526), 3.51 a step, 143.4 ms a step |
|  | la0 | la01: 20.33 tok/s, 182 of 502 (0.363), 3.46 a step, 170.2 ms a step; la02: 20.32 tok/s, 182 of 502 (0.363), 3.46 a step, 170.2 ms a step |
|  | hpre1 | hpre1: 30.02 tok/s, 179 of 228 (0.785), 3.32 a step, 110.8 ms a step |
|  | hla1 | hla1: 24.30 tok/s, 183 of 348 (0.526), 3.51 a step, 144.3 ms a step |
|  | hla01 | hla01: 20.04 tok/s, 182 of 502 (0.363), 3.46 a step, 172.6 ms a step |
|  | gpre | gpre: 23.55 tok/s, 179 of 228 (0.785), 3.32 a step, 141.2 ms a step |
|  | gla | gla: 14.93 tok/s, 183 of 348 (0.526), 3.51 a step, 234.8 ms a step |
|  | gla0 | gla0: 10.65 tok/s, 182 of 502 (0.363), 3.46 a step, 324.7 ms a step |
|  | hla02 | hla02: 20.12 tok/s, 182 of 502 (0.363), 3.46 a step, 172.0 ms a step |
|  | hla2 | hla2: 22.34 tok/s, 183 of 348 (0.526), 3.51 a step, 156.9 ms a step |
|  | hpre2 | hpre2: 30.11 tok/s, 179 of 228 (0.785), 3.32 a step, 110.4 ms a step |

### Checks

- Times: every load started on a machine checked quiet (valid=1).
- Prompts: 64 ids at depth 0, 4096 ids at depth 4,096; the same ids on every load and pass.
- Tokens out: 256 on every timed request.
- Greedy reply at depth 0: the same on every pass and load of every arm.
- Greedy reply at depth 4,096: the same on every pass and load of every arm.
- Primes (read on cached, the cache's source): 4,096: 4032 on 0 (none).
- Graph reallocations of the target, requests with one per load: pre1: 0 of 8 requests; la1: 0 of 8 requests; la01: 0 of 8 requests; hpre1: 0 of 8 requests; hla1: 0 of 8 requests; hla01: 0 of 8 requests; gpre: 0 of 8 requests; gla: 0 of 8 requests; gla0: 0 of 8 requests; la02: 0 of 8 requests; la2: 0 of 8 requests; pre2: 0 of 8 requests; hla02: 0 of 8 requests; hla2: 0 of 8 requests; hpre2: 0 of 8 requests.
