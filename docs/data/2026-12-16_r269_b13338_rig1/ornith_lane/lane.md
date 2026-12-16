# R269: Ornith's decode step and prompt read on the base 357ead6d8 (`ref`) and the b13338 candidate 9db04e32e (`new`), and the host's swap

Loads in order: `ref1` (ref), `new1` (new), `ref2` (ref), `new2` (new). A step is one pass of the main model (one generated token: the preset has no draft file); its time is the request's generation time over its steps (generated tokens minus accepted draft tokens). Class of `new` against `ref` for a time: the spread is the larger of the two arms' slowest-minus-fastest load; a loss when `new`'s mean is above `ref`'s by more than the spread, a gain when below by more, negligible otherwise.

## The step, ms, each load by value

| Request | `ref1` | `new1` | `ref2` | `new2` | spread | new − ref | class |
|---|---:|---:|---:|---:|---:|---:|---|
| depth 0, pass 1 | 54.69 | 53.42 | 55.42 | 55.46 | 2.04 | -0.61 (-1.11 %) | **negligible** |
| depth 0, pass 2 | 50.06 | 48.65 | 50.11 | 48.69 | 0.05 | -1.41 (-2.83 %) | **gain** |
| depth 0, sampler pass | 56.41 | 55.58 | 54.80 | 53.26 | 2.33 | -1.19 (-2.14 %) | **negligible** |
| depth 8,192, pass 1 | 56.95 | 56.15 | 59.47 | 56.22 | 2.52 | -2.02 (-3.47 %) | **negligible** |
| depth 8,192, pass 2 | 54.88 | 53.51 | 54.90 | 53.54 | 0.02 | -1.36 (-2.48 %) | **gain** |
| depth 8,192, sampler pass | 55.29 | 53.65 | 55.28 | 53.67 | 0.01 | -1.62 (-2.93 %) | **gain** |
| every greedy decode request (pooled) | 54.14 | 52.94 | 54.97 | 53.48 | 0.83 | -1.35 (-2.48 %) | **gain** |
| every request with the sampler too (pooled) | 54.71 | 53.50 | 55.00 | 53.47 | 0.28 | -1.37 (-2.50 %) | **gain** |

## The prompt read, ms a prompt token, each load by value

The prime reads the prompt without its 64-token tail, on top of what the previous depth left in the cache; the first decode pass at each depth reads the tail. Lower is faster; the class as for the step.

| Request | `ref1` | `new1` | `ref2` | `new2` | spread | new − ref | class |
|---|---:|---:|---:|---:|---:|---:|---|
| depth 0, tail (decode pass 1), 64 tokens | 24.89 | 25.34 | 24.81 | 25.44 | 0.09 | +0.54 (+2.18 %) | **loss** |
| depth 8,192, prime, 8128 tokens | 4.36 | 4.42 | 4.40 | 4.45 | 0.04 | +0.06 (+1.26 %) | **loss** |
| depth 8,192, tail (decode pass 1), 64 tokens | 28.18 | 28.40 | 28.05 | 28.46 | 0.13 | +0.31 (+1.10 %) | **loss** |

## The host's memory per load, MiB

Before the load (the quiet check), the server up, and the load's worst from the RAM watchdog's samples (one a second): most swap used, least MemAvailable, least usable (MemAvailable minus CmaFree), most written to swap within 10 s.

| Load | arm | before: avail, swap | first sample: swap | up: avail, swap | worst: swap, avail, usable, swap-out 10 s |
|---|---|---|---:|---|---|
| `warm` | ref | 3108, 32 | 32 | 1472, 345 | 359, 1230, 1230, 278 |
| `ref1` | ref | 3122, 58 | 59 | 1486, 345 | 353, 1218, 1218, 255 |
| `new1` | new | 3163, 58 | 59 | 1384, 342 | 350, 1184, 1184, 254 |
| `ref2` | ref | 3137, 59 | 59 | 1473, 346 | 354, 1212, 1212, 261 |
| `new2` | new | 3128, 59 | 59 | 1390, 342 | 350, 1171, 1171, 245 |

## Swap while each decode request ran

Per load: the most swap used and the most written to swap within 10 s during any greedy decode request.

| Load | arm | pooled step, ms | swap used during decode, max | swap-out 10 s during decode, max |
|---|---|---:|---:|---:|
| `ref1` | ref | 54.14 | 345 | 0 |
| `new1` | new | 52.94 | 342 | 0 |
| `ref2` | ref | 54.97 | 346 | 0 |
| `new2` | new | 53.48 | 342 | 0 |
