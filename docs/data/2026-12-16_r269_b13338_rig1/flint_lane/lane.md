# R269: Flint's decode step and prompt read on the base 357ead6d8 (`ref`) and the b13338 candidate 9db04e32e (`new`), and the host's swap

Loads in order: `ref1` (ref), `new1` (new), `ref2` (ref), `new2` (new). A step is one pass of the main model (one generated token: the preset has no draft file); its time is the request's generation time over its steps (generated tokens minus accepted draft tokens). Class of `new` against `ref` for a time: the spread is the larger of the two arms' slowest-minus-fastest load; a loss when `new`'s mean is above `ref`'s by more than the spread, a gain when below by more, negligible otherwise.

## The step, ms, each load by value

| Request | `ref1` | `new1` | `ref2` | `new2` | spread | new − ref | class |
|---|---:|---:|---:|---:|---:|---:|---|
| depth 0, pass 1 | 21.80 | 21.15 | 22.48 | 23.13 | 1.98 | +0.00 (+0.00 %) | **negligible** |
| depth 0, pass 2 | 18.23 | 18.33 | 18.21 | 18.26 | 0.07 | +0.07 (+0.41 %) | **loss** |
| depth 0, sampler pass | 18.02 | 18.04 | 18.48 | 18.39 | 0.46 | -0.03 (-0.17 %) | **negligible** |
| depth 8,192, pass 1 | 22.40 | 21.78 | 21.77 | 22.14 | 0.64 | -0.12 (-0.57 %) | **negligible** |
| depth 8,192, pass 2 | 19.59 | 19.76 | 19.55 | 19.72 | 0.04 | +0.17 (+0.85 %) | **loss** |
| depth 8,192, sampler pass | 23.22 | 23.54 | 23.18 | 23.49 | 0.04 | +0.31 (+1.35 %) | **loss** |
| every greedy decode request (pooled) | 20.51 | 20.25 | 20.50 | 20.81 | 0.56 | +0.03 (+0.14 %) | **negligible** |
| every request with the sampler too (pooled) | 20.54 | 20.43 | 20.61 | 20.86 | 0.43 | +0.07 (+0.32 %) | **negligible** |

## The prompt read, ms a prompt token, each load by value

The prime reads the prompt without its 64-token tail, on top of what the previous depth left in the cache; the first decode pass at each depth reads the tail. Lower is faster; the class as for the step.

| Request | `ref1` | `new1` | `ref2` | `new2` | spread | new − ref | class |
|---|---:|---:|---:|---:|---:|---:|---|
| depth 0, tail (decode pass 1), 64 tokens | 11.10 | 11.09 | 11.11 | 11.16 | 0.07 | +0.02 (+0.15 %) | **negligible** |
| depth 8,192, prime, 8128 tokens | 1.70 | 1.69 | 1.68 | 1.77 | 0.08 | +0.04 (+2.19 %) | **negligible** |
| depth 8,192, tail (decode pass 1), 64 tokens | 10.55 | 10.44 | 10.38 | 10.42 | 0.17 | -0.04 (-0.38 %) | **negligible** |

## The host's memory per load, MiB

Before the load (the quiet check), the server up, and the load's worst from the RAM watchdog's samples (one a second): most swap used, least MemAvailable, least usable (MemAvailable minus CmaFree), most written to swap within 10 s.

| Load | arm | before: avail, swap | first sample: swap | up: avail, swap | worst: swap, avail, usable, swap-out 10 s |
|---|---|---|---:|---|---|
| `warm` | ref | 3085, 16 | 16 | 1411, 306 | 311, 1128, 1128, 217 |
| `ref1` | ref | 3172, 54 | 54 | 1398, 308 | 307, 1142, 1142, 107 |
| `new1` | new | 3182, 56 | 56 | 1256, 307 | 306, 1030, 1030, 226 |
| `ref2` | ref | 3159, 57 | 57 | 1410, 312 | 312, 1149, 1149, 232 |
| `new2` | new | 3186, 58 | 58 | 1275, 309 | 309, 1022, 1022, 229 |

## Swap while each decode request ran

Per load: the most swap used and the most written to swap within 10 s during any greedy decode request.

| Load | arm | pooled step, ms | swap used during decode, max | swap-out 10 s during decode, max |
|---|---|---:|---:|---:|
| `ref1` | ref | 20.51 | 307 | 0 |
| `new1` | new | 20.25 | 306 | 0 |
| `ref2` | ref | 20.50 | 312 | 0 |
| `new2` | new | 20.81 | 309 | 0 |
