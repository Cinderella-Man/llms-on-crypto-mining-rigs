hrsr2: 998 evaluations in 1 pieces (cut at gaps over 2000 ms): 998 evaluations and 77 main passes
evaluations between main passes, by card: card 8: 304; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d4096s | 77 | 0 | 76 | 4: 76 | 73 |

**hrsr2, all requests: 73 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 111.87 | 111.20 | 109.37 | 114.49 |
| verify_span | 96.16 | 96.17 | 94.39 | 97.69 |
|   verify_gpu (the nine cards) | 92.58 | 92.59 | 90.83 | 94.12 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.58 | 3.58 | 3.56 | 3.61 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.17 | 1.16 | 1.11 | 1.25 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.16 | 2.86 | 2.85 | 2.94 |
| pass 1: turn | 1.01 | 1.01 | 0.96 | 1.07 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 3.09 | 2.84 | 2.82 | 2.91 |
| pass 2: turn | 0.97 | 0.97 | 0.92 | 1.01 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 3.05 | 2.85 | 2.83 | 2.91 |
| pass 3: turn (the server before the next verify) | 2.27 | 2.15 | 0.97 | 3.74 |
| the draft's span (all passes) | 15.71 | 14.86 | 13.60 | 18.36 |
|   the draft's GPU time on its last card | 10.29 | 9.57 | 9.51 | 9.66 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.15 | 3.13 | 3.02 | 3.29 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.35 | 3.35 | 3.26 | 3.44 |

verify_gpu per card, median ms: 11.25, 11.32, 10.82, 11.52, 9.08, 10.53, 9.73, 10.33, 8.07

**hrsr2, d4096s: 73 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 111.87 | 111.20 | 109.37 | 114.49 |
| verify_span | 96.16 | 96.17 | 94.39 | 97.69 |
|   verify_gpu (the nine cards) | 92.58 | 92.59 | 90.83 | 94.12 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.58 | 3.58 | 3.56 | 3.61 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.17 | 1.16 | 1.11 | 1.25 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.16 | 2.86 | 2.85 | 2.94 |
| pass 1: turn | 1.01 | 1.01 | 0.96 | 1.07 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 3.09 | 2.84 | 2.82 | 2.91 |
| pass 2: turn | 0.97 | 0.97 | 0.92 | 1.01 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 3.05 | 2.85 | 2.83 | 2.91 |
| pass 3: turn (the server before the next verify) | 2.27 | 2.15 | 0.97 | 3.74 |
| the draft's span (all passes) | 15.71 | 14.86 | 13.60 | 18.36 |
|   the draft's GPU time on its last card | 10.29 | 9.57 | 9.51 | 9.66 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.15 | 3.13 | 3.02 | 3.29 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.35 | 3.35 | 3.26 | 3.44 |

verify_gpu per card, median ms: 11.25, 11.32, 10.82, 11.52, 9.08, 10.53, 9.73, 10.33, 8.07

