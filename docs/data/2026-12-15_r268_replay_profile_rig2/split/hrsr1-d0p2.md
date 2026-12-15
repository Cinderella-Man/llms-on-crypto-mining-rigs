hrsr1: 1398 evaluations in 1 pieces (cut at gaps over 2000 ms): 1398 evaluations and 108 main passes
evaluations between main passes, by card: card 8: 425; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d0p2 | 108 | 0 | 107 | 1: 1, 4: 106 | 103 |

**hrsr1, all requests: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 100.05 | 99.83 | 98.46 | 101.33 |
| verify_span | 87.55 | 87.49 | 86.12 | 88.97 |
|   verify_gpu (the nine cards) | 84.04 | 83.98 | 82.58 | 85.47 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.51 | 3.50 | 3.48 | 3.55 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.02 |
| pass 0: turn | 1.07 | 1.07 | 0.96 | 1.16 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 2.57 | 2.54 | 2.51 | 2.57 |
| pass 1: turn | 0.94 | 0.93 | 0.92 | 0.97 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.48 | 2.48 | 2.44 | 2.50 |
| pass 2: turn | 0.90 | 0.89 | 0.87 | 0.94 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.48 | 2.47 | 2.43 | 2.51 |
| pass 3: turn (the server before the next verify) | 1.07 | 0.95 | 0.94 | 0.99 |
| the draft's span (all passes) | 12.50 | 12.33 | 12.19 | 12.50 |
|   the draft's GPU time on its last card | 8.53 | 8.48 | 8.39 | 8.57 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.91 | 2.90 | 2.78 | 3.00 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.76 | 3.22 | 3.17 | 3.46 |

verify_gpu per card, median ms: 10.46, 9.94, 10.09, 10.16, 8.36, 9.77, 8.30, 9.57, 7.32

**hrsr1, d0p2: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 100.05 | 99.83 | 98.46 | 101.33 |
| verify_span | 87.55 | 87.49 | 86.12 | 88.97 |
|   verify_gpu (the nine cards) | 84.04 | 83.98 | 82.58 | 85.47 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.51 | 3.50 | 3.48 | 3.55 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.02 |
| pass 0: turn | 1.07 | 1.07 | 0.96 | 1.16 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 2.57 | 2.54 | 2.51 | 2.57 |
| pass 1: turn | 0.94 | 0.93 | 0.92 | 0.97 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.48 | 2.48 | 2.44 | 2.50 |
| pass 2: turn | 0.90 | 0.89 | 0.87 | 0.94 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.48 | 2.47 | 2.43 | 2.51 |
| pass 3: turn (the server before the next verify) | 1.07 | 0.95 | 0.94 | 0.99 |
| the draft's span (all passes) | 12.50 | 12.33 | 12.19 | 12.50 |
|   the draft's GPU time on its last card | 8.53 | 8.48 | 8.39 | 8.57 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.91 | 2.90 | 2.78 | 3.00 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.76 | 3.22 | 3.17 | 3.46 |

verify_gpu per card, median ms: 10.46, 9.94, 10.09, 10.16, 8.36, 9.77, 8.30, 9.57, 7.32

