hrsr1: 1255 evaluations in 1 pieces (cut at gaps over 2000 ms): 1255 evaluations and 97 main passes
evaluations between main passes, by card: card 8: 381; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d0s | 97 | 0 | 96 | 1: 1, 4: 95 | 91 |

**hrsr1, all requests: 91 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.71 | 101.32 | 99.74 | 109.47 |
| verify_span | 87.57 | 87.45 | 86.43 | 88.66 |
|   verify_gpu (the nine cards) | 84.03 | 83.89 | 82.88 | 85.10 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.54 | 3.52 | 3.50 | 3.58 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.02 |
| pass 0: turn | 1.12 | 1.08 | 0.99 | 1.20 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.01 | 2.55 | 2.51 | 5.57 |
| pass 1: turn | 0.98 | 0.97 | 0.92 | 1.05 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.86 | 2.49 | 2.44 | 3.12 |
| pass 2: turn | 0.94 | 0.94 | 0.89 | 0.98 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.84 | 2.48 | 2.44 | 3.13 |
| pass 3: turn (the server before the next verify) | 2.39 | 1.99 | 0.99 | 4.19 |
| the draft's span (all passes) | 15.15 | 13.74 | 12.53 | 23.20 |
|   the draft's GPU time on its last card | 9.71 | 8.53 | 8.43 | 12.15 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.04 | 2.99 | 2.87 | 3.17 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.62 | 3.30 | 3.27 | 3.39 |

verify_gpu per card, median ms: 10.55, 9.94, 10.00, 10.12, 8.32, 9.76, 8.27, 9.60, 7.41

**hrsr1, d0s: 91 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.71 | 101.32 | 99.74 | 109.47 |
| verify_span | 87.57 | 87.45 | 86.43 | 88.66 |
|   verify_gpu (the nine cards) | 84.03 | 83.89 | 82.88 | 85.10 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.54 | 3.52 | 3.50 | 3.58 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.02 |
| pass 0: turn | 1.12 | 1.08 | 0.99 | 1.20 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.01 | 2.55 | 2.51 | 5.57 |
| pass 1: turn | 0.98 | 0.97 | 0.92 | 1.05 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.86 | 2.49 | 2.44 | 3.12 |
| pass 2: turn | 0.94 | 0.94 | 0.89 | 0.98 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.84 | 2.48 | 2.44 | 3.13 |
| pass 3: turn (the server before the next verify) | 2.39 | 1.99 | 0.99 | 4.19 |
| the draft's span (all passes) | 15.15 | 13.74 | 12.53 | 23.20 |
|   the draft's GPU time on its last card | 9.71 | 8.53 | 8.43 | 12.15 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.04 | 2.99 | 2.87 | 3.17 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.62 | 3.30 | 3.27 | 3.39 |

verify_gpu per card, median ms: 10.55, 9.94, 10.00, 10.12, 8.32, 9.76, 8.27, 9.60, 7.41

