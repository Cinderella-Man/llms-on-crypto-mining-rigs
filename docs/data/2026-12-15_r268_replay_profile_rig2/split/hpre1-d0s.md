hpre1: 1255 evaluations in 1 pieces (cut at gaps over 2000 ms): 1255 evaluations and 97 main passes
evaluations between main passes, by card: card 8: 381; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d0s | 97 | 0 | 96 | 1: 1, 4: 95 | 91 |

**hpre1, all requests: 91 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.85 | 101.29 | 99.75 | 110.95 |
| verify_span | 87.45 | 87.44 | 86.22 | 88.43 |
|   verify_gpu (the nine cards) | 83.90 | 83.92 | 82.71 | 84.88 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.54 | 3.53 | 3.51 | 3.59 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.02 |
| pass 0: turn | 1.13 | 1.10 | 1.00 | 1.24 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.01 | 2.56 | 2.52 | 5.47 |
| pass 1: turn | 1.00 | 0.98 | 0.92 | 1.07 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.86 | 2.49 | 2.46 | 3.14 |
| pass 2: turn | 0.94 | 0.94 | 0.88 | 0.99 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.85 | 2.49 | 2.45 | 3.15 |
| pass 3: turn (the server before the next verify) | 2.60 | 1.96 | 1.00 | 4.49 |
| the draft's span (all passes) | 15.41 | 13.98 | 12.53 | 23.18 |
|   the draft's GPU time on its last card | 9.73 | 8.54 | 8.44 | 12.09 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.07 | 3.02 | 2.88 | 3.25 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.32 | 3.00 | 2.96 | 3.20 |

verify_gpu per card, median ms: 10.60, 9.93, 9.98, 10.10, 8.31, 9.74, 8.27, 9.55, 7.43

**hpre1, d0s: 91 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.85 | 101.29 | 99.75 | 110.95 |
| verify_span | 87.45 | 87.44 | 86.22 | 88.43 |
|   verify_gpu (the nine cards) | 83.90 | 83.92 | 82.71 | 84.88 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.54 | 3.53 | 3.51 | 3.59 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.02 |
| pass 0: turn | 1.13 | 1.10 | 1.00 | 1.24 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.01 | 2.56 | 2.52 | 5.47 |
| pass 1: turn | 1.00 | 0.98 | 0.92 | 1.07 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.86 | 2.49 | 2.46 | 3.14 |
| pass 2: turn | 0.94 | 0.94 | 0.88 | 0.99 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.85 | 2.49 | 2.45 | 3.15 |
| pass 3: turn (the server before the next verify) | 2.60 | 1.96 | 1.00 | 4.49 |
| the draft's span (all passes) | 15.41 | 13.98 | 12.53 | 23.18 |
|   the draft's GPU time on its last card | 9.73 | 8.54 | 8.44 | 12.09 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.07 | 3.02 | 2.88 | 3.25 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.32 | 3.00 | 2.96 | 3.20 |

verify_gpu per card, median ms: 10.60, 9.93, 9.98, 10.10, 8.31, 9.74, 8.27, 9.55, 7.43

