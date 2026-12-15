hpre1: 1421 evaluations in 1 pieces (cut at gaps over 2000 ms): 1421 evaluations and 110 main passes
evaluations between main passes, by card: card 8: 430; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d0p1 | 110 | 1 | 108 | 1: 1, 4: 106, 5: 1 | 103 |

**hpre1, all requests: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.69 | 101.66 | 98.89 | 111.05 |
| verify_span | 87.41 | 87.43 | 86.33 | 88.69 |
|   verify_gpu (the nine cards) | 83.89 | 83.95 | 82.85 | 85.15 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.52 | 3.51 | 3.48 | 3.56 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.02 |
| pass 0: turn | 1.08 | 1.08 | 0.97 | 1.18 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.10 | 2.55 | 2.52 | 5.60 |
| pass 1: turn | 1.00 | 0.98 | 0.92 | 1.07 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.91 | 2.49 | 2.45 | 5.23 |
| pass 2: turn | 0.94 | 0.93 | 0.88 | 0.99 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.85 | 2.48 | 2.44 | 3.20 |
| pass 3: turn (the server before the next verify) | 2.40 | 2.12 | 0.96 | 3.97 |
| the draft's span (all passes) | 15.27 | 14.03 | 12.40 | 23.93 |
|   the draft's GPU time on its last card | 9.86 | 8.52 | 8.44 | 14.83 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.01 | 2.99 | 2.85 | 3.17 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.19 | 2.92 | 2.87 | 3.11 |

verify_gpu per card, median ms: 10.53, 9.91, 10.07, 10.19, 8.34, 9.77, 8.32, 9.57, 7.31

**hpre1, d0p1: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.69 | 101.66 | 98.89 | 111.05 |
| verify_span | 87.41 | 87.43 | 86.33 | 88.69 |
|   verify_gpu (the nine cards) | 83.89 | 83.95 | 82.85 | 85.15 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.52 | 3.51 | 3.48 | 3.56 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.02 |
| pass 0: turn | 1.08 | 1.08 | 0.97 | 1.18 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.10 | 2.55 | 2.52 | 5.60 |
| pass 1: turn | 1.00 | 0.98 | 0.92 | 1.07 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.91 | 2.49 | 2.45 | 5.23 |
| pass 2: turn | 0.94 | 0.93 | 0.88 | 0.99 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.85 | 2.48 | 2.44 | 3.20 |
| pass 3: turn (the server before the next verify) | 2.40 | 2.12 | 0.96 | 3.97 |
| the draft's span (all passes) | 15.27 | 14.03 | 12.40 | 23.93 |
|   the draft's GPU time on its last card | 9.86 | 8.52 | 8.44 | 14.83 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.01 | 2.99 | 2.85 | 3.17 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.19 | 2.92 | 2.87 | 3.11 |

verify_gpu per card, median ms: 10.53, 9.91, 10.07, 10.19, 8.34, 9.77, 8.32, 9.57, 7.31

