hrsr1: 1421 evaluations in 1 pieces (cut at gaps over 2000 ms): 1421 evaluations and 110 main passes
evaluations between main passes, by card: card 8: 430; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d0p1 | 110 | 1 | 108 | 1: 1, 4: 106, 5: 1 | 103 |

**hrsr1, all requests: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.29 | 100.53 | 98.89 | 111.25 |
| verify_span | 87.54 | 87.58 | 86.26 | 88.91 |
|   verify_gpu (the nine cards) | 84.02 | 84.08 | 82.75 | 85.39 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.52 | 3.50 | 3.47 | 3.56 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.07 | 1.07 | 0.98 | 1.18 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.09 | 2.54 | 2.51 | 5.59 |
| pass 1: turn | 0.96 | 0.93 | 0.91 | 1.02 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.90 | 2.48 | 2.44 | 5.40 |
| pass 2: turn | 0.91 | 0.89 | 0.87 | 0.97 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.84 | 2.48 | 2.43 | 3.15 |
| pass 3: turn (the server before the next verify) | 1.99 | 1.17 | 0.99 | 3.99 |
| the draft's span (all passes) | 14.75 | 12.55 | 12.31 | 23.63 |
|   the draft's GPU time on its last card | 9.84 | 8.50 | 8.40 | 15.06 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.93 | 2.92 | 2.78 | 3.11 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.60 | 3.25 | 3.16 | 3.50 |

verify_gpu per card, median ms: 10.51, 9.92, 10.09, 10.18, 8.36, 9.76, 8.31, 9.59, 7.35

**hrsr1, d0p1: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.29 | 100.53 | 98.89 | 111.25 |
| verify_span | 87.54 | 87.58 | 86.26 | 88.91 |
|   verify_gpu (the nine cards) | 84.02 | 84.08 | 82.75 | 85.39 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.52 | 3.50 | 3.47 | 3.56 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.07 | 1.07 | 0.98 | 1.18 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.09 | 2.54 | 2.51 | 5.59 |
| pass 1: turn | 0.96 | 0.93 | 0.91 | 1.02 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.90 | 2.48 | 2.44 | 5.40 |
| pass 2: turn | 0.91 | 0.89 | 0.87 | 0.97 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.84 | 2.48 | 2.43 | 3.15 |
| pass 3: turn (the server before the next verify) | 1.99 | 1.17 | 0.99 | 3.99 |
| the draft's span (all passes) | 14.75 | 12.55 | 12.31 | 23.63 |
|   the draft's GPU time on its last card | 9.84 | 8.50 | 8.40 | 15.06 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.93 | 2.92 | 2.78 | 3.11 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.60 | 3.25 | 3.16 | 3.50 |

verify_gpu per card, median ms: 10.51, 9.92, 10.09, 10.18, 8.36, 9.76, 8.31, 9.59, 7.35

