hrsr2: 1421 evaluations in 1 pieces (cut at gaps over 2000 ms): 1421 evaluations and 110 main passes
evaluations between main passes, by card: card 8: 430; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d0p1 | 110 | 1 | 108 | 1: 1, 4: 106, 5: 1 | 103 |

**hrsr2, all requests: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 101.91 | 100.51 | 98.90 | 110.38 |
| verify_span | 87.60 | 87.67 | 86.25 | 88.99 |
|   verify_gpu (the nine cards) | 84.08 | 84.17 | 82.74 | 85.40 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.52 | 3.51 | 3.48 | 3.57 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.06 | 1.06 | 0.96 | 1.15 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.08 | 2.54 | 2.50 | 5.63 |
| pass 1: turn | 0.95 | 0.93 | 0.91 | 1.00 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.90 | 2.47 | 2.44 | 5.41 |
| pass 2: turn | 0.95 | 0.90 | 0.88 | 0.98 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.84 | 2.48 | 2.44 | 3.14 |
| pass 3: turn (the server before the next verify) | 1.52 | 1.15 | 0.98 | 2.25 |
| the draft's span (all passes) | 14.30 | 12.54 | 12.31 | 23.63 |
|   the draft's GPU time on its last card | 9.82 | 8.49 | 8.38 | 14.78 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.97 | 2.90 | 2.80 | 3.06 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.57 | 3.22 | 3.14 | 3.56 |

verify_gpu per card, median ms: 10.57, 9.93, 10.10, 10.20, 8.38, 9.77, 8.29, 9.56, 7.33

**hrsr2, d0p1: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 101.91 | 100.51 | 98.90 | 110.38 |
| verify_span | 87.60 | 87.67 | 86.25 | 88.99 |
|   verify_gpu (the nine cards) | 84.08 | 84.17 | 82.74 | 85.40 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.52 | 3.51 | 3.48 | 3.57 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.06 | 1.06 | 0.96 | 1.15 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.08 | 2.54 | 2.50 | 5.63 |
| pass 1: turn | 0.95 | 0.93 | 0.91 | 1.00 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.90 | 2.47 | 2.44 | 5.41 |
| pass 2: turn | 0.95 | 0.90 | 0.88 | 0.98 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.84 | 2.48 | 2.44 | 3.14 |
| pass 3: turn (the server before the next verify) | 1.52 | 1.15 | 0.98 | 2.25 |
| the draft's span (all passes) | 14.30 | 12.54 | 12.31 | 23.63 |
|   the draft's GPU time on its last card | 9.82 | 8.49 | 8.38 | 14.78 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.97 | 2.90 | 2.80 | 3.06 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.57 | 3.22 | 3.14 | 3.56 |

verify_gpu per card, median ms: 10.57, 9.93, 10.10, 10.20, 8.38, 9.77, 8.29, 9.56, 7.33

