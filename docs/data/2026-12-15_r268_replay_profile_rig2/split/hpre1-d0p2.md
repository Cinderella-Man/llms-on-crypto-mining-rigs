hpre1: 1398 evaluations in 1 pieces (cut at gaps over 2000 ms): 1398 evaluations and 108 main passes
evaluations between main passes, by card: card 8: 425; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d0p2 | 108 | 0 | 107 | 1: 1, 4: 106 | 103 |

**hpre1, all requests: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 100.00 | 99.74 | 98.44 | 101.30 |
| verify_span | 87.52 | 87.44 | 86.16 | 88.68 |
|   verify_gpu (the nine cards) | 83.99 | 83.89 | 82.67 | 85.21 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.53 | 3.50 | 3.48 | 3.54 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.02 |
| pass 0: turn | 1.06 | 1.06 | 0.95 | 1.16 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 2.57 | 2.55 | 2.51 | 2.57 |
| pass 1: turn | 0.94 | 0.93 | 0.92 | 0.96 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.48 | 2.48 | 2.44 | 2.51 |
| pass 2: turn | 0.89 | 0.88 | 0.87 | 0.91 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.49 | 2.49 | 2.44 | 2.52 |
| pass 3: turn (the server before the next verify) | 1.05 | 0.95 | 0.94 | 0.99 |
| the draft's span (all passes) | 12.49 | 12.33 | 12.20 | 12.51 |
|   the draft's GPU time on its last card | 8.55 | 8.50 | 8.43 | 8.57 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.89 | 2.88 | 2.77 | 3.01 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.50 | 2.95 | 2.86 | 3.19 |

verify_gpu per card, median ms: 10.51, 9.94, 10.06, 10.16, 8.35, 9.80, 8.30, 9.55, 7.33

**hpre1, d0p2: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 100.00 | 99.74 | 98.44 | 101.30 |
| verify_span | 87.52 | 87.44 | 86.16 | 88.68 |
|   verify_gpu (the nine cards) | 83.99 | 83.89 | 82.67 | 85.21 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.53 | 3.50 | 3.48 | 3.54 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.02 |
| pass 0: turn | 1.06 | 1.06 | 0.95 | 1.16 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 2.57 | 2.55 | 2.51 | 2.57 |
| pass 1: turn | 0.94 | 0.93 | 0.92 | 0.96 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.48 | 2.48 | 2.44 | 2.51 |
| pass 2: turn | 0.89 | 0.88 | 0.87 | 0.91 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.49 | 2.49 | 2.44 | 2.52 |
| pass 3: turn (the server before the next verify) | 1.05 | 0.95 | 0.94 | 0.99 |
| the draft's span (all passes) | 12.49 | 12.33 | 12.20 | 12.51 |
|   the draft's GPU time on its last card | 8.55 | 8.50 | 8.43 | 8.57 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.89 | 2.88 | 2.77 | 3.01 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.50 | 2.95 | 2.86 | 3.19 |

verify_gpu per card, median ms: 10.51, 9.94, 10.06, 10.16, 8.35, 9.80, 8.30, 9.55, 7.33

