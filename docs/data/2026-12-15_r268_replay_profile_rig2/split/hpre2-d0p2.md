hpre2: 1398 evaluations in 1 pieces (cut at gaps over 2000 ms): 1398 evaluations and 108 main passes
evaluations between main passes, by card: card 8: 425; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d0p2 | 108 | 0 | 107 | 1: 1, 4: 106 | 103 |

**hpre2, all requests: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 100.06 | 99.84 | 98.57 | 101.48 |
| verify_span | 87.51 | 87.48 | 86.34 | 88.72 |
|   verify_gpu (the nine cards) | 84.00 | 83.99 | 82.83 | 85.23 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.51 | 3.50 | 3.48 | 3.53 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.10 | 1.08 | 0.97 | 1.20 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 2.58 | 2.55 | 2.52 | 2.57 |
| pass 1: turn | 0.94 | 0.93 | 0.92 | 0.95 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.49 | 2.48 | 2.45 | 2.51 |
| pass 2: turn | 0.89 | 0.88 | 0.87 | 0.91 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.49 | 2.48 | 2.44 | 2.51 |
| pass 3: turn (the server before the next verify) | 1.07 | 0.96 | 0.94 | 1.00 |
| the draft's span (all passes) | 12.55 | 12.36 | 12.25 | 12.55 |
|   the draft's GPU time on its last card | 8.56 | 8.51 | 8.43 | 8.58 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.93 | 2.90 | 2.77 | 3.03 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.38 | 2.92 | 2.85 | 3.15 |

verify_gpu per card, median ms: 10.55, 9.90, 10.08, 10.17, 8.35, 9.78, 8.29, 9.55, 7.36

**hpre2, d0p2: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 100.06 | 99.84 | 98.57 | 101.48 |
| verify_span | 87.51 | 87.48 | 86.34 | 88.72 |
|   verify_gpu (the nine cards) | 84.00 | 83.99 | 82.83 | 85.23 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.51 | 3.50 | 3.48 | 3.53 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.10 | 1.08 | 0.97 | 1.20 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 2.58 | 2.55 | 2.52 | 2.57 |
| pass 1: turn | 0.94 | 0.93 | 0.92 | 0.95 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.49 | 2.48 | 2.45 | 2.51 |
| pass 2: turn | 0.89 | 0.88 | 0.87 | 0.91 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.49 | 2.48 | 2.44 | 2.51 |
| pass 3: turn (the server before the next verify) | 1.07 | 0.96 | 0.94 | 1.00 |
| the draft's span (all passes) | 12.55 | 12.36 | 12.25 | 12.55 |
|   the draft's GPU time on its last card | 8.56 | 8.51 | 8.43 | 8.58 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.93 | 2.90 | 2.77 | 3.03 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.38 | 2.92 | 2.85 | 3.15 |

verify_gpu per card, median ms: 10.55, 9.90, 10.08, 10.17, 8.35, 9.78, 8.29, 9.55, 7.36

