hpre2: 1421 evaluations in 1 pieces (cut at gaps over 2000 ms): 1421 evaluations and 110 main passes
evaluations between main passes, by card: card 8: 430; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d0p1 | 110 | 1 | 108 | 1: 1, 4: 106, 5: 1 | 103 |

**hpre2, all requests: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.57 | 101.45 | 99.09 | 110.97 |
| verify_span | 87.57 | 87.66 | 86.37 | 88.73 |
|   verify_gpu (the nine cards) | 84.03 | 84.09 | 82.88 | 85.23 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.54 | 3.51 | 3.48 | 3.58 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.01 |
| pass 0: turn | 1.08 | 1.08 | 0.99 | 1.18 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.10 | 2.56 | 2.52 | 5.51 |
| pass 1: turn | 0.99 | 0.98 | 0.92 | 1.07 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.91 | 2.49 | 2.45 | 5.39 |
| pass 2: turn | 0.93 | 0.94 | 0.88 | 0.97 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.85 | 2.48 | 2.45 | 3.21 |
| pass 3: turn (the server before the next verify) | 2.14 | 1.95 | 0.96 | 3.62 |
| the draft's span (all passes) | 15.00 | 13.71 | 12.42 | 23.88 |
|   the draft's GPU time on its last card | 9.86 | 8.53 | 8.43 | 14.90 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.01 | 3.01 | 2.89 | 3.16 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.21 | 2.92 | 2.86 | 3.12 |

verify_gpu per card, median ms: 10.53, 9.92, 10.12, 10.19, 8.38, 9.79, 8.30, 9.55, 7.35

**hpre2, d0p1: 103 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.57 | 101.45 | 99.09 | 110.97 |
| verify_span | 87.57 | 87.66 | 86.37 | 88.73 |
|   verify_gpu (the nine cards) | 84.03 | 84.09 | 82.88 | 85.23 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.54 | 3.51 | 3.48 | 3.58 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.99 | 1.01 |
| pass 0: turn | 1.08 | 1.08 | 0.99 | 1.18 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.10 | 2.56 | 2.52 | 5.51 |
| pass 1: turn | 0.99 | 0.98 | 0.92 | 1.07 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.91 | 2.49 | 2.45 | 5.39 |
| pass 2: turn | 0.93 | 0.94 | 0.88 | 0.97 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.85 | 2.48 | 2.45 | 3.21 |
| pass 3: turn (the server before the next verify) | 2.14 | 1.95 | 0.96 | 3.62 |
| the draft's span (all passes) | 15.00 | 13.71 | 12.42 | 23.88 |
|   the draft's GPU time on its last card | 9.86 | 8.53 | 8.43 | 14.90 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.01 | 3.01 | 2.89 | 3.16 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.21 | 2.92 | 2.86 | 3.12 |

verify_gpu per card, median ms: 10.53, 9.92, 10.12, 10.19, 8.38, 9.79, 8.30, 9.55, 7.35

