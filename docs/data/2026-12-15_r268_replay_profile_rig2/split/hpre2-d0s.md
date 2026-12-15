hpre2: 1255 evaluations in 1 pieces (cut at gaps over 2000 ms): 1255 evaluations and 97 main passes
evaluations between main passes, by card: card 8: 381; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d0s | 97 | 0 | 96 | 1: 1, 4: 95 | 91 |

**hpre2, all requests: 91 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.45 | 101.11 | 99.53 | 110.92 |
| verify_span | 87.34 | 87.33 | 86.08 | 88.32 |
|   verify_gpu (the nine cards) | 83.80 | 83.78 | 82.56 | 84.77 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.54 | 3.53 | 3.51 | 3.56 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.10 | 1.09 | 1.00 | 1.22 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.01 | 2.56 | 2.52 | 5.40 |
| pass 1: turn | 0.99 | 0.97 | 0.93 | 1.06 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.86 | 2.50 | 2.45 | 3.11 |
| pass 2: turn | 0.97 | 0.94 | 0.88 | 1.01 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.85 | 2.49 | 2.45 | 3.14 |
| pass 3: turn (the server before the next verify) | 2.32 | 1.91 | 1.01 | 4.15 |
| the draft's span (all passes) | 15.11 | 13.67 | 12.54 | 23.81 |
|   the draft's GPU time on its last card | 9.73 | 8.54 | 8.44 | 12.06 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.06 | 3.04 | 2.89 | 3.18 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.29 | 3.01 | 2.96 | 3.10 |

verify_gpu per card, median ms: 10.53, 9.87, 9.97, 10.11, 8.31, 9.72, 8.28, 9.56, 7.42

**hpre2, d0s: 91 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 102.45 | 101.11 | 99.53 | 110.92 |
| verify_span | 87.34 | 87.33 | 86.08 | 88.32 |
|   verify_gpu (the nine cards) | 83.80 | 83.78 | 82.56 | 84.77 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.54 | 3.53 | 3.51 | 3.56 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.10 | 1.09 | 1.00 | 1.22 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.01 | 2.56 | 2.52 | 5.40 |
| pass 1: turn | 0.99 | 0.97 | 0.93 | 1.06 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.86 | 2.50 | 2.45 | 3.11 |
| pass 2: turn | 0.97 | 0.94 | 0.88 | 1.01 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.85 | 2.49 | 2.45 | 3.14 |
| pass 3: turn (the server before the next verify) | 2.32 | 1.91 | 1.01 | 4.15 |
| the draft's span (all passes) | 15.11 | 13.67 | 12.54 | 23.81 |
|   the draft's GPU time on its last card | 9.73 | 8.54 | 8.44 | 12.06 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.06 | 3.04 | 2.89 | 3.18 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.29 | 3.01 | 2.96 | 3.10 |

verify_gpu per card, median ms: 10.53, 9.87, 9.97, 10.11, 8.31, 9.72, 8.28, 9.56, 7.42

