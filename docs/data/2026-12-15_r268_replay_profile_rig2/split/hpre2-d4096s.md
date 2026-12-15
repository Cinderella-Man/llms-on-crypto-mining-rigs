hpre2: 998 evaluations in 1 pieces (cut at gaps over 2000 ms): 998 evaluations and 77 main passes
evaluations between main passes, by card: card 8: 304; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d4096s | 77 | 0 | 76 | 4: 76 | 73 |

**hpre2, all requests: 73 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 111.73 | 110.94 | 109.10 | 113.55 |
| verify_span | 95.89 | 95.78 | 94.47 | 97.16 |
|   verify_gpu (the nine cards) | 92.27 | 92.18 | 90.87 | 93.60 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.62 | 3.58 | 3.56 | 3.64 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.01 |
| pass 0: turn | 1.22 | 1.18 | 1.13 | 1.33 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.17 | 2.86 | 2.85 | 2.92 |
| pass 1: turn | 1.03 | 1.01 | 0.96 | 1.09 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 3.09 | 2.85 | 2.81 | 2.89 |
| pass 2: turn | 0.97 | 0.97 | 0.92 | 1.02 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 3.03 | 2.84 | 2.80 | 2.89 |
| pass 3: turn (the server before the next verify) | 2.33 | 2.14 | 0.97 | 3.87 |
| the draft's span (all passes) | 15.83 | 14.98 | 13.55 | 17.87 |
|   the draft's GPU time on its last card | 10.29 | 9.54 | 9.48 | 9.67 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.22 | 3.18 | 3.05 | 3.36 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.31 | 3.04 | 2.98 | 3.21 |

verify_gpu per card, median ms: 11.26, 11.27, 10.77, 11.48, 9.02, 10.47, 9.71, 10.27, 8.03

**hpre2, d4096s: 73 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 111.73 | 110.94 | 109.10 | 113.55 |
| verify_span | 95.89 | 95.78 | 94.47 | 97.16 |
|   verify_gpu (the nine cards) | 92.27 | 92.18 | 90.87 | 93.60 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.62 | 3.58 | 3.56 | 3.64 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.01 |
| pass 0: turn | 1.22 | 1.18 | 1.13 | 1.33 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.17 | 2.86 | 2.85 | 2.92 |
| pass 1: turn | 1.03 | 1.01 | 0.96 | 1.09 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 3.09 | 2.85 | 2.81 | 2.89 |
| pass 2: turn | 0.97 | 0.97 | 0.92 | 1.02 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 3.03 | 2.84 | 2.80 | 2.89 |
| pass 3: turn (the server before the next verify) | 2.33 | 2.14 | 0.97 | 3.87 |
| the draft's span (all passes) | 15.83 | 14.98 | 13.55 | 17.87 |
|   the draft's GPU time on its last card | 10.29 | 9.54 | 9.48 | 9.67 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.22 | 3.18 | 3.05 | 3.36 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.31 | 3.04 | 2.98 | 3.21 |

verify_gpu per card, median ms: 11.26, 11.27, 10.77, 11.48, 9.02, 10.47, 9.71, 10.27, 8.03

