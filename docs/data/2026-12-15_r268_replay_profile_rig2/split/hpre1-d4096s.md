hpre1: 998 evaluations in 1 pieces (cut at gaps over 2000 ms): 998 evaluations and 77 main passes
evaluations between main passes, by card: card 8: 304; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d4096s | 77 | 0 | 76 | 4: 76 | 73 |

**hpre1, all requests: 73 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 111.17 | 110.13 | 108.41 | 113.26 |
| verify_span | 95.87 | 95.86 | 94.53 | 97.14 |
|   verify_gpu (the nine cards) | 92.29 | 92.27 | 90.96 | 93.56 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.58 | 3.57 | 3.55 | 3.61 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 0.99 | 0.99 | 1.01 |
| pass 0: turn | 1.29 | 1.16 | 1.10 | 1.28 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.16 | 2.87 | 2.85 | 3.11 |
| pass 1: turn | 0.98 | 0.97 | 0.95 | 1.01 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 3.09 | 2.85 | 2.81 | 2.89 |
| pass 2: turn | 0.93 | 0.92 | 0.90 | 0.96 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 3.04 | 2.83 | 2.81 | 2.89 |
| pass 3: turn (the server before the next verify) | 1.80 | 1.02 | 0.96 | 3.62 |
| the draft's span (all passes) | 15.30 | 13.69 | 13.50 | 17.22 |
|   the draft's GPU time on its last card | 10.30 | 9.55 | 9.50 | 9.98 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.20 | 3.06 | 2.98 | 3.30 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.09 | 3.10 | 2.99 | 3.18 |

verify_gpu per card, median ms: 11.27, 11.27, 10.76, 11.47, 9.02, 10.47, 9.66, 10.29, 8.10

**hpre1, d4096s: 73 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 111.17 | 110.13 | 108.41 | 113.26 |
| verify_span | 95.87 | 95.86 | 94.53 | 97.14 |
|   verify_gpu (the nine cards) | 92.29 | 92.27 | 90.96 | 93.56 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.58 | 3.57 | 3.55 | 3.61 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 0.99 | 0.99 | 1.01 |
| pass 0: turn | 1.29 | 1.16 | 1.10 | 1.28 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.16 | 2.87 | 2.85 | 3.11 |
| pass 1: turn | 0.98 | 0.97 | 0.95 | 1.01 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 3.09 | 2.85 | 2.81 | 2.89 |
| pass 2: turn | 0.93 | 0.92 | 0.90 | 0.96 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 3.04 | 2.83 | 2.81 | 2.89 |
| pass 3: turn (the server before the next verify) | 1.80 | 1.02 | 0.96 | 3.62 |
| the draft's span (all passes) | 15.30 | 13.69 | 13.50 | 17.22 |
|   the draft's GPU time on its last card | 10.30 | 9.55 | 9.50 | 9.98 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.20 | 3.06 | 2.98 | 3.30 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.09 | 3.10 | 2.99 | 3.18 |

verify_gpu per card, median ms: 11.27, 11.27, 10.76, 11.47, 9.02, 10.47, 9.66, 10.29, 8.10

