hrsr1: 998 evaluations in 1 pieces (cut at gaps over 2000 ms): 998 evaluations and 77 main passes
evaluations between main passes, by card: card 8: 304; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d4096s | 77 | 0 | 76 | 4: 76 | 73 |

**hrsr1, all requests: 73 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 111.77 | 111.08 | 109.24 | 114.31 |
| verify_span | 96.11 | 96.15 | 94.50 | 97.55 |
|   verify_gpu (the nine cards) | 92.52 | 92.59 | 90.86 | 93.97 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.59 | 3.58 | 3.55 | 3.63 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 0.99 | 0.98 | 1.02 |
| pass 0: turn | 1.19 | 1.18 | 1.13 | 1.29 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.16 | 2.86 | 2.85 | 2.92 |
| pass 1: turn | 1.01 | 1.00 | 0.96 | 1.06 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 3.08 | 2.84 | 2.83 | 2.90 |
| pass 2: turn | 0.96 | 0.97 | 0.91 | 1.01 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 3.05 | 2.84 | 2.82 | 2.91 |
| pass 3: turn (the server before the next verify) | 2.22 | 2.05 | 0.96 | 3.87 |
| the draft's span (all passes) | 15.67 | 14.81 | 13.56 | 18.29 |
|   the draft's GPU time on its last card | 10.29 | 9.55 | 9.50 | 9.66 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.16 | 3.15 | 3.04 | 3.30 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.36 | 3.35 | 3.27 | 3.45 |

verify_gpu per card, median ms: 11.22, 11.31, 10.80, 11.53, 9.07, 10.51, 9.66, 10.34, 8.10

**hrsr1, d4096s: 73 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 111.77 | 111.08 | 109.24 | 114.31 |
| verify_span | 96.11 | 96.15 | 94.50 | 97.55 |
|   verify_gpu (the nine cards) | 92.52 | 92.59 | 90.86 | 93.97 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.59 | 3.58 | 3.55 | 3.63 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 0.99 | 0.98 | 1.02 |
| pass 0: turn | 1.19 | 1.18 | 1.13 | 1.29 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.16 | 2.86 | 2.85 | 2.92 |
| pass 1: turn | 1.01 | 1.00 | 0.96 | 1.06 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 3.08 | 2.84 | 2.83 | 2.90 |
| pass 2: turn | 0.96 | 0.97 | 0.91 | 1.01 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 3.05 | 2.84 | 2.82 | 2.91 |
| pass 3: turn (the server before the next verify) | 2.22 | 2.05 | 0.96 | 3.87 |
| the draft's span (all passes) | 15.67 | 14.81 | 13.56 | 18.29 |
|   the draft's GPU time on its last card | 10.29 | 9.55 | 9.50 | 9.66 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 3.16 | 3.15 | 3.04 | 3.30 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.36 | 3.35 | 3.27 | 3.45 |

verify_gpu per card, median ms: 11.22, 11.31, 10.80, 11.53, 9.07, 10.51, 9.66, 10.34, 8.10

