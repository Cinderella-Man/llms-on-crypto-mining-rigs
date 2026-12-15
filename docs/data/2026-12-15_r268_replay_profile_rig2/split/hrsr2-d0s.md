hrsr2: 1255 evaluations in 1 pieces (cut at gaps over 2000 ms): 1255 evaluations and 97 main passes
evaluations between main passes, by card: card 8: 381; the draft's last card: 8

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps |
|---|---:|---:|---:|---|---:|
| d0s | 97 | 0 | 96 | 1: 1, 4: 95 | 91 |

**hrsr2, all requests: 91 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 101.77 | 100.38 | 99.11 | 107.11 |
| verify_span | 87.53 | 87.51 | 86.49 | 88.68 |
|   verify_gpu (the nine cards) | 84.00 | 83.88 | 82.94 | 85.10 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.54 | 3.53 | 3.51 | 3.56 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.08 | 1.08 | 0.97 | 1.21 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.00 | 2.55 | 2.51 | 5.45 |
| pass 1: turn | 0.95 | 0.93 | 0.92 | 0.98 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.85 | 2.48 | 2.44 | 3.14 |
| pass 2: turn | 0.92 | 0.89 | 0.88 | 0.97 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.84 | 2.48 | 2.44 | 3.17 |
| pass 3: turn (the server before the next verify) | 1.58 | 1.14 | 1.00 | 2.95 |
| the draft's span (all passes) | 14.24 | 12.57 | 12.35 | 16.85 |
|   the draft's GPU time on its last card | 9.70 | 8.50 | 8.41 | 12.04 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.96 | 2.93 | 2.79 | 3.10 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.65 | 3.30 | 3.26 | 3.49 |

verify_gpu per card, median ms: 10.58, 9.92, 9.99, 10.11, 8.32, 9.76, 8.29, 9.60, 7.37

**hrsr2, d0s: 91 typical steps, 4 draft passes a step, 4 draft evaluations**

| part | mean, ms | median | p10 | p90 |
|---|---:|---:|---:|---:|
| step | 101.77 | 100.38 | 99.11 | 107.11 |
| verify_span | 87.53 | 87.51 | 86.49 | 88.68 |
|   verify_gpu (the nine cards) | 84.00 | 83.88 | 82.94 | 85.10 |
|   verify_rest (crossings, rows back, acceptance, server) | 3.54 | 3.53 | 3.51 | 3.56 |
| pass 0 (catch-up): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 0: gpu | 1.00 | 1.00 | 0.98 | 1.02 |
| pass 0: turn | 1.08 | 1.08 | 0.97 | 1.21 |
| pass 1 (draft 1): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 1: gpu | 3.00 | 2.55 | 2.51 | 5.45 |
| pass 1: turn | 0.95 | 0.93 | 0.92 | 0.98 |
| pass 2 (draft 2): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 2: gpu | 2.85 | 2.48 | 2.44 | 3.14 |
| pass 2: turn | 0.92 | 0.89 | 0.88 | 0.97 |
| pass 3 (draft 3): lead | 0.00 | 0.00 | 0.00 | 0.00 |
| pass 3: gpu | 2.84 | 2.48 | 2.44 | 3.17 |
| pass 3: turn (the server before the next verify) | 1.58 | 1.14 | 1.00 | 2.95 |
| the draft's span (all passes) | 14.24 | 12.57 | 12.35 | 16.85 |
|   the draft's GPU time on its last card | 9.70 | 8.50 | 8.41 | 12.04 |
|   the leads (crossings) | 0.00 | 0.00 | 0.00 | 0.00 |
|   the turns of the passes before the last | 2.96 | 2.93 | 2.79 | 3.10 |
|   the draft's GPU time on the embedding card | 0.00 | 0.00 | 0.00 | 0.00 |
| the host's launch of the main pass (inside verify_span) | 3.65 | 3.30 | 3.26 | 3.49 |

verify_gpu per card, median ms: 10.58, 9.92, 9.99, 10.11, 8.32, 9.76, 8.29, 9.60, 7.37

