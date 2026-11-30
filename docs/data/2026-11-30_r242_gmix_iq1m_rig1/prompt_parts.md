# Prompt reads by part, product and weight type: `pmix` against `gmix`

Kept requests: prime. The pieces of each profiler file, matched to the load's requests (main evaluations on card 0 per piece):

- group `pmix` (gp-pg.csv): 14 pieces, 12 requests; warmup d0: 14; decode d0 p1: 90; decode d0 p2: 88; sample d0 ps: 85; prime d8192: 17; decode d8192 p1: 88; decode d8192 p2: 84; sample d8192 ps: 88; prime d9216: 4; decode d9216 p1: 87; decode d9216 p2: 86; sample d9216 ps: 84
- group `gmix` (gp-gg.csv): 14 pieces, 12 requests; warmup d0: 16; decode d0 p1: 99; decode d0 p2: 96; sample d0 ps: 99; prime d8192: 17; decode d8192 p1: 95; decode d8192 p2: 94; sample d8192 ps: 84; prime d9216: 4; decode d9216 p1: 77; decode d9216 p2: 76; sample d9216 ps: 92
- host `pmix` (hp-ph.csv): 14 pieces, 12 requests; warmup d0: 14; decode d0 p1: 90; decode d0 p2: 88; sample d0 ps: 85; prime d8192: 17; decode d8192 p1: 88; decode d8192 p2: 84; sample d8192 ps: 88; prime d9216: 4; decode d9216 p1: 87; decode d9216 p2: 86; sample d9216 ps: 84
- host `gmix` (hp-gh.csv): 14 pieces, 12 requests; warmup d0: 16; decode d0 p1: 99; decode d0 p2: 96; sample d0 ps: 99; prime d8192: 17; decode d8192 p1: 95; decode d8192 p2: 94; sample d8192 ps: 84; prime d9216: 4; decode d9216 p1: 77; decode d9216 p2: 76; sample d9216 ps: 92

## Request prime d8192

| File | load | prompt tokens read | prompt ms | tok/s |
|---|---|---:|---:|---:|
| `pmix` | plain (pu1) | 8,128 | 37,372.9 | 217.5 |
| `gmix` | plain (gu1) | 8,128 | 37,104.4 | 219.1 |
| `pmix` | group (pg) | 8,128 | 101,028.4 | 80.5 |
| `gmix` | group (gg) | 8,128 | 101,778.9 | 79.9 |
| `pmix` | host (ph) | 8,128 | 57,239.8 | 142.0 |
| `gmix` | host (gh) | 8,128 | 59,987.7 | 135.5 |

### Group profile: GPU time by part (ms for the request, all cards)

Main evaluations on card 0: `pmix` 17, `gmix` 17.

| Part | `pmix` | `gmix` | difference | share of the difference |
|---|---:|---:|---:|---:|
| routed experts | 39,808.7 | 40,982.0 | +1,173.3 | 66.5 % |
| shared expert | 1,325.7 | 1,337.1 | +11.3 | 0.6 % |
| hyper-connections (BF16) | 11,282.3 | 11,271.7 | -10.6 | -0.6 % |
| router | 709.4 | 710.4 | +1.0 | 0.1 % |
| attention and recurrent projections | 12,057.1 | 12,747.1 | +690.0 | 39.1 % |
| Gated DeltaNet state and conv | 4,794.4 | 4,794.3 | -0.1 | -0.0 % |
| attention (FLASH_ATTN_EXT) | 12,892.6 | 12,758.1 | -134.5 | -7.6 % |
| output layer | 2.9 | 2.9 | +0.0 | 0.0 % |
| other ops without weights | 3,955.4 | 3,985.7 | +30.2 | 1.7 % |
| other weights | 401.0 | 403.4 | +2.4 | 0.1 % |
| MTP draft (its catch-up over the prompt) | 1,223.5 | 1,223.6 | +0.1 | 0.0 % |
| **all** | **88,453.0** | **90,216.2** | **+1,763.2** | 100 % |

### Group profile: GPU time by card (ms; main model's evaluations + the draft's)

| Card | `pmix` main | `pmix` draft | `gmix` main | `gmix` draft | difference |
|---:|---:|---:|---:|---:|---:|
| 0 | 11,032.6 (17) | 0.0 (0) | 11,622.2 (17) | 0.0 (0) | +589.7 |
| 1 | 11,595.7 (17) | 0.0 (0) | 11,928.8 (17) | 0.0 (0) | +333.1 |
| 2 | 10,124.2 (17) | 0.0 (0) | 10,633.2 (17) | 0.0 (0) | +509.0 |
| 3 | 11,298.3 (17) | 0.0 (0) | 11,441.4 (17) | 0.0 (0) | +143.1 |
| 4 | 8,744.3 (17) | 0.0 (0) | 8,930.1 (17) | 0.0 (0) | +185.8 |
| 5 | 10,144.0 (17) | 0.0 (0) | 10,251.7 (17) | 0.0 (0) | +107.7 |
| 6 | 9,736.2 (17) | 0.0 (0) | 9,672.2 (17) | 0.0 (0) | -64.0 |
| 7 | 10,386.1 (17) | 0.0 (0) | 10,310.7 (17) | 0.0 (0) | -75.4 |
| 8 | 4,168.1 (17) | 1,223.5 (17) | 4,202.3 (17) | 1,223.6 (17) | +34.3 |

(evaluations in parentheses)

### Routed experts by projection and weight type (plain launch groups: one layer, one micro-batch)

| Projection | type | file | launches | ms | ms a launch | x Q2_0 (same file) | excess over Q2_0, ms |
|---|---|---|---:|---:|---:|---:|---:|
| gate | q2_0 | `pmix` | 768 | 12,289.3 | 16.002 | 1.00 | +0.0 |
| up | q2_0 | `pmix` | 768 | 12,271.6 | 15.979 | 1.00 | +0.0 |
| down | q2_0 | `pmix` | 816 | 15,232.3 | 18.667 | 1.00 | +0.0 |
| gate | iq1_m | `gmix` | 32 | 561.3 | 17.540 | 1.11 | +53.8 |
| gate | iq2_s | `gmix` | 112 | 1,873.7 | 16.729 | 1.05 | +97.5 |
| gate | iq2_xs | `gmix` | 64 | 1,214.9 | 18.983 | 1.20 | +199.9 |
| gate | iq2_xxs | `gmix` | 176 | 2,935.8 | 16.681 | 1.05 | +144.6 |
| gate | q2_0 | `gmix` | 384 | 6,089.9 | 15.859 | 1.00 | +0.0 |
| up | iq1_m | `gmix` | 32 | 562.2 | 17.569 | 1.11 | +55.0 |
| up | iq2_s | `gmix` | 112 | 1,876.0 | 16.750 | 1.06 | +100.9 |
| up | iq2_xs | `gmix` | 64 | 1,213.6 | 18.963 | 1.20 | +199.3 |
| up | iq2_xxs | `gmix` | 176 | 2,925.0 | 16.619 | 1.05 | +135.6 |
| up | q2_0 | `gmix` | 384 | 6,086.0 | 15.849 | 1.00 | +0.0 |
| down | q2_0 | `gmix` | 816 | 15,292.2 | 18.740 | 1.00 | +0.0 |

### Products by difference (the label without types and shapes, all cards)

| Product | `pmix` types | `gmix` types | `pmix` launches | `gmix` launches | `pmix` ms | `gmix` ms | difference |
|---|---|---|---:|---:|---:|---:|---:|
| `MUL_MAT_ID ffn_up_exps` | q2_0 | iq1_m, iq2_s, iq2_xs, iq2_xxs, q2_0 | 768 | 768 | 12,271.6 | 12,662.8 | +391.2 |
| `MUL_MAT_ID ffn_gate_exps` | q2_0 | iq1_m, iq2_s, iq2_xs, iq2_xxs, q2_0 | 768 | 768 | 12,289.3 | 12,675.6 | +386.4 |
| `MUL_MAT attn_qkv` | iq4_xs, q2_0, q4_K | iq4_xs, q4_K, q5_K, q6_K | 612 | 612 | 3,938.6 | 4,316.8 | +378.1 |
| `MUL_MAT_ID+MUL_MAT_ID+SWIGLU ffn_gate_exps ffn_up_exps` | q2_0 | iq1_m, iq2_s, iq2_xs, iq2_xxs, q2_0 | 42 | 48 | 13.7 | 351.4 | +337.7 |
| `MUL_MAT ssm_out` | iq4_xs, q4_K, q5_K, q6_K | iq4_xs, q4_K, q5_K, q6_K | 612 | 612 | 2,742.1 | 2,867.3 | +125.2 |
| `MUL_MAT attn_q` | iq4_xs, q2_0 | iq4_xs, q2_0, q4_K | 204 | 204 | 1,521.4 | 1,616.5 | +95.2 |
| `MUL_MAT attn_gate` | iq4_xs, q2_0, q4_K | iq4_xs, q4_K, q6_K | 612 | 612 | 2,366.7 | 2,440.5 | +73.9 |
| `FLASH_ATTN_EXT node_549` | - | - | 17 | 17 | 1,113.5 | 1,046.1 | -67.4 |
| `MUL_MAT_ID ffn_down_exps` | q2_0 | q2_0 | 816 | 816 | 15,232.3 | 15,292.2 | +59.9 |
| `FLASH_ATTN_EXT node_2639` | - | - | 17 | 17 | 1,111.4 | 1,080.8 | -30.6 |
| `MUL_MAT ffn_gate_inp_shexp` | f32 | f32 | 816 | 816 | 60.3 | 32.8 | -27.5 |
| `MUL_MAT ffn_gate_shexp` | iq4_xs, q2_0, q4_K, q5_K, q6_K | iq3_s, iq4_xs, q2_0, q4_K, q5_K, q6_K | 770 | 773 | 417.5 | 440.2 | +22.7 |
| `FLASH_ATTN_EXT node_4729` | - | - | 17 | 17 | 1,068.0 | 1,045.3 | -22.7 |
| `MUL_MAT ffn_up_shexp` | iq4_xs, q2_0, q4_K, q5_K, q6_K | iq3_s, iq4_xs, q2_0, q4_K, q5_K, q6_K | 770 | 773 | 411.8 | 431.4 | +19.7 |
| `MUL_MAT hc_attn_up` | bf16 | bf16 | 816 | 816 | 1,527.0 | 1,510.2 | -16.8 |
| `MUL_MAT attn_output` | q4_K, q5_K, q6_K | q4_K, q5_K, q6_K | 204 | 204 | 1,104.0 | 1,117.2 | +13.1 |
| `FLASH_ATTN_EXT node_1583` | - | - | 17 | 17 | 1,066.7 | 1,077.1 | +10.4 |
| the other 723 products (each under 10.0 ms apart) | | | | | 28,973.6 | 28,988.3 | +14.7 |
| **the main model's evaluations** | | | | | **87,229.4** | **88,992.6** | **+1,763.1** |

### Pricing (est.)

- Plain prompt time: `pmix` 37,372.9 ms, `gmix` 37,104.4 ms, gap -268.5 ms (-0.7 %).
- f = 37,372.9 / 88,453.0 = 0.4225 (`pmix`'s plain time over its summed GPU time).
- `gmix` at f: 38,117.8 ms; its GPU-time difference priced at f: +745.0 ms; the rest of its plain time, the pipeline loss: -1,013.5 ms.
- routed gate/up in iq2_xs: +399.2 ms GPU over Q2_0's rate, est. +168.7 ms of plain time.
- routed gate/up in iq2_xxs: +280.2 ms GPU over Q2_0's rate, est. +118.4 ms of plain time.
- routed gate/up in iq2_s: +198.3 ms GPU over Q2_0's rate, est. +83.8 ms of plain time.
- routed gate/up in iq1_m: +108.8 ms GPU over Q2_0's rate, est. +46.0 ms of plain time.

### Host profile: per card, the host time inside its evaluations and their GPU time (ms)

| Card | `pmix` evals | `pmix` host | `pmix` GPU | `gmix` evals | `gmix` host | `gmix` GPU | host difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 17 | 420.2 | 11,122.2 | 17 | 434.4 | 11,543.6 | +14.2 |
| 1 | 17 | 1,108.6 | 11,696.3 | 17 | 1,163.1 | 12,216.5 | +54.5 |
| 2 | 17 | 1,459.9 | 10,125.4 | 17 | 1,530.0 | 10,737.5 | +70.1 |
| 3 | 17 | 1,389.0 | 11,390.4 | 17 | 1,441.0 | 11,622.5 | +51.9 |
| 4 | 17 | 1,444.7 | 8,728.8 | 17 | 1,477.4 | 9,115.0 | +32.7 |
| 5 | 17 | 1,189.2 | 10,230.8 | 17 | 1,250.6 | 10,364.0 | +61.4 |
| 6 | 17 | 1,405.3 | 9,803.2 | 17 | 1,418.0 | 9,846.6 | +12.7 |
| 7 | 17 | 1,263.4 | 10,368.5 | 17 | 1,261.4 | 10,443.7 | -1.9 |
| 8 | 34 | 713.5 | 5,423.5 | 34 | 718.5 | 5,364.1 | +5.0 |
| all | | 10,393.9 | 88,889.2 | | 10,694.5 | 91,253.4 | +300.6 |

The piece's span: `pmix` 56,778.8 ms, `gmix` 59,489.7 ms.

## Request prime d9216

| File | load | prompt tokens read | prompt ms | tok/s |
|---|---|---:|---:|---:|
| `pmix` | plain (pu1) | 1,540 | 8,903.8 | 173.0 |
| `gmix` | plain (gu1) | 1,540 | 9,146.6 | 168.4 |
| `pmix` | group (pg) | 1,540 | 21,971.7 | 70.1 |
| `gmix` | group (gg) | 1,540 | 22,163.1 | 69.5 |
| `pmix` | host (ph) | 1,540 | 15,194.4 | 101.4 |
| `gmix` | host (gh) | 1,540 | 14,403.5 | 106.9 |

### Group profile: GPU time by part (ms for the request, all cards)

Main evaluations on card 0: `pmix` 4, `gmix` 4.

| Part | `pmix` | `gmix` | difference | share of the difference |
|---|---:|---:|---:|---:|
| routed experts | 7,577.9 | 7,859.0 | +281.1 | 49.3 % |
| shared expert | 243.4 | 255.7 | +12.3 | 2.2 % |
| hyper-connections (BF16) | 2,110.8 | 2,146.3 | +35.5 | 6.2 % |
| router | 133.0 | 134.7 | +1.8 | 0.3 % |
| attention and recurrent projections | 2,271.3 | 2,454.8 | +183.5 | 32.2 % |
| Gated DeltaNet state and conv | 906.9 | 921.9 | +15.0 | 2.6 % |
| attention (FLASH_ATTN_EXT) | 4,733.5 | 4,757.8 | +24.3 | 4.3 % |
| output layer | 2.9 | 2.8 | -0.0 | -0.0 % |
| other ops without weights | 792.0 | 806.2 | +14.3 | 2.5 % |
| other weights | 75.2 | 78.7 | +3.6 | 0.6 % |
| MTP draft (its catch-up over the prompt) | 232.0 | 230.8 | -1.2 | -0.2 % |
| **all** | **19,078.8** | **19,648.9** | **+570.1** | 100 % |

### Group profile: GPU time by card (ms; main model's evaluations + the draft's)

| Card | `pmix` main | `pmix` draft | `gmix` main | `gmix` draft | difference |
|---:|---:|---:|---:|---:|---:|
| 0 | 2,255.8 (4) | 0.0 (0) | 2,394.5 (4) | 0.0 (0) | +138.7 |
| 1 | 2,581.2 (4) | 0.0 (0) | 2,721.4 (4) | 0.0 (0) | +140.2 |
| 2 | 2,112.6 (4) | 0.0 (0) | 2,286.8 (4) | 0.0 (0) | +174.2 |
| 3 | 2,478.0 (4) | 0.0 (0) | 2,620.6 (4) | 0.0 (0) | +142.6 |
| 4 | 1,826.4 (4) | 0.0 (0) | 1,887.0 (4) | 0.0 (0) | +60.6 |
| 5 | 2,097.6 (4) | 0.0 (0) | 2,141.8 (4) | 0.0 (0) | +44.3 |
| 6 | 2,280.7 (4) | 0.0 (0) | 2,189.5 (4) | 0.0 (0) | -91.2 |
| 7 | 2,200.2 (4) | 0.0 (0) | 2,165.7 (4) | 0.0 (0) | -34.5 |
| 8 | 1,014.2 (4) | 232.0 (4) | 1,010.7 (4) | 230.8 (4) | -4.7 |

(evaluations in parentheses)

### Routed experts by projection and weight type (plain launch groups: one layer, one micro-batch)

| Projection | type | file | launches | ms | ms a launch | x Q2_0 (same file) | excess over Q2_0, ms |
|---|---|---|---:|---:|---:|---:|---:|
| gate | q2_0 | `pmix` | 144 | 2,330.4 | 16.183 | 1.00 | +0.0 |
| up | q2_0 | `pmix` | 144 | 2,329.9 | 16.180 | 1.00 | +0.0 |
| down | q2_0 | `pmix` | 192 | 2,903.2 | 15.121 | 1.00 | +0.0 |
| gate | iq1_m | `gmix` | 6 | 110.2 | 18.360 | 1.13 | +12.8 |
| gate | iq2_s | `gmix` | 21 | 364.4 | 17.354 | 1.07 | +23.8 |
| gate | iq2_xs | `gmix` | 12 | 237.9 | 19.829 | 1.22 | +43.3 |
| gate | iq2_xxs | `gmix` | 33 | 564.0 | 17.090 | 1.05 | +28.7 |
| gate | q2_0 | `gmix` | 72 | 1,168.0 | 16.222 | 1.00 | +0.0 |
| up | iq1_m | `gmix` | 6 | 110.2 | 18.373 | 1.13 | +13.1 |
| up | iq2_s | `gmix` | 21 | 365.0 | 17.380 | 1.07 | +24.9 |
| up | iq2_xs | `gmix` | 12 | 237.6 | 19.796 | 1.22 | +43.2 |
| up | iq2_xxs | `gmix` | 33 | 564.1 | 17.095 | 1.06 | +29.7 |
| up | q2_0 | `gmix` | 72 | 1,166.0 | 16.194 | 1.00 | +0.0 |
| down | q2_0 | `gmix` | 192 | 2,954.0 | 15.385 | 1.00 | +0.0 |

### Products by difference (the label without types and shapes, all cards)

| Product | `pmix` types | `gmix` types | `pmix` launches | `gmix` launches | `pmix` ms | `gmix` ms | difference |
|---|---|---|---:|---:|---:|---:|---:|
| `MUL_MAT_ID ffn_gate_exps` | q2_0 | iq1_m, iq2_s, iq2_xs, iq2_xxs, q2_0 | 144 | 144 | 2,330.4 | 2,444.5 | +114.1 |
| `MUL_MAT_ID ffn_up_exps` | q2_0 | iq1_m, iq2_s, iq2_xs, iq2_xxs, q2_0 | 144 | 144 | 2,329.9 | 2,442.9 | +113.0 |
| `MUL_MAT attn_qkv` | iq4_xs, q2_0, q4_K | iq4_xs, q4_K, q5_K, q6_K | 144 | 144 | 739.1 | 833.3 | +94.3 |
| `MUL_MAT_ID ffn_down_exps` | q2_0 | q2_0 | 192 | 192 | 2,903.2 | 2,954.0 | +50.8 |
| `FLASH_ATTN_EXT node_4729` | - | - | 4 | 4 | 413.9 | 371.4 | -42.5 |
| `MUL_MAT ssm_out` | iq4_xs, q4_K, q5_K, q6_K | iq4_xs, q4_K, q5_K, q6_K | 144 | 144 | 518.2 | 555.7 | +37.5 |
| `MUL_MAT attn_gate` | iq4_xs, q2_0, q4_K | iq4_xs, q4_K, q6_K | 144 | 144 | 446.2 | 471.9 | +25.7 |
| `FLASH_ATTN_EXT node_2639` | - | - | 4 | 4 | 395.0 | 420.2 | +25.1 |
| `MUL_MAT attn_q` | iq4_xs, q2_0 | iq4_xs, q2_0, q4_K | 48 | 48 | 288.5 | 310.7 | +22.1 |
| `FLASH_ATTN_EXT node_1077` | - | - | 4 | 4 | 411.8 | 433.9 | +22.1 |
| `FLASH_ATTN_EXT node_4201` | - | - | 4 | 4 | 385.7 | 400.5 | +14.8 |
| `FLASH_ATTN_EXT node_5763` | - | - | 4 | 4 | 393.8 | 382.2 | -11.6 |
| `MUL_MAT hc_attn_down` | bf16 | bf16 | 192 | 192 | 442.6 | 454.0 | +11.4 |
| the other 654 products (each under 10.0 ms apart) | | | | | 6,848.7 | 6,943.0 | +94.4 |
| **the main model's evaluations** | | | | | **18,846.8** | **19,418.1** | **+571.3** |

### Pricing (est.)

- Plain prompt time: `pmix` 8,903.8 ms, `gmix` 9,146.6 ms, gap +242.8 ms (+2.7 %).
- f = 8,903.8 / 19,078.8 = 0.4667 (`pmix`'s plain time over its summed GPU time).
- `gmix` at f: 9,169.8 ms; its GPU-time difference priced at f: +266.0 ms; the rest of its plain time, the pipeline loss: -23.2 ms.
- routed gate/up in iq2_xs: +86.5 ms GPU over Q2_0's rate, est. +40.4 ms of plain time.
- routed gate/up in iq2_xxs: +58.4 ms GPU over Q2_0's rate, est. +27.2 ms of plain time.
- routed gate/up in iq2_s: +48.7 ms GPU over Q2_0's rate, est. +22.7 ms of plain time.
- routed gate/up in iq1_m: +25.9 ms GPU over Q2_0's rate, est. +12.1 ms of plain time.

### Host profile: per card, the host time inside its evaluations and their GPU time (ms)

| Card | `pmix` evals | `pmix` host | `pmix` GPU | `gmix` evals | `gmix` host | `gmix` GPU | host difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 14.1 | 2,380.1 | 4 | 14.3 | 2,403.8 | +0.2 |
| 1 | 4 | 13.4 | 2,706.5 | 4 | 13.9 | 2,739.2 | +0.5 |
| 2 | 4 | 13.1 | 2,251.8 | 4 | 12.4 | 2,272.4 | -0.7 |
| 3 | 4 | 14.7 | 2,590.6 | 4 | 13.5 | 2,587.1 | -1.3 |
| 4 | 4 | 10.7 | 1,922.5 | 4 | 10.6 | 1,927.2 | -0.1 |
| 5 | 4 | 15.1 | 2,239.7 | 4 | 12.5 | 2,182.9 | -2.6 |
| 6 | 4 | 12.0 | 2,254.7 | 4 | 12.1 | 2,227.0 | +0.1 |
| 7 | 4 | 12.7 | 2,222.5 | 4 | 12.8 | 2,154.6 | +0.1 |
| 8 | 8 | 7.9 | 1,212.4 | 8 | 9.0 | 1,214.3 | +1.1 |
| all | | 113.7 | 19,780.9 | | 111.1 | 19,708.5 | -2.6 |

The piece's span: `pmix` 14,738.1 ms, `gmix` 13,984.4 ms.

