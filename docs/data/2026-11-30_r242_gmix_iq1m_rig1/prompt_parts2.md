# Prompt reads by part, product and weight type: `pmix` against `gmix`

Kept requests: prime. The pieces of each profiler file, matched to the load's requests (main evaluations on card 0 per piece):

- group `pmix` (gp-pg.csv): 14 pieces, 12 requests; warmup d0: 14; decode d0 p1: 90; decode d0 p2: 88; sample d0 ps: 85; prime d8192: 17; decode d8192 p1: 88; decode d8192 p2: 84; sample d8192 ps: 88; prime d8704: 17; decode d8704 p1: 86; decode d8704 p2: 85; sample d8704 ps: 85
- group `gmix` (gp-gg.csv): 14 pieces, 12 requests; warmup d0: 16; decode d0 p1: 99; decode d0 p2: 96; sample d0 ps: 99; prime d8192: 17; decode d8192 p1: 95; decode d8192 p2: 94; sample d8192 ps: 84; prime d8704: 17; decode d8704 p1: 87; decode d8704 p2: 83; sample d8704 ps: 85

## Request prime d8192

| File | load | prompt tokens read | prompt ms | tok/s |
|---|---|---:|---:|---:|
| `pmix` | plain (pu2) | 8,128 | 36,916.3 | 220.2 |
| `gmix` | plain (gu2) | 8,128 | 37,756.9 | 215.3 |
| `pmix` | group (pg2) | 8,128 | 100,831.7 | 80.6 |
| `gmix` | group (gg2) | 8,128 | 100,244.4 | 81.1 |

### Group profile: GPU time by part (ms for the request, all cards)

Main evaluations on card 0: `pmix` 17, `gmix` 17.

| Part | `pmix` | `gmix` | difference | share of the difference |
|---|---:|---:|---:|---:|
| routed experts | 39,386.3 | 40,486.0 | +1,099.7 | 54.6 % |
| shared expert | 1,282.8 | 1,329.8 | +47.0 | 2.3 % |
| hyper-connections (BF16) | 11,159.1 | 11,228.3 | +69.2 | 3.4 % |
| router | 702.1 | 707.4 | +5.3 | 0.3 % |
| attention and recurrent projections | 11,912.9 | 12,694.6 | +781.7 | 38.8 % |
| Gated DeltaNet state and conv | 4,759.5 | 4,779.0 | +19.4 | 1.0 % |
| attention (FLASH_ATTN_EXT) | 12,758.2 | 12,698.1 | -60.1 | -3.0 % |
| output layer | 2.9 | 2.9 | -0.0 | -0.0 % |
| other ops without weights | 3,927.1 | 3,976.5 | +49.4 | 2.4 % |
| other weights | 398.3 | 401.3 | +3.0 | 0.1 % |
| MTP draft (its catch-up over the prompt) | 1,217.9 | 1,219.3 | +1.4 | 0.1 % |
| **all** | **87,507.1** | **89,523.0** | **+2,016.0** | 100 % |

### Group profile: GPU time by card (ms; main model's evaluations + the draft's)

| Card | `pmix` main | `pmix` draft | `gmix` main | `gmix` draft | difference |
|---:|---:|---:|---:|---:|---:|
| 0 | 10,882.8 (17) | 0.0 (0) | 11,275.3 (17) | 0.0 (0) | +392.5 |
| 1 | 11,404.7 (17) | 0.0 (0) | 11,882.2 (17) | 0.0 (0) | +477.5 |
| 2 | 10,029.6 (17) | 0.0 (0) | 10,510.1 (17) | 0.0 (0) | +480.5 |
| 3 | 11,188.6 (17) | 0.0 (0) | 11,396.0 (17) | 0.0 (0) | +207.4 |
| 4 | 8,632.5 (17) | 0.0 (0) | 8,945.8 (17) | 0.0 (0) | +313.3 |
| 5 | 10,046.8 (17) | 0.0 (0) | 10,162.8 (17) | 0.0 (0) | +116.0 |
| 6 | 9,667.6 (17) | 0.0 (0) | 9,671.3 (17) | 0.0 (0) | +3.6 |
| 7 | 10,246.7 (17) | 0.0 (0) | 10,263.0 (17) | 0.0 (0) | +16.2 |
| 8 | 4,189.7 (17) | 1,217.9 (17) | 4,197.2 (17) | 1,219.3 (17) | +8.9 |

(evaluations in parentheses)

### Routed experts by projection and weight type (plain launch groups: one layer, one micro-batch)

| Projection | type | file | launches | ms | ms a launch | x Q2_0 (same file) | excess over Q2_0, ms |
|---|---|---|---:|---:|---:|---:|---:|
| gate | q2_0 | `pmix` | 768 | 12,148.2 | 15.818 | 1.00 | +0.0 |
| up | q2_0 | `pmix` | 768 | 12,139.0 | 15.806 | 1.00 | +0.0 |
| down | q2_0 | `pmix` | 816 | 15,082.8 | 18.484 | 1.00 | +0.0 |
| gate | iq1_m | `gmix` | 32 | 555.6 | 17.363 | 1.10 | +49.7 |
| gate | iq2_s | `gmix` | 112 | 1,868.8 | 16.686 | 1.06 | +98.1 |
| gate | iq2_xs | `gmix` | 64 | 1,212.6 | 18.948 | 1.20 | +200.8 |
| gate | iq2_xxs | `gmix` | 176 | 2,917.6 | 16.577 | 1.05 | +135.0 |
| gate | q2_0 | `gmix` | 384 | 6,071.0 | 15.810 | 1.00 | +0.0 |
| up | iq1_m | `gmix` | 32 | 554.8 | 17.339 | 1.10 | +49.3 |
| up | iq2_s | `gmix` | 112 | 1,868.4 | 16.682 | 1.06 | +99.0 |
| up | iq2_xs | `gmix` | 64 | 1,213.3 | 18.957 | 1.20 | +202.2 |
| up | iq2_xxs | `gmix` | 176 | 2,911.2 | 16.541 | 1.05 | +130.7 |
| up | q2_0 | `gmix` | 384 | 6,066.6 | 15.799 | 1.00 | +0.0 |
| down | q2_0 | `gmix` | 816 | 15,226.4 | 18.660 | 1.00 | +0.0 |

### Products by difference (the label without types and shapes, all cards)

| Product | `pmix` types | `gmix` types | `pmix` launches | `gmix` launches | `pmix` ms | `gmix` ms | difference |
|---|---|---|---:|---:|---:|---:|---:|
| `MUL_MAT_ID ffn_gate_exps` | q2_0 | iq1_m, iq2_s, iq2_xs, iq2_xxs, q2_0 | 768 | 768 | 12,148.2 | 12,625.7 | +477.5 |
| `MUL_MAT_ID ffn_up_exps` | q2_0 | iq1_m, iq2_s, iq2_xs, iq2_xxs, q2_0 | 768 | 768 | 12,139.0 | 12,614.3 | +475.4 |
| `MUL_MAT attn_qkv` | iq4_xs, q2_0, q4_K | iq4_xs, q4_K, q5_K, q6_K | 612 | 612 | 3,887.1 | 4,301.2 | +414.0 |
| `MUL_MAT ssm_out` | iq4_xs, q4_K, q5_K, q6_K | iq4_xs, q4_K, q5_K, q6_K | 612 | 612 | 2,708.7 | 2,853.7 | +145.1 |
| `MUL_MAT_ID ffn_down_exps` | q2_0 | q2_0 | 816 | 816 | 15,082.8 | 15,226.4 | +143.7 |
| `MUL_MAT attn_q` | iq4_xs, q2_0 | iq4_xs, q2_0, q4_K | 204 | 204 | 1,506.5 | 1,608.7 | +102.1 |
| `MUL_MAT attn_gate` | iq4_xs, q2_0, q4_K | iq4_xs, q4_K, q6_K | 612 | 612 | 2,338.1 | 2,428.7 | +90.6 |
| `FLASH_ATTN_EXT node_549` | - | - | 17 | 17 | 1,065.8 | 1,036.8 | -29.0 |
| `MUL_MAT ffn_up_shexp` | iq4_xs, q2_0, q4_K, q5_K, q6_K | iq3_s, iq4_xs, q2_0, q4_K, q5_K, q6_K | 770 | 773 | 408.3 | 430.3 | +22.0 |
| `MUL_MAT hc_ffn_down` | bf16 | bf16 | 816 | 816 | 2,347.9 | 2,369.6 | +21.7 |
| `MUL_MAT ffn_gate_shexp` | iq4_xs, q2_0, q4_K, q5_K, q6_K | iq3_s, iq4_xs, q2_0, q4_K, q5_K, q6_K | 770 | 773 | 414.2 | 435.5 | +21.3 |
| `MUL_MAT attn_output` | q4_K, q5_K, q6_K | q4_K, q5_K, q6_K | 204 | 204 | 1,093.4 | 1,114.3 | +20.9 |
| `SCALE+SIGMOID+SCALE+DSV4_HC_POST hc_inject` | - | - | 1632 | 1632 | 2,410.2 | 2,429.7 | +19.6 |
| `FLASH_ATTN_EXT node_2639` | - | - | 17 | 17 | 1,099.6 | 1,081.9 | -17.8 |
| `FLASH_ATTN_EXT node_1077` | - | - | 17 | 17 | 1,125.3 | 1,142.2 | +17.0 |
| `FLASH_ATTN_EXT node_5763` | - | - | 17 | 17 | 1,043.6 | 1,033.4 | -10.2 |
| the other 724 products (each under 10.0 ms apart) | | | | | 25,470.5 | 25,571.4 | +100.9 |
| **the main model's evaluations** | | | | | **86,289.2** | **88,303.8** | **+2,014.6** |

### Pricing (est.)

- Plain prompt time: `pmix` 36,916.3 ms, `gmix` 37,756.9 ms, gap +840.7 ms (+2.3 %).
- f = 36,916.3 / 87,507.1 = 0.4219 (`pmix`'s plain time over its summed GPU time).
- `gmix` at f: 37,766.7 ms; its GPU-time difference priced at f: +850.5 ms; the rest of its plain time, the pipeline loss: -9.8 ms.
- routed gate/up in iq2_xs: +403.0 ms GPU over Q2_0's rate, est. +170.0 ms of plain time.
- routed gate/up in iq2_xxs: +265.6 ms GPU over Q2_0's rate, est. +112.1 ms of plain time.
- routed gate/up in iq2_s: +197.1 ms GPU over Q2_0's rate, est. +83.1 ms of plain time.
- routed gate/up in iq1_m: +99.0 ms GPU over Q2_0's rate, est. +41.8 ms of plain time.

## Request prime d8704

| File | load | prompt tokens read | prompt ms | tok/s |
|---|---|---:|---:|---:|
| `pmix` | plain (pu2) | 1,028 | 6,648.9 | 154.6 |
| `gmix` | plain (gu2) | 1,028 | 6,805.4 | 151.1 |
| `pmix` | group (pg2) | 1,028 | 26,038.1 | 39.5 |
| `gmix` | group (gg2) | 1,028 | 26,951.0 | 38.1 |

### Group profile: GPU time by part (ms for the request, all cards)

Main evaluations on card 0: `pmix` 17, `gmix` 17.

| Part | `pmix` | `gmix` | difference | share of the difference |
|---|---:|---:|---:|---:|
| routed experts | 13,998.6 | 14,681.6 | +682.9 | 61.8 % |
| shared expert | 196.0 | 197.5 | +1.5 | 0.1 % |
| hyper-connections (BF16) | 3,563.7 | 3,577.4 | +13.7 | 1.2 % |
| router | 200.4 | 199.5 | -0.9 | -0.1 % |
| attention and recurrent projections | 1,699.0 | 1,787.9 | +88.9 | 8.0 % |
| Gated DeltaNet state and conv | 683.7 | 684.2 | +0.6 | 0.1 % |
| attention (FLASH_ATTN_EXT) | 1,811.5 | 1,817.0 | +5.5 | 0.5 % |
| output layer | 2.9 | 2.9 | +0.0 | 0.0 % |
| other ops without weights | 551.7 | 866.1 | +314.4 | 28.4 % |
| other weights | 119.2 | 119.3 | +0.1 | 0.0 % |
| MTP draft (its catch-up over the prompt) | 156.0 | 154.3 | -1.6 | -0.1 % |
| **all** | **22,982.5** | **24,087.6** | **+1,105.1** | 100 % |

### Group profile: GPU time by card (ms; main model's evaluations + the draft's)

| Card | `pmix` main | `pmix` draft | `gmix` main | `gmix` draft | difference |
|---:|---:|---:|---:|---:|---:|
| 0 | 3,072.4 (17) | 0.0 (0) | 3,254.8 (17) | 0.0 (0) | +182.4 |
| 1 | 2,981.2 (17) | 0.0 (0) | 3,175.5 (17) | 0.0 (0) | +194.3 |
| 2 | 2,689.4 (17) | 0.0 (0) | 2,834.0 (17) | 0.0 (0) | +144.7 |
| 3 | 2,931.4 (17) | 0.0 (0) | 2,974.7 (17) | 0.0 (0) | +43.2 |
| 4 | 2,308.7 (17) | 0.0 (0) | 2,428.2 (17) | 0.0 (0) | +119.5 |
| 5 | 2,674.4 (17) | 0.0 (0) | 2,750.3 (17) | 0.0 (0) | +75.9 |
| 6 | 2,480.2 (17) | 0.0 (0) | 2,481.5 (17) | 0.0 (0) | +1.3 |
| 7 | 2,707.1 (17) | 0.0 (0) | 2,716.2 (17) | 0.0 (0) | +9.1 |
| 8 | 981.8 (17) | 156.0 (3) | 1,318.0 (17) | 154.3 (3) | +334.7 |

(evaluations in parentheses)

### Routed experts by projection and weight type (plain launch groups: one layer, one micro-batch)

| Projection | type | file | launches | ms | ms a launch | x Q2_0 (same file) | excess over Q2_0, ms |
|---|---|---|---:|---:|---:|---:|---:|
| gate | q2_0 | `pmix` | 768 | 4,143.0 | 5.395 | 1.00 | +0.0 |
| up | q2_0 | `pmix` | 768 | 4,137.7 | 5.388 | 1.00 | +0.0 |
| down | q2_0 | `pmix` | 816 | 5,704.3 | 6.991 | 1.00 | +0.0 |
| gate | iq1_m | `gmix` | 32 | 186.8 | 5.838 | 1.10 | +17.0 |
| gate | iq2_s | `gmix` | 112 | 660.0 | 5.893 | 1.11 | +65.6 |
| gate | iq2_xs | `gmix` | 64 | 456.4 | 7.132 | 1.34 | +116.7 |
| gate | iq2_xxs | `gmix` | 176 | 1,120.0 | 6.364 | 1.20 | +185.9 |
| gate | q2_0 | `gmix` | 384 | 2,038.2 | 5.308 | 1.00 | +0.0 |
| up | iq1_m | `gmix` | 32 | 186.6 | 5.830 | 1.10 | +16.9 |
| up | iq2_s | `gmix` | 112 | 659.7 | 5.890 | 1.11 | +66.0 |
| up | iq2_xs | `gmix` | 64 | 456.0 | 7.125 | 1.34 | +116.8 |
| up | iq2_xxs | `gmix` | 176 | 1,118.8 | 6.357 | 1.20 | +185.8 |
| up | q2_0 | `gmix` | 384 | 2,035.6 | 5.301 | 1.00 | +0.0 |
| down | q2_0 | `gmix` | 816 | 5,746.6 | 7.042 | 1.00 | +0.0 |

### Products by difference (the label without types and shapes, all cards)

| Product | `pmix` types | `gmix` types | `pmix` launches | `gmix` launches | `pmix` ms | `gmix` ms | difference |
|---|---|---|---:|---:|---:|---:|---:|
| `MUL_MAT_ID ffn_up_exps` | q2_0 | iq1_m, iq2_s, iq2_xs, iq2_xxs, q2_0 | 768 | 768 | 4,137.7 | 4,456.7 | +319.0 |
| `MUL_MAT_ID ffn_gate_exps` | q2_0 | iq1_m, iq2_s, iq2_xs, iq2_xxs, q2_0 | 768 | 768 | 4,143.0 | 4,461.6 | +318.5 |
| `ARGSORT top_p_sorted_idx` | - | - | 1 | 1 | 0.0 | 313.3 | +313.3 |
| `MUL_MAT attn_qkv` | iq4_xs, q2_0, q4_K | iq4_xs, q4_K, q5_K, q6_K | 612 | 612 | 470.6 | 517.9 | +47.3 |
| `MUL_MAT_ID ffn_down_exps` | q2_0 | q2_0 | 816 | 816 | 5,704.3 | 5,746.6 | +42.3 |
| `MUL_MAT ssm_out` | iq4_xs, q4_K, q5_K, q6_K | iq4_xs, q4_K, q5_K, q6_K | 612 | 612 | 327.9 | 344.1 | +16.1 |
| `MUL_MAT attn_q` | iq4_xs, q2_0 | iq4_xs, q2_0, q4_K | 204 | 204 | 185.5 | 196.6 | +11.1 |
| the other 660 products (each under 10.0 ms apart) | | | | | 7,857.5 | 7,896.5 | +39.0 |
| **the main model's evaluations** | | | | | **22,826.5** | **23,933.2** | **+1,106.7** |

### Pricing (est.)

- Plain prompt time: `pmix` 6,648.9 ms, `gmix` 6,805.4 ms, gap +156.6 ms (+2.4 %).
- f = 6,648.9 / 22,982.5 = 0.2893 (`pmix`'s plain time over its summed GPU time).
- `gmix` at f: 6,968.6 ms; its GPU-time difference priced at f: +319.7 ms; the rest of its plain time, the pipeline loss: -163.1 ms.
- routed gate/up in iq2_xxs: +371.6 ms GPU over Q2_0's rate, est. +107.5 ms of plain time.
- routed gate/up in iq2_xs: +233.5 ms GPU over Q2_0's rate, est. +67.5 ms of plain time.
- routed gate/up in iq2_s: +131.6 ms GPU over Q2_0's rate, est. +38.1 ms of plain time.
- routed gate/up in iq1_m: +33.9 ms GPU over Q2_0's rate, est. +9.8 ms of plain time.

