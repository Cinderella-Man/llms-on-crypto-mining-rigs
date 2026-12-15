1398 evaluations on cards 0 to 8: the model's graph 0: 108, 1: 108, 2: 108, 3: 108, 4: 108, 5: 108, 6: 108, 7: 108, 8: 108; the draft's graphs 426 (card 8: 426), its last card 8
main passes per piece (cut at pauses over 3000 ms): 108; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 108 | 0 | 107 | 1: 1, 4: 106 | 103 | 101.33 | 131.37 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (103 passes) |
|---|---:|
| routed experts | 19.16 |
| shared expert | 3.43 |
| hyper-connections (BF16) | 12.33 |
| router | 2.32 |
| attention and recurrent projections | 22.30 |
| Gated DeltaNet state and conv | 8.66 |
| attention (FLASH_ATTN_EXT) | 0.90 |
| other ops without weights | 5.99 |
| other weights | 0.76 |
| **sum** | **75.87** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (103 passes) |
|---|---:|
| routed experts | 0.83 |
| shared expert | 0.17 |
| hyper-connections (BF16) | 0.53 |
| router | 0.10 |
| attention and recurrent projections | 0.83 |
| Gated DeltaNet state and conv | 0.25 |
| attention (FLASH_ATTN_EXT) | 0.08 |
| output layer | 3.14 |
| other ops without weights | 1.27 |
| other weights | 0.15 |
| **sum** | **7.34** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (103 passes) |
|---|---:|
| routed experts | 19.99 |
| shared expert | 3.60 |
| hyper-connections (BF16) | 12.86 |
| router | 2.42 |
| attention and recurrent projections | 23.13 |
| Gated DeltaNet state and conv | 8.91 |
| attention (FLASH_ATTN_EXT) | 0.98 |
| output layer | 3.14 |
| other ops without weights | 7.26 |
| other weights | 0.92 |
| **sum** | **83.21** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (103 passes) |
|---|---:|
| GATED_DELTA_NET | 8.66 |
| GDN_CONV | 0.72 |
| copies of the PLE conv history (cache_ple_r) | 0.07 |
| routed experts | 19.16 |
| shared expert, router, hyper-connections | 18.08 |
| everything else | 29.18 |
| **sum** | **75.87** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (103 passes) |
|---|---:|
| the head's product | 3.14 |
| the sampling chain after the product | 0.86 |
| the output's hyper-connection products | 0.11 |
| GATED_DELTA_NET | 0.25 |
| GDN_CONV | 0.04 |
| routed experts | 0.83 |
| shared expert, router, hyper-connections | 0.80 |
| everything else | 1.31 |
| **sum** | **7.34** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 103 of 103, 221 launch groups)

| Position | verify-r1 (103 passes) |
|---|---:|
| before the head's product | 3.34 |
| the head's product | 3.14 |
| after the head's product | 0.86 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (103 passes) |
|---|---:|
| SGN | 0.00 (1) |
| CONT | 0.51 (39) |
| SOFT_MAX | 0.51 (46) |
| SCALE | 1.56 (197) |
| ROPE | 0.12 (44) |
| TOP_K | 0.13 (11) |
| SILU | 0.22 (93) |
| SET_ROWS | 0.21 (50) |
| DSV4_HC_PRE | 0.50 (92) |
| SWIGLU | -0.00 (2) |
| GATED_DELTA_NET | 8.66 (35) |
| MUL_MAT_ID | 19.16 (92) |
| LIGHTNING_INDEXER | 0.11 (11) |
| ARANGE | 0.00 (1) |
| the other 19 ops | 44.17 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (103 passes) |
|---|---:|
| CONT | 0.02 (4) |
| SOFT_MAX | 0.03 (6) |
| SCALE | 0.09 (19) |
| ROPE | 0.01 (4) |
| TOP_K | 0.32 (5) |
| SILU | 0.01 (5) |
| SET_ROWS | 0.04 (14) |
| DSV4_HC_PRE | 0.02 (4) |
| SUM | 0.01 (4) |
| GATED_DELTA_NET | 0.25 (1) |
| MUL_MAT_ID | 0.83 (4) |
| STEP | 0.01 (4) |
| LIGHTNING_INDEXER | 0.01 (1) |
| TOP_K_MASK | 0.01 (1) |
| the other 19 ops | 5.69 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 119 | `ADD node_6381` | 0.006 |
| 120 | `ADD node_6383` | 0.003 |
| 121 | `SCALE result_norm` | 0.010 |
| 122 | `MUL_MAT output:q5_K:2560x248320` | 3.135 |
| 123 | `PAD node_6386` | 0.216 |
| 124 | `FILL node_6388` | 0.015 |
| 125 | `SET_ROWS _(reshaped)_(view)` | 0.006 |
| 126 | `ADD node_6392` | 0.035 |
| 127 | `TOP_K top_k` | 0.083 |
| 128 | `GET_ROWS top_k_rows` | 0.010 |
| 129 | `ARGSORT top_p_sorted_idx` | 0.003 |
| 130 | `GET_ROWS top_p_candidates` | 0.006 |
| 131 | `GET_ROWS top_p_sorted_logits` | 0.003 |
| 132 | `SOFT_MAX top_p_softmax` | 0.007 |
| 133 | `CUMSUM top_p_cdf` | 0.006 |
| 134 | `SCALE top_p_cdf_scaled` | 0.005 |
| 135 | `STEP top_p_mask` | 0.006 |
| 136 | `SUM top_p_index_f32` | 0.004 |
| 137 | `CLAMP node_6410` | 0.003 |
| 138 | `SCALE top_p_ones` | 0.003 |
| 139 | `CPY _(copy)` | 0.003 |
| 140 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 141 | `LOG top_p_bias` | 0.002 |
| 142 | `ADD top_p_logits` | 0.003 |
| 143 | `ARGMAX temp_max_idx` | 0.003 |
| 144 | `GET_ROWS node_6420` | 0.003 |
| 145 | `GET_ROWS node_6423` | 0.003 |
| 146 | `ARGMAX greedy_argmax` | 0.004 |
| 147 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 148 | `FILL node_6428` | 0.008 |
| 149 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 150 | `ADD node_6432` | 0.029 |
| 151 | `TOP_K top_k` | 0.078 |
| 152 | `GET_ROWS top_k_rows` | 0.005 |
| 153 | `ARGSORT top_p_sorted_idx` | 0.003 |
| 154 | `GET_ROWS top_p_candidates` | 0.005 |
| 155 | `GET_ROWS top_p_sorted_logits` | 0.002 |
| 156 | `SOFT_MAX top_p_softmax` | 0.004 |
| 157 | `CUMSUM top_p_cdf` | 0.003 |
| 158 | `SCALE top_p_cdf_scaled` | 0.002 |
| 159 | `STEP top_p_mask` | 0.003 |
| 160 | `SUM top_p_index_f32` | 0.003 |
| 161 | `CLAMP node_6450` | 0.003 |
| 162 | `SCALE top_p_ones` | 0.003 |
| 163 | `CPY _(copy)` | 0.003 |
| 164 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.002 |
| 165 | `LOG top_p_bias` | 0.003 |
| 166 | `ADD top_p_logits` | 0.003 |
| 167 | `ARGMAX temp_max_idx` | 0.003 |
| 168 | `GET_ROWS node_6460` | 0.003 |
| 169 | `GET_ROWS node_6463` | 0.003 |
| 170 | `ARGMAX greedy_argmax` | 0.003 |
| 171 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 172 | `FILL node_6468` | 0.008 |
| 173 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 174 | `ADD node_6472` | 0.029 |
| 175 | `TOP_K top_k` | 0.076 |
| 176 | `GET_ROWS top_k_rows` | 0.002 |
| 177 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 178 | `GET_ROWS top_p_candidates` | 0.003 |
| 179 | `GET_ROWS top_p_sorted_logits` | -0.000 |
| 180 | `SOFT_MAX top_p_softmax` | 0.002 |
| 181 | `CUMSUM top_p_cdf` | 0.001 |
| 182 | `SCALE top_p_cdf_scaled` | -0.000 |
| 183 | `STEP top_p_mask` | 0.000 |
| 184 | `SUM top_p_index_f32` | 0.000 |
| 185 | `CLAMP node_6490` | -0.000 |
| 186 | `SCALE top_p_ones` | -0.000 |
| 187 | `CPY _(copy)` | -0.000 |
| 188 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 189 | `LOG top_p_bias` | 0.001 |
| 190 | `ADD top_p_logits` | 0.000 |
| 191 | `ARGMAX temp_max_idx` | -0.000 |
| 192 | `GET_ROWS node_6500` | 0.001 |
| 193 | `GET_ROWS node_6503` | 0.001 |
| 194 | `ARGMAX greedy_argmax` | 0.000 |
| 195 | `GET_ROWS greedy_sampled_token` | 0.000 |
| 196 | `FILL node_6508` | 0.005 |
| 197 | `SET_ROWS _(reshaped)_(view)` | 0.000 |
| 198 | `ADD node_6512` | 0.027 |
| 199 | `TOP_K top_k` | 0.074 |
| 200 | `GET_ROWS top_k_rows` | 0.002 |
| 201 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 202 | `GET_ROWS top_p_candidates` | 0.003 |
| 203 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 204 | `SOFT_MAX top_p_softmax` | 0.002 |
| 205 | `CUMSUM top_p_cdf` | 0.001 |
| 206 | `SCALE top_p_cdf_scaled` | -0.000 |
| 207 | `STEP top_p_mask` | 0.000 |
| 208 | `SUM top_p_index_f32` | 0.001 |
| 209 | `CLAMP node_6530` | -0.000 |
| 210 | `SCALE top_p_ones` | -0.000 |
| 211 | `CPY _(copy)` | 0.000 |
| 212 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 213 | `LOG top_p_bias` | 0.000 |
| 214 | `ADD top_p_logits` | 0.000 |
| 215 | `ARGMAX temp_max_idx` | 0.000 |
| 216 | `GET_ROWS node_6540` | 0.001 |
| 217 | `GET_ROWS node_6543` | 0.000 |
| 218 | `ARGMAX greedy_argmax` | -0.000 |
| 219 | `GET_ROWS greedy_sampled_token` | 0.001 |
| 220 | `SET_ROWS h_nextn_dev_(view)` | 0.006 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (103 passes) |
|---|---:|
| 0 | 10.42 |
| 1 | 9.85 |
| 2 | 10.06 |
| 3 | 10.10 |
| 4 | 7.88 |
| 5 | 9.78 |
| 6 | 8.29 |
| 7 | 9.49 |
| 8 | 7.34 |
| **all** | **83.21** |

