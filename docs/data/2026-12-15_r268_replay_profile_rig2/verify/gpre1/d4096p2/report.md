1164 evaluations on cards 0 to 8: the model's graph 0: 90, 1: 90, 2: 90, 3: 90, 4: 90, 5: 90, 6: 90, 7: 90, 8: 90; the draft's graphs 354 (card 8: 354), its last card 8
main passes per piece (cut at pauses over 3000 ms): 90; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 90 | 0 | 89 | 2: 1, 3: 1, 4: 87 | 84 | 109.91 | 139.53 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (84 passes) |
|---|---:|
| routed experts | 19.43 |
| shared expert | 3.45 |
| hyper-connections (BF16) | 12.34 |
| router | 2.34 |
| attention and recurrent projections | 22.36 |
| Gated DeltaNet state and conv | 8.69 |
| attention (FLASH_ATTN_EXT) | 7.39 |
| other ops without weights | 6.86 |
| other weights | 0.77 |
| **sum** | **83.62** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (84 passes) |
|---|---:|
| routed experts | 0.87 |
| shared expert | 0.17 |
| hyper-connections (BF16) | 0.53 |
| router | 0.10 |
| attention and recurrent projections | 0.84 |
| Gated DeltaNet state and conv | 0.25 |
| attention (FLASH_ATTN_EXT) | 0.65 |
| output layer | 3.14 |
| other ops without weights | 1.34 |
| other weights | 0.15 |
| **sum** | **8.03** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (84 passes) |
|---|---:|
| routed experts | 20.30 |
| shared expert | 3.62 |
| hyper-connections (BF16) | 12.86 |
| router | 2.44 |
| attention and recurrent projections | 23.20 |
| Gated DeltaNet state and conv | 8.93 |
| attention (FLASH_ATTN_EXT) | 8.04 |
| output layer | 3.14 |
| other ops without weights | 8.20 |
| other weights | 0.92 |
| **sum** | **91.66** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (84 passes) |
|---|---:|
| GATED_DELTA_NET | 8.69 |
| GDN_CONV | 0.73 |
| copies of the PLE conv history (cache_ple_r) | 0.07 |
| routed experts | 19.43 |
| shared expert, router, hyper-connections | 18.12 |
| everything else | 36.59 |
| **sum** | **83.62** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (84 passes) |
|---|---:|
| the head's product | 3.14 |
| the sampling chain after the product | 0.87 |
| the output's hyper-connection products | 0.11 |
| GATED_DELTA_NET | 0.25 |
| GDN_CONV | 0.02 |
| routed experts | 0.87 |
| shared expert, router, hyper-connections | 0.79 |
| everything else | 1.99 |
| **sum** | **8.03** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 84 of 84, 221 launch groups)

| Position | verify-r1 (84 passes) |
|---|---:|
| before the head's product | 4.03 |
| the head's product | 3.14 |
| after the head's product | 0.87 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (84 passes) |
|---|---:|
| SILU | 0.24 (93) |
| SOFT_MAX | 0.52 (46) |
| SUM_ROWS | 0.00 (1) |
| SIGMOID | 0.17 (93) |
| MUL_MAT_ID | 19.43 (92) |
| CLAMP | 0.00 (1) |
| GDN_CONV | 0.73 (35) |
| SOFTPLUS | 0.10 (35) |
| CPY | 0.57 (68) |
| ADD | 0.38 (119) |
| DSV4_HC_PRE | 0.52 (92) |
| ABS | 0.00 (1) |
| SET_ROWS | 0.22 (50) |
| TOP_K | 0.50 (11) |
| the other 19 ops | 60.24 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (84 passes) |
|---|---:|
| SILU | 0.01 (5) |
| SOFT_MAX | 0.03 (6) |
| CUMSUM | 0.01 (4) |
| ARGSORT | 0.01 (4) |
| SIGMOID | 0.02 (5) |
| LOG | 0.01 (4) |
| SUM | 0.01 (4) |
| MUL_MAT_ID | 0.87 (4) |
| CLAMP | 0.01 (4) |
| GDN_CONV | 0.02 (1) |
| SOFTPLUS | 0.01 (1) |
| CPY | 0.04 (11) |
| ADD | 0.21 (17) |
| DSV4_HC_PRE | 0.02 (4) |
| the other 19 ops | 6.77 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 119 | `ADD node_6381` | 0.009 |
| 120 | `ADD node_6383` | 0.007 |
| 121 | `SCALE result_norm` | 0.011 |
| 122 | `MUL_MAT output:q5_K:2560x248320` | 3.139 |
| 123 | `PAD node_6386` | 0.216 |
| 124 | `FILL node_6388` | 0.018 |
| 125 | `SET_ROWS _(reshaped)_(view)` | 0.008 |
| 126 | `ADD node_6392` | 0.038 |
| 127 | `TOP_K top_k` | 0.079 |
| 128 | `GET_ROWS top_k_rows` | 0.008 |
| 129 | `ARGSORT top_p_sorted_idx` | 0.006 |
| 130 | `GET_ROWS top_p_candidates` | 0.007 |
| 131 | `GET_ROWS top_p_sorted_logits` | 0.007 |
| 132 | `SOFT_MAX top_p_softmax` | 0.007 |
| 133 | `CUMSUM top_p_cdf` | 0.004 |
| 134 | `SCALE top_p_cdf_scaled` | 0.008 |
| 135 | `STEP top_p_mask` | 0.003 |
| 136 | `SUM top_p_index_f32` | 0.003 |
| 137 | `CLAMP node_6410` | 0.004 |
| 138 | `SCALE top_p_ones` | 0.003 |
| 139 | `CPY _(copy)` | 0.003 |
| 140 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.002 |
| 141 | `LOG top_p_bias` | 0.003 |
| 142 | `ADD top_p_logits` | 0.003 |
| 143 | `ARGMAX temp_max_idx` | 0.003 |
| 144 | `GET_ROWS node_6420` | 0.003 |
| 145 | `GET_ROWS node_6423` | 0.003 |
| 146 | `ARGMAX greedy_argmax` | 0.003 |
| 147 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 148 | `FILL node_6428` | 0.007 |
| 149 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 150 | `ADD node_6432` | 0.029 |
| 151 | `TOP_K top_k` | 0.079 |
| 152 | `GET_ROWS top_k_rows` | 0.004 |
| 153 | `ARGSORT top_p_sorted_idx` | 0.002 |
| 154 | `GET_ROWS top_p_candidates` | 0.005 |
| 155 | `GET_ROWS top_p_sorted_logits` | 0.002 |
| 156 | `SOFT_MAX top_p_softmax` | 0.004 |
| 157 | `CUMSUM top_p_cdf` | 0.003 |
| 158 | `SCALE top_p_cdf_scaled` | 0.003 |
| 159 | `STEP top_p_mask` | 0.002 |
| 160 | `SUM top_p_index_f32` | 0.003 |
| 161 | `CLAMP node_6450` | 0.002 |
| 162 | `SCALE top_p_ones` | 0.003 |
| 163 | `CPY _(copy)` | 0.002 |
| 164 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 165 | `LOG top_p_bias` | 0.002 |
| 166 | `ADD top_p_logits` | 0.004 |
| 167 | `ARGMAX temp_max_idx` | 0.003 |
| 168 | `GET_ROWS node_6460` | 0.003 |
| 169 | `GET_ROWS node_6463` | 0.003 |
| 170 | `ARGMAX greedy_argmax` | 0.003 |
| 171 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 172 | `FILL node_6468` | 0.008 |
| 173 | `SET_ROWS _(reshaped)_(view)` | 0.002 |
| 174 | `ADD node_6472` | 0.029 |
| 175 | `TOP_K top_k` | 0.076 |
| 176 | `GET_ROWS top_k_rows` | 0.002 |
| 177 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 178 | `GET_ROWS top_p_candidates` | 0.003 |
| 179 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 180 | `SOFT_MAX top_p_softmax` | 0.001 |
| 181 | `CUMSUM top_p_cdf` | 0.001 |
| 182 | `SCALE top_p_cdf_scaled` | -0.000 |
| 183 | `STEP top_p_mask` | 0.001 |
| 184 | `SUM top_p_index_f32` | 0.001 |
| 185 | `CLAMP node_6490` | -0.000 |
| 186 | `SCALE top_p_ones` | -0.000 |
| 187 | `CPY _(copy)` | -0.000 |
| 188 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 189 | `LOG top_p_bias` | 0.000 |
| 190 | `ADD top_p_logits` | 0.000 |
| 191 | `ARGMAX temp_max_idx` | -0.000 |
| 192 | `GET_ROWS node_6500` | 0.000 |
| 193 | `GET_ROWS node_6503` | 0.000 |
| 194 | `ARGMAX greedy_argmax` | 0.000 |
| 195 | `GET_ROWS greedy_sampled_token` | 0.001 |
| 196 | `FILL node_6508` | 0.005 |
| 197 | `SET_ROWS _(reshaped)_(view)` | -0.000 |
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
| 210 | `SCALE top_p_ones` | 0.000 |
| 211 | `CPY _(copy)` | -0.000 |
| 212 | `SET_ROWS top_p_mask_(reshaped)_(view)` | -0.000 |
| 213 | `LOG top_p_bias` | 0.000 |
| 214 | `ADD top_p_logits` | 0.001 |
| 215 | `ARGMAX temp_max_idx` | -0.000 |
| 216 | `GET_ROWS node_6540` | 0.000 |
| 217 | `GET_ROWS node_6543` | 0.000 |
| 218 | `ARGMAX greedy_argmax` | 0.000 |
| 219 | `GET_ROWS greedy_sampled_token` | 0.000 |
| 220 | `SET_ROWS h_nextn_dev_(view)` | 0.007 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (84 passes) |
|---|---:|
| 0 | 11.21 |
| 1 | 11.29 |
| 2 | 10.73 |
| 3 | 11.51 |
| 4 | 8.55 |
| 5 | 10.43 |
| 6 | 9.64 |
| 7 | 10.25 |
| 8 | 8.03 |
| **all** | **91.66** |

