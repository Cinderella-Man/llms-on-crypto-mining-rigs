1421 evaluations on cards 0 to 8: the model's graph 0: 110, 1: 110, 2: 110, 3: 110, 4: 110, 5: 110, 6: 110, 7: 110, 8: 110; the draft's graphs 431 (card 8: 431), its last card 8
main passes per piece (cut at pauses over 3000 ms): 110; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 110 | 1 | 108 | 1: 1, 4: 106, 5: 1 | 104 | 101.31 | 132.75 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (104 passes) |
|---|---:|
| routed experts | 19.16 |
| shared expert | 3.44 |
| hyper-connections (BF16) | 12.34 |
| router | 2.33 |
| attention and recurrent projections | 22.25 |
| Gated DeltaNet state and conv | 8.65 |
| attention (FLASH_ATTN_EXT) | 0.90 |
| other ops without weights | 5.95 |
| other weights | 0.76 |
| **sum** | **75.77** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (104 passes) |
|---|---:|
| routed experts | 0.83 |
| shared expert | 0.17 |
| hyper-connections (BF16) | 0.53 |
| router | 0.10 |
| attention and recurrent projections | 0.83 |
| Gated DeltaNet state and conv | 0.25 |
| attention (FLASH_ATTN_EXT) | 0.08 |
| output layer | 3.13 |
| other ops without weights | 1.28 |
| other weights | 0.15 |
| **sum** | **7.34** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (104 passes) |
|---|---:|
| routed experts | 19.98 |
| shared expert | 3.61 |
| hyper-connections (BF16) | 12.87 |
| router | 2.43 |
| attention and recurrent projections | 23.07 |
| Gated DeltaNet state and conv | 8.89 |
| attention (FLASH_ATTN_EXT) | 0.98 |
| output layer | 3.13 |
| other ops without weights | 7.23 |
| other weights | 0.91 |
| **sum** | **83.10** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (104 passes) |
|---|---:|
| GATED_DELTA_NET | 8.65 |
| GDN_CONV | 0.73 |
| copies of the PLE conv history (cache_ple_r) | 0.07 |
| routed experts | 19.16 |
| shared expert, router, hyper-connections | 18.10 |
| everything else | 29.06 |
| **sum** | **75.77** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (104 passes) |
|---|---:|
| the head's product | 3.13 |
| the sampling chain after the product | 0.88 |
| the output's hyper-connection products | 0.11 |
| GATED_DELTA_NET | 0.25 |
| GDN_CONV | 0.02 |
| routed experts | 0.83 |
| shared expert, router, hyper-connections | 0.80 |
| everything else | 1.33 |
| **sum** | **7.34** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 104 of 104, 221 launch groups)

| Position | verify-r1 (104 passes) |
|---|---:|
| before the head's product | 3.33 |
| the head's product | 3.13 |
| after the head's product | 0.88 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (104 passes) |
|---|---:|
| GDN_CONV | 0.73 (35) |
| GATED_DELTA_NET | 8.65 (35) |
| CONCAT | 0.13 (12) |
| SQRT | 0.00 (1) |
| MUL_MAT | 39.33 (699) |
| MUL | 0.55 (134) |
| RANGE_MASK | 0.02 (8) |
| DSV4_HC_PRE | 0.54 (92) |
| CLAMP | 0.00 (1) |
| SOFT_MAX | 0.53 (46) |
| FILL | 0.09 (33) |
| GET_ROWS | 0.07 (12) |
| FLASH_ATTN_EXT | 0.90 (11) |
| REPEAT | 0.02 (2) |
| the other 19 ops | 24.21 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (104 passes) |
|---|---:|
| GDN_CONV | 0.02 (1) |
| GATED_DELTA_NET | 0.25 (1) |
| CONCAT | 0.00 (1) |
| MUL_MAT | 4.83 (34) |
| MUL | 0.06 (5) |
| RANGE_MASK | 0.00 (1) |
| DSV4_HC_PRE | 0.02 (4) |
| CLAMP | 0.01 (4) |
| ARGSORT | 0.01 (4) |
| SOFT_MAX | 0.03 (6) |
| FILL | 0.03 (7) |
| GET_ROWS | 0.08 (26) |
| CUMSUM | 0.01 (4) |
| FLASH_ATTN_EXT | 0.08 (1) |
| the other 19 ops | 1.89 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 119 | `ADD node_6381` | 0.005 |
| 120 | `ADD node_6383` | 0.005 |
| 121 | `SCALE result_norm` | 0.009 |
| 122 | `MUL_MAT output:q5_K:2560x248320` | 3.127 |
| 123 | `PAD node_6386` | 0.214 |
| 124 | `FILL node_6388` | 0.009 |
| 125 | `SET_ROWS _(reshaped)_(view)` | 0.006 |
| 126 | `ADD node_6392` | 0.035 |
| 127 | `TOP_K top_k` | 0.085 |
| 128 | `GET_ROWS top_k_rows` | 0.007 |
| 129 | `ARGSORT top_p_sorted_idx` | 0.006 |
| 130 | `GET_ROWS top_p_candidates` | 0.008 |
| 131 | `GET_ROWS top_p_sorted_logits` | 0.009 |
| 132 | `SOFT_MAX top_p_softmax` | 0.006 |
| 133 | `CUMSUM top_p_cdf` | 0.006 |
| 134 | `SCALE top_p_cdf_scaled` | 0.009 |
| 135 | `STEP top_p_mask` | 0.009 |
| 136 | `SUM top_p_index_f32` | 0.008 |
| 137 | `CLAMP node_6410` | 0.007 |
| 138 | `SCALE top_p_ones` | 0.005 |
| 139 | `CPY _(copy)` | 0.005 |
| 140 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 141 | `LOG top_p_bias` | 0.002 |
| 142 | `ADD top_p_logits` | 0.003 |
| 143 | `ARGMAX temp_max_idx` | 0.003 |
| 144 | `GET_ROWS node_6420` | 0.003 |
| 145 | `GET_ROWS node_6423` | 0.003 |
| 146 | `ARGMAX greedy_argmax` | 0.002 |
| 147 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 148 | `FILL node_6428` | 0.008 |
| 149 | `SET_ROWS _(reshaped)_(view)` | 0.002 |
| 150 | `ADD node_6432` | 0.029 |
| 151 | `TOP_K top_k` | 0.078 |
| 152 | `GET_ROWS top_k_rows` | 0.004 |
| 153 | `ARGSORT top_p_sorted_idx` | 0.002 |
| 154 | `GET_ROWS top_p_candidates` | 0.005 |
| 155 | `GET_ROWS top_p_sorted_logits` | 0.003 |
| 156 | `SOFT_MAX top_p_softmax` | 0.003 |
| 157 | `CUMSUM top_p_cdf` | 0.003 |
| 158 | `SCALE top_p_cdf_scaled` | 0.003 |
| 159 | `STEP top_p_mask` | 0.003 |
| 160 | `SUM top_p_index_f32` | 0.003 |
| 161 | `CLAMP node_6450` | 0.002 |
| 162 | `SCALE top_p_ones` | 0.003 |
| 163 | `CPY _(copy)` | 0.003 |
| 164 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 165 | `LOG top_p_bias` | 0.002 |
| 166 | `ADD top_p_logits` | 0.003 |
| 167 | `ARGMAX temp_max_idx` | 0.003 |
| 168 | `GET_ROWS node_6460` | 0.003 |
| 169 | `GET_ROWS node_6463` | 0.003 |
| 170 | `ARGMAX greedy_argmax` | 0.003 |
| 171 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 172 | `FILL node_6468` | 0.007 |
| 173 | `SET_ROWS _(reshaped)_(view)` | 0.002 |
| 174 | `ADD node_6472` | 0.029 |
| 175 | `TOP_K top_k` | 0.075 |
| 176 | `GET_ROWS top_k_rows` | 0.002 |
| 177 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 178 | `GET_ROWS top_p_candidates` | 0.003 |
| 179 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 180 | `SOFT_MAX top_p_softmax` | 0.002 |
| 181 | `CUMSUM top_p_cdf` | 0.001 |
| 182 | `SCALE top_p_cdf_scaled` | -0.000 |
| 183 | `STEP top_p_mask` | 0.000 |
| 184 | `SUM top_p_index_f32` | 0.001 |
| 185 | `CLAMP node_6490` | -0.000 |
| 186 | `SCALE top_p_ones` | 0.000 |
| 187 | `CPY _(copy)` | -0.000 |
| 188 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 189 | `LOG top_p_bias` | 0.000 |
| 190 | `ADD top_p_logits` | 0.000 |
| 191 | `ARGMAX temp_max_idx` | -0.000 |
| 192 | `GET_ROWS node_6500` | 0.000 |
| 193 | `GET_ROWS node_6503` | 0.000 |
| 194 | `ARGMAX greedy_argmax` | 0.001 |
| 195 | `GET_ROWS greedy_sampled_token` | 0.000 |
| 196 | `FILL node_6508` | 0.005 |
| 197 | `SET_ROWS _(reshaped)_(view)` | -0.000 |
| 198 | `ADD node_6512` | 0.027 |
| 199 | `TOP_K top_k` | 0.074 |
| 200 | `GET_ROWS top_k_rows` | 0.002 |
| 201 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 202 | `GET_ROWS top_p_candidates` | 0.002 |
| 203 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 204 | `SOFT_MAX top_p_softmax` | 0.002 |
| 205 | `CUMSUM top_p_cdf` | 0.000 |
| 206 | `SCALE top_p_cdf_scaled` | -0.000 |
| 207 | `STEP top_p_mask` | -0.000 |
| 208 | `SUM top_p_index_f32` | 0.000 |
| 209 | `CLAMP node_6530` | 0.000 |
| 210 | `SCALE top_p_ones` | 0.000 |
| 211 | `CPY _(copy)` | -0.000 |
| 212 | `SET_ROWS top_p_mask_(reshaped)_(view)` | -0.000 |
| 213 | `LOG top_p_bias` | 0.000 |
| 214 | `ADD top_p_logits` | 0.001 |
| 215 | `ARGMAX temp_max_idx` | 0.000 |
| 216 | `GET_ROWS node_6540` | 0.001 |
| 217 | `GET_ROWS node_6543` | 0.000 |
| 218 | `ARGMAX greedy_argmax` | -0.000 |
| 219 | `GET_ROWS greedy_sampled_token` | 0.000 |
| 220 | `SET_ROWS h_nextn_dev_(view)` | 0.007 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (104 passes) |
|---|---:|
| 0 | 10.43 |
| 1 | 9.83 |
| 2 | 10.06 |
| 3 | 10.08 |
| 4 | 7.80 |
| 5 | 9.76 |
| 6 | 8.29 |
| 7 | 9.51 |
| 8 | 7.34 |
| **all** | **83.10** |

