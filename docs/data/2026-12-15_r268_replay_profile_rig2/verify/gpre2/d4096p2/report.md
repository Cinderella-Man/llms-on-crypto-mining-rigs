1164 evaluations on cards 0 to 8: the model's graph 0: 90, 1: 90, 2: 90, 3: 90, 4: 90, 5: 90, 6: 90, 7: 90, 8: 90; the draft's graphs 354 (card 8: 354), its last card 8
main passes per piece (cut at pauses over 3000 ms): 90; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 90 | 0 | 89 | 2: 1, 3: 1, 4: 87 | 84 | 109.87 | 141.38 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (84 passes) |
|---|---:|
| routed experts | 19.47 |
| shared expert | 3.44 |
| hyper-connections (BF16) | 12.32 |
| router | 2.35 |
| attention and recurrent projections | 22.39 |
| Gated DeltaNet state and conv | 8.68 |
| attention (FLASH_ATTN_EXT) | 7.39 |
| other ops without weights | 6.86 |
| other weights | 0.77 |
| **sum** | **83.67** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (84 passes) |
|---|---:|
| routed experts | 0.87 |
| shared expert | 0.17 |
| hyper-connections (BF16) | 0.53 |
| router | 0.10 |
| attention and recurrent projections | 0.82 |
| Gated DeltaNet state and conv | 0.25 |
| attention (FLASH_ATTN_EXT) | 0.65 |
| output layer | 3.13 |
| other ops without weights | 1.37 |
| other weights | 0.15 |
| **sum** | **8.03** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (84 passes) |
|---|---:|
| routed experts | 20.34 |
| shared expert | 3.61 |
| hyper-connections (BF16) | 12.85 |
| router | 2.45 |
| attention and recurrent projections | 23.21 |
| Gated DeltaNet state and conv | 8.93 |
| attention (FLASH_ATTN_EXT) | 8.04 |
| output layer | 3.13 |
| other ops without weights | 8.23 |
| other weights | 0.92 |
| **sum** | **91.70** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (84 passes) |
|---|---:|
| GATED_DELTA_NET | 8.68 |
| GDN_CONV | 0.74 |
| copies of the PLE conv history (cache_ple_r) | 0.07 |
| routed experts | 19.47 |
| shared expert, router, hyper-connections | 18.11 |
| everything else | 36.61 |
| **sum** | **83.67** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (84 passes) |
|---|---:|
| the head's product | 3.13 |
| the sampling chain after the product | 0.89 |
| the output's hyper-connection products | 0.10 |
| GATED_DELTA_NET | 0.25 |
| GDN_CONV | 0.02 |
| routed experts | 0.87 |
| shared expert, router, hyper-connections | 0.80 |
| everything else | 1.97 |
| **sum** | **8.03** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 84 of 84, 221 launch groups)

| Position | verify-r1 (84 passes) |
|---|---:|
| before the head's product | 4.01 |
| the head's product | 3.13 |
| after the head's product | 0.89 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (84 passes) |
|---|---:|
| CLAMP | 0.00 (1) |
| MUL_MAT | 39.50 (699) |
| ABS | 0.00 (1) |
| RANGE_MASK | 0.02 (8) |
| LIGHTNING_INDEXER | 0.57 (11) |
| SGN | 0.00 (1) |
| ROPE | 0.13 (44) |
| TOP_K_MASK | 0.10 (11) |
| SQRT | 0.00 (1) |
| SUM_ROWS | 0.00 (1) |
| GDN_CONV | 0.74 (35) |
| REPEAT | 0.01 (2) |
| DSV4_HC_PRE | 0.54 (92) |
| RMS_NORM | 0.91 (174) |
| the other 19 ops | 41.15 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (84 passes) |
|---|---:|
| CLAMP | 0.01 (4) |
| MUL_MAT | 4.82 (34) |
| RANGE_MASK | 0.00 (1) |
| LIGHTNING_INDEXER | 0.05 (1) |
| ARGMAX | 0.01 (8) |
| ROPE | 0.01 (4) |
| TOP_K_MASK | 0.01 (1) |
| CONT | 0.02 (4) |
| GDN_CONV | 0.02 (1) |
| DSV4_HC_PRE | 0.02 (4) |
| FILL | 0.03 (7) |
| RMS_NORM | 0.06 (10) |
| SUM | 0.01 (4) |
| SOFT_MAX | 0.04 (6) |
| the other 19 ops | 2.92 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 119 | `ADD node_6381` | 0.005 |
| 120 | `ADD node_6383` | 0.001 |
| 121 | `SCALE result_norm` | 0.006 |
| 122 | `MUL_MAT output:q5_K:2560x248320` | 3.128 |
| 123 | `PAD node_6386` | 0.213 |
| 124 | `FILL node_6388` | 0.008 |
| 125 | `SET_ROWS _(reshaped)_(view)` | 0.015 |
| 126 | `ADD node_6392` | 0.043 |
| 127 | `TOP_K top_k` | 0.085 |
| 128 | `GET_ROWS top_k_rows` | 0.007 |
| 129 | `ARGSORT top_p_sorted_idx` | 0.004 |
| 130 | `GET_ROWS top_p_candidates` | 0.011 |
| 131 | `GET_ROWS top_p_sorted_logits` | 0.006 |
| 132 | `SOFT_MAX top_p_softmax` | 0.010 |
| 133 | `CUMSUM top_p_cdf` | 0.014 |
| 134 | `SCALE top_p_cdf_scaled` | 0.007 |
| 135 | `STEP top_p_mask` | 0.007 |
| 136 | `SUM top_p_index_f32` | 0.004 |
| 137 | `CLAMP node_6410` | 0.004 |
| 138 | `SCALE top_p_ones` | 0.003 |
| 139 | `CPY _(copy)` | 0.003 |
| 140 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 141 | `LOG top_p_bias` | 0.003 |
| 142 | `ADD top_p_logits` | 0.003 |
| 143 | `ARGMAX temp_max_idx` | 0.002 |
| 144 | `GET_ROWS node_6420` | 0.003 |
| 145 | `GET_ROWS node_6423` | 0.003 |
| 146 | `ARGMAX greedy_argmax` | 0.003 |
| 147 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 148 | `FILL node_6428` | 0.007 |
| 149 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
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
| 172 | `FILL node_6468` | 0.008 |
| 173 | `SET_ROWS _(reshaped)_(view)` | 0.002 |
| 174 | `ADD node_6472` | 0.029 |
| 175 | `TOP_K top_k` | 0.075 |
| 176 | `GET_ROWS top_k_rows` | 0.002 |
| 177 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 178 | `GET_ROWS top_p_candidates` | 0.003 |
| 179 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 180 | `SOFT_MAX top_p_softmax` | 0.002 |
| 181 | `CUMSUM top_p_cdf` | 0.000 |
| 182 | `SCALE top_p_cdf_scaled` | -0.000 |
| 183 | `STEP top_p_mask` | 0.001 |
| 184 | `SUM top_p_index_f32` | 0.001 |
| 185 | `CLAMP node_6490` | -0.000 |
| 186 | `SCALE top_p_ones` | -0.000 |
| 187 | `CPY _(copy)` | 0.000 |
| 188 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 189 | `LOG top_p_bias` | 0.000 |
| 190 | `ADD top_p_logits` | 0.000 |
| 191 | `ARGMAX temp_max_idx` | 0.000 |
| 192 | `GET_ROWS node_6500` | 0.001 |
| 193 | `GET_ROWS node_6503` | 0.000 |
| 194 | `ARGMAX greedy_argmax` | 0.000 |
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
| 216 | `GET_ROWS node_6540` | 0.001 |
| 217 | `GET_ROWS node_6543` | 0.000 |
| 218 | `ARGMAX greedy_argmax` | 0.000 |
| 219 | `GET_ROWS greedy_sampled_token` | 0.000 |
| 220 | `SET_ROWS h_nextn_dev_(view)` | 0.007 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (84 passes) |
|---|---:|
| 0 | 11.24 |
| 1 | 11.31 |
| 2 | 10.73 |
| 3 | 11.51 |
| 4 | 8.55 |
| 5 | 10.42 |
| 6 | 9.69 |
| 7 | 10.22 |
| 8 | 8.03 |
| **all** | **91.70** |

