1174 evaluations on cards 0 to 8: the model's graph 0: 91, 1: 91, 2: 91, 3: 91, 4: 91, 5: 91, 6: 91, 7: 91, 8: 91; the draft's graphs 355 (card 8: 355), its last card 8
main passes per piece (cut at pauses over 3000 ms): 91; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 91 | 1 | 89 | 2: 1, 3: 1, 4: 86, 5: 1 | 84 | 109.96 | 142.50 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (84 passes) |
|---|---:|
| routed experts | 19.42 |
| shared expert | 3.45 |
| hyper-connections (BF16) | 12.30 |
| router | 2.35 |
| attention and recurrent projections | 22.39 |
| Gated DeltaNet state and conv | 8.68 |
| attention (FLASH_ATTN_EXT) | 7.39 |
| other ops without weights | 6.88 |
| other weights | 0.76 |
| **sum** | **83.63** |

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
| other ops without weights | 1.36 |
| other weights | 0.15 |
| **sum** | **8.03** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (84 passes) |
|---|---:|
| routed experts | 20.29 |
| shared expert | 3.62 |
| hyper-connections (BF16) | 12.83 |
| router | 2.45 |
| attention and recurrent projections | 23.22 |
| Gated DeltaNet state and conv | 8.93 |
| attention (FLASH_ATTN_EXT) | 8.04 |
| output layer | 3.13 |
| other ops without weights | 8.25 |
| other weights | 0.91 |
| **sum** | **91.66** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (84 passes) |
|---|---:|
| GATED_DELTA_NET | 8.68 |
| GDN_CONV | 0.75 |
| copies of the PLE conv history (cache_ple_r) | 0.07 |
| routed experts | 19.42 |
| shared expert, router, hyper-connections | 18.10 |
| everything else | 36.61 |
| **sum** | **83.63** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (84 passes) |
|---|---:|
| the head's product | 3.13 |
| the sampling chain after the product | 0.88 |
| the output's hyper-connection products | 0.10 |
| GATED_DELTA_NET | 0.25 |
| GDN_CONV | 0.02 |
| routed experts | 0.87 |
| shared expert, router, hyper-connections | 0.80 |
| everything else | 1.98 |
| **sum** | **8.03** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 84 of 84, 221 launch groups)

| Position | verify-r1 (84 passes) |
|---|---:|
| before the head's product | 4.02 |
| the head's product | 3.13 |
| after the head's product | 0.88 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (84 passes) |
|---|---:|
| CONT | 0.51 (39) |
| FLASH_ATTN_EXT | 7.39 (11) |
| GDN_CONV | 0.75 (35) |
| ARANGE | 0.00 (1) |
| TOP_K | 0.50 (11) |
| MUL_MAT_ID | 19.42 (92) |
| SIGMOID | 0.18 (93) |
| SGN | 0.00 (1) |
| RANGE_MASK | 0.02 (8) |
| RMS_NORM | 0.94 (174) |
| DSV4_HC_PRE | 0.52 (92) |
| CONCAT | 0.15 (12) |
| SWIGLU | -0.00 (2) |
| SUM_ROWS | 0.00 (1) |
| the other 19 ops | 53.25 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (84 passes) |
|---|---:|
| CONT | 0.02 (4) |
| FLASH_ATTN_EXT | 0.65 (1) |
| GDN_CONV | 0.02 (1) |
| TOP_K | 0.36 (5) |
| CUMSUM | 0.01 (4) |
| MUL_MAT_ID | 0.87 (4) |
| SIGMOID | 0.01 (5) |
| ARGSORT | 0.01 (4) |
| RANGE_MASK | 0.00 (1) |
| STEP | 0.01 (4) |
| RMS_NORM | 0.06 (10) |
| DSV4_HC_PRE | 0.02 (4) |
| CONCAT | 0.00 (1) |
| SUM | 0.01 (4) |
| the other 19 ops | 5.97 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 119 | `ADD node_6381` | 0.005 |
| 120 | `ADD node_6383` | 0.007 |
| 121 | `SCALE result_norm` | 0.008 |
| 122 | `MUL_MAT output:q5_K:2560x248320` | 3.126 |
| 123 | `PAD node_6386` | 0.213 |
| 124 | `FILL node_6388` | 0.014 |
| 125 | `SET_ROWS _(reshaped)_(view)` | 0.004 |
| 126 | `ADD node_6392` | 0.042 |
| 127 | `TOP_K top_k` | 0.086 |
| 128 | `GET_ROWS top_k_rows` | 0.004 |
| 129 | `ARGSORT top_p_sorted_idx` | 0.005 |
| 130 | `GET_ROWS top_p_candidates` | 0.007 |
| 131 | `GET_ROWS top_p_sorted_logits` | 0.007 |
| 132 | `SOFT_MAX top_p_softmax` | 0.008 |
| 133 | `CUMSUM top_p_cdf` | 0.004 |
| 134 | `SCALE top_p_cdf_scaled` | 0.008 |
| 135 | `STEP top_p_mask` | 0.005 |
| 136 | `SUM top_p_index_f32` | 0.007 |
| 137 | `CLAMP node_6410` | 0.006 |
| 138 | `SCALE top_p_ones` | 0.005 |
| 139 | `CPY _(copy)` | 0.005 |
| 140 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 141 | `LOG top_p_bias` | 0.003 |
| 142 | `ADD top_p_logits` | 0.004 |
| 143 | `ARGMAX temp_max_idx` | 0.003 |
| 144 | `GET_ROWS node_6420` | 0.003 |
| 145 | `GET_ROWS node_6423` | 0.003 |
| 146 | `ARGMAX greedy_argmax` | 0.003 |
| 147 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 148 | `FILL node_6428` | 0.007 |
| 149 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 150 | `ADD node_6432` | 0.029 |
| 151 | `TOP_K top_k` | 0.077 |
| 152 | `GET_ROWS top_k_rows` | 0.004 |
| 153 | `ARGSORT top_p_sorted_idx` | 0.002 |
| 154 | `GET_ROWS top_p_candidates` | 0.005 |
| 155 | `GET_ROWS top_p_sorted_logits` | 0.003 |
| 156 | `SOFT_MAX top_p_softmax` | 0.003 |
| 157 | `CUMSUM top_p_cdf` | 0.003 |
| 158 | `SCALE top_p_cdf_scaled` | 0.003 |
| 159 | `STEP top_p_mask` | 0.003 |
| 160 | `SUM top_p_index_f32` | 0.003 |
| 161 | `CLAMP node_6450` | 0.003 |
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
| 173 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 174 | `ADD node_6472` | 0.029 |
| 175 | `TOP_K top_k` | 0.075 |
| 176 | `GET_ROWS top_k_rows` | 0.002 |
| 177 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 178 | `GET_ROWS top_p_candidates` | 0.003 |
| 179 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 180 | `SOFT_MAX top_p_softmax` | 0.001 |
| 181 | `CUMSUM top_p_cdf` | 0.001 |
| 182 | `SCALE top_p_cdf_scaled` | -0.000 |
| 183 | `STEP top_p_mask` | 0.000 |
| 184 | `SUM top_p_index_f32` | 0.001 |
| 185 | `CLAMP node_6490` | -0.000 |
| 186 | `SCALE top_p_ones` | -0.000 |
| 187 | `CPY _(copy)` | 0.000 |
| 188 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 189 | `LOG top_p_bias` | 0.000 |
| 190 | `ADD top_p_logits` | 0.000 |
| 191 | `ARGMAX temp_max_idx` | 0.000 |
| 192 | `GET_ROWS node_6500` | 0.000 |
| 193 | `GET_ROWS node_6503` | 0.000 |
| 194 | `ARGMAX greedy_argmax` | 0.000 |
| 195 | `GET_ROWS greedy_sampled_token` | 0.000 |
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
| 206 | `SCALE top_p_cdf_scaled` | 0.000 |
| 207 | `STEP top_p_mask` | 0.000 |
| 208 | `SUM top_p_index_f32` | 0.000 |
| 209 | `CLAMP node_6530` | 0.000 |
| 210 | `SCALE top_p_ones` | 0.000 |
| 211 | `CPY _(copy)` | -0.000 |
| 212 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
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
| 0 | 11.22 |
| 1 | 11.31 |
| 2 | 10.73 |
| 3 | 11.50 |
| 4 | 8.55 |
| 5 | 10.43 |
| 6 | 9.68 |
| 7 | 10.21 |
| 8 | 8.03 |
| **all** | **91.66** |

