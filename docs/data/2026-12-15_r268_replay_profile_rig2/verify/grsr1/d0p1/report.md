1421 evaluations on cards 0 to 8: the model's graph 0: 110, 1: 110, 2: 110, 3: 110, 4: 110, 5: 110, 6: 110, 7: 110, 8: 110; the draft's graphs 431 (card 8: 431), its last card 8
main passes per piece (cut at pauses over 3000 ms): 110; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 110 | 1 | 108 | 1: 1, 4: 106, 5: 1 | 104 | 103.65 | 136.54 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (104 passes) |
|---|---:|
| routed experts | 19.13 |
| shared expert | 3.43 |
| hyper-connections (BF16) | 12.24 |
| router | 2.30 |
| attention and recurrent projections | 22.35 |
| Gated DeltaNet state and conv | 5.80 |
| attention (FLASH_ATTN_EXT) | 0.90 |
| other ops without weights | 8.55 |
| other weights | 0.77 |
| **sum** | **75.47** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (104 passes) |
|---|---:|
| routed experts | 0.83 |
| shared expert | 0.17 |
| hyper-connections (BF16) | 0.53 |
| router | 0.10 |
| attention and recurrent projections | 0.83 |
| Gated DeltaNet state and conv | 0.17 |
| attention (FLASH_ATTN_EXT) | 0.08 |
| output layer | 3.12 |
| other ops without weights | 1.32 |
| other weights | 0.15 |
| **sum** | **7.29** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (104 passes) |
|---|---:|
| routed experts | 19.96 |
| shared expert | 3.59 |
| hyper-connections (BF16) | 12.76 |
| router | 2.41 |
| attention and recurrent projections | 23.18 |
| Gated DeltaNet state and conv | 5.96 |
| attention (FLASH_ATTN_EXT) | 0.98 |
| output layer | 3.12 |
| other ops without weights | 9.87 |
| other weights | 0.93 |
| **sum** | **82.76** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (104 passes) |
|---|---:|
| GATED_DELTA_NET | 5.61 |
| copies of the PLE conv history (cache_ple_r) | 0.01 |
| routed experts | 19.13 |
| shared expert, router, hyper-connections | 17.97 |
| everything else | 32.76 |
| **sum** | **75.47** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (104 passes) |
|---|---:|
| the head's product | 3.12 |
| the sampling chain after the product | 0.84 |
| the output's hyper-connection products | 0.11 |
| GATED_DELTA_NET | 0.16 |
| routed experts | 0.83 |
| shared expert, router, hyper-connections | 0.80 |
| everything else | 1.44 |
| **sum** | **7.29** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 104 of 104, 231 launch groups)

| Position | verify-r1 (104 passes) |
|---|---:|
| before the head's product | 3.33 |
| the head's product | 3.12 |
| after the head's product | 0.84 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (104 passes) |
|---|---:|
| DSV4_HC_PRE | 0.49 (92) |
| SET_ROWS | 0.19 (49) |
| RANGE_MASK | 0.02 (8) |
| REPEAT | 0.01 (2) |
| CLAMP | 0.00 (1) |
| GATED_DELTA_NET | 5.61 (35) |
| SQRT | 0.00 (1) |
| SCALE | 1.53 (196) |
| LIGHTNING_INDEXER | 0.12 (11) |
| SIGMOID | 0.18 (93) |
| MUL_MAT_ID | 19.13 (92) |
| MUL_MAT | 39.33 (699) |
| ROPE | 0.14 (44) |
| ADD | 0.29 (119) |
| the other 18 ops | 8.43 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (104 passes) |
|---|---:|
| DSV4_HC_PRE | 0.02 (4) |
| SET_ROWS | 0.03 (14) |
| RANGE_MASK | 0.00 (1) |
| CUMSUM | 0.01 (4) |
| PAD | 0.21 (1) |
| LOG | 0.01 (4) |
| CLAMP | 0.01 (4) |
| GATED_DELTA_NET | 0.16 (1) |
| SCALE | 0.08 (19) |
| LIGHTNING_INDEXER | 0.01 (1) |
| SIGMOID | 0.01 (5) |
| MUL_MAT_ID | 0.83 (4) |
| STEP | 0.01 (4) |
| MUL_MAT | 4.83 (34) |
| the other 19 ops | 1.07 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 129 | `ADD node_8287` | 0.002 |
| 130 | `ADD node_8289` | 0.002 |
| 131 | `SCALE result_norm` | 0.003 |
| 132 | `MUL_MAT output:q5_K:2560x248320` | 3.121 |
| 133 | `PAD node_8292` | 0.214 |
| 134 | `FILL node_8294` | 0.009 |
| 135 | `SET_ROWS _(reshaped)_(view)` | 0.002 |
| 136 | `ADD node_8298` | 0.031 |
| 137 | `TOP_K top_k` | 0.080 |
| 138 | `GET_ROWS top_k_rows` | 0.006 |
| 139 | `ARGSORT top_p_sorted_idx` | 0.003 |
| 140 | `GET_ROWS top_p_candidates` | 0.005 |
| 141 | `GET_ROWS top_p_sorted_logits` | 0.005 |
| 142 | `SOFT_MAX top_p_softmax` | 0.008 |
| 143 | `CUMSUM top_p_cdf` | 0.008 |
| 144 | `SCALE top_p_cdf_scaled` | 0.005 |
| 145 | `STEP top_p_mask` | 0.003 |
| 146 | `SUM top_p_index_f32` | 0.006 |
| 147 | `CLAMP node_8316` | 0.005 |
| 148 | `SCALE top_p_ones` | 0.004 |
| 149 | `CPY _(copy)` | 0.004 |
| 150 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.004 |
| 151 | `LOG top_p_bias` | 0.004 |
| 152 | `ADD top_p_logits` | 0.003 |
| 153 | `ARGMAX temp_max_idx` | 0.003 |
| 154 | `GET_ROWS node_8326` | 0.003 |
| 155 | `GET_ROWS node_8329` | 0.003 |
| 156 | `ARGMAX greedy_argmax` | 0.003 |
| 157 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 158 | `FILL node_8334` | 0.008 |
| 159 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 160 | `ADD node_8338` | 0.029 |
| 161 | `TOP_K top_k` | 0.077 |
| 162 | `GET_ROWS top_k_rows` | 0.004 |
| 163 | `ARGSORT top_p_sorted_idx` | 0.003 |
| 164 | `GET_ROWS top_p_candidates` | 0.005 |
| 165 | `GET_ROWS top_p_sorted_logits` | 0.003 |
| 166 | `SOFT_MAX top_p_softmax` | 0.003 |
| 167 | `CUMSUM top_p_cdf` | 0.003 |
| 168 | `SCALE top_p_cdf_scaled` | 0.003 |
| 169 | `STEP top_p_mask` | 0.003 |
| 170 | `SUM top_p_index_f32` | 0.003 |
| 171 | `CLAMP node_8356` | 0.003 |
| 172 | `SCALE top_p_ones` | 0.003 |
| 173 | `CPY _(copy)` | 0.003 |
| 174 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 175 | `LOG top_p_bias` | 0.003 |
| 176 | `ADD top_p_logits` | 0.003 |
| 177 | `ARGMAX temp_max_idx` | 0.003 |
| 178 | `GET_ROWS node_8366` | 0.003 |
| 179 | `GET_ROWS node_8369` | 0.003 |
| 180 | `ARGMAX greedy_argmax` | 0.003 |
| 181 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 182 | `FILL node_8374` | 0.008 |
| 183 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 184 | `ADD node_8378` | 0.029 |
| 185 | `TOP_K top_k` | 0.076 |
| 186 | `GET_ROWS top_k_rows` | 0.002 |
| 187 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 188 | `GET_ROWS top_p_candidates` | 0.003 |
| 189 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 190 | `SOFT_MAX top_p_softmax` | 0.002 |
| 191 | `CUMSUM top_p_cdf` | 0.001 |
| 192 | `SCALE top_p_cdf_scaled` | -0.000 |
| 193 | `STEP top_p_mask` | 0.001 |
| 194 | `SUM top_p_index_f32` | 0.000 |
| 195 | `CLAMP node_8396` | -0.000 |
| 196 | `SCALE top_p_ones` | 0.000 |
| 197 | `CPY _(copy)` | -0.000 |
| 198 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 199 | `LOG top_p_bias` | 0.000 |
| 200 | `ADD top_p_logits` | 0.000 |
| 201 | `ARGMAX temp_max_idx` | -0.000 |
| 202 | `GET_ROWS node_8406` | 0.000 |
| 203 | `GET_ROWS node_8409` | 0.000 |
| 204 | `ARGMAX greedy_argmax` | 0.000 |
| 205 | `GET_ROWS greedy_sampled_token` | 0.000 |
| 206 | `FILL node_8414` | 0.005 |
| 207 | `SET_ROWS _(reshaped)_(view)` | -0.000 |
| 208 | `ADD node_8418` | 0.027 |
| 209 | `TOP_K top_k` | 0.074 |
| 210 | `GET_ROWS top_k_rows` | 0.002 |
| 211 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 212 | `GET_ROWS top_p_candidates` | 0.002 |
| 213 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 214 | `SOFT_MAX top_p_softmax` | 0.001 |
| 215 | `CUMSUM top_p_cdf` | 0.001 |
| 216 | `SCALE top_p_cdf_scaled` | -0.000 |
| 217 | `STEP top_p_mask` | 0.000 |
| 218 | `SUM top_p_index_f32` | 0.001 |
| 219 | `CLAMP node_8436` | -0.000 |
| 220 | `SCALE top_p_ones` | -0.000 |
| 221 | `CPY _(copy)` | 0.000 |
| 222 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 223 | `LOG top_p_bias` | 0.000 |
| 224 | `ADD top_p_logits` | 0.000 |
| 225 | `ARGMAX temp_max_idx` | 0.000 |
| 226 | `GET_ROWS node_8446` | 0.000 |
| 227 | `GET_ROWS node_8449` | 0.000 |
| 228 | `ARGMAX greedy_argmax` | -0.000 |
| 229 | `GET_ROWS greedy_sampled_token` | 0.001 |
| 230 | `SET_ROWS h_nextn_dev_(view)` | 0.007 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (104 passes) |
|---|---:|
| 0 | 10.37 |
| 1 | 9.81 |
| 2 | 10.03 |
| 3 | 10.08 |
| 4 | 7.78 |
| 5 | 9.65 |
| 6 | 8.28 |
| 7 | 9.48 |
| 8 | 7.29 |
| **all** | **82.76** |

