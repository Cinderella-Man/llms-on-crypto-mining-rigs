1421 evaluations on cards 0 to 8: the model's graph 0: 110, 1: 110, 2: 110, 3: 110, 4: 110, 5: 110, 6: 110, 7: 110, 8: 110; the draft's graphs 431 (card 8: 431), its last card 8
main passes per piece (cut at pauses over 3000 ms): 110; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 110 | 1 | 108 | 1: 1, 4: 106, 5: 1 | 104 | 103.72 | 135.60 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (104 passes) |
|---|---:|
| routed experts | 19.12 |
| shared expert | 3.43 |
| hyper-connections (BF16) | 12.22 |
| router | 2.30 |
| attention and recurrent projections | 22.31 |
| Gated DeltaNet state and conv | 5.79 |
| attention (FLASH_ATTN_EXT) | 0.90 |
| other ops without weights | 8.61 |
| other weights | 0.77 |
| **sum** | **75.45** |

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
| other ops without weights | 1.31 |
| other weights | 0.15 |
| **sum** | **7.29** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (104 passes) |
|---|---:|
| routed experts | 19.95 |
| shared expert | 3.60 |
| hyper-connections (BF16) | 12.75 |
| router | 2.40 |
| attention and recurrent projections | 23.14 |
| Gated DeltaNet state and conv | 5.96 |
| attention (FLASH_ATTN_EXT) | 0.98 |
| output layer | 3.12 |
| other ops without weights | 9.92 |
| other weights | 0.92 |
| **sum** | **82.73** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (104 passes) |
|---|---:|
| GATED_DELTA_NET | 5.60 |
| copies of the PLE conv history (cache_ple_r) | 0.01 |
| routed experts | 19.12 |
| shared expert, router, hyper-connections | 17.95 |
| everything else | 32.77 |
| **sum** | **75.45** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (104 passes) |
|---|---:|
| the head's product | 3.12 |
| the sampling chain after the product | 0.84 |
| the output's hyper-connection products | 0.11 |
| GATED_DELTA_NET | 0.16 |
| routed experts | 0.83 |
| shared expert, router, hyper-connections | 0.80 |
| everything else | 1.43 |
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
| SILU | 0.20 (93) |
| SUM_ROWS | 0.00 (1) |
| LIGHTNING_INDEXER | 0.11 (11) |
| ROPE | 0.14 (44) |
| CPY | 0.59 (103) |
| TOP_K_MASK | 0.09 (11) |
| RMS_NORM | 1.12 (244) |
| MUL | 0.50 (134) |
| ABS | 0.00 (1) |
| CLAMP | 0.00 (1) |
| MUL_MAT | 39.26 (699) |
| SIGMOID | 0.18 (93) |
| SOFTPLUS | 0.07 (35) |
| MUL_MAT_ID | 19.12 (92) |
| the other 18 ops | 14.06 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (104 passes) |
|---|---:|
| SILU | 0.01 (5) |
| LIGHTNING_INDEXER | 0.01 (1) |
| STEP | 0.01 (4) |
| ROPE | 0.02 (4) |
| CPY | 0.05 (12) |
| TOP_K_MASK | 0.01 (1) |
| CUMSUM | 0.01 (4) |
| RMS_NORM | 0.07 (12) |
| MUL | 0.02 (5) |
| CLAMP | 0.01 (4) |
| MUL_MAT | 4.83 (34) |
| SIGMOID | 0.01 (5) |
| SOFTPLUS | 0.00 (1) |
| MUL_MAT_ID | 0.83 (4) |
| the other 19 ops | 1.40 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 129 | `ADD node_8287` | 0.002 |
| 130 | `ADD node_8289` | 0.004 |
| 131 | `SCALE result_norm` | 0.003 |
| 132 | `MUL_MAT output:q5_K:2560x248320` | 3.122 |
| 133 | `PAD node_8292` | 0.213 |
| 134 | `FILL node_8294` | 0.009 |
| 135 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 136 | `ADD node_8298` | 0.031 |
| 137 | `TOP_K top_k` | 0.079 |
| 138 | `GET_ROWS top_k_rows` | 0.007 |
| 139 | `ARGSORT top_p_sorted_idx` | 0.002 |
| 140 | `GET_ROWS top_p_candidates` | 0.009 |
| 141 | `GET_ROWS top_p_sorted_logits` | 0.004 |
| 142 | `SOFT_MAX top_p_softmax` | 0.005 |
| 143 | `CUMSUM top_p_cdf` | 0.007 |
| 144 | `SCALE top_p_cdf_scaled` | 0.006 |
| 145 | `STEP top_p_mask` | 0.006 |
| 146 | `SUM top_p_index_f32` | 0.003 |
| 147 | `CLAMP node_8316` | 0.006 |
| 148 | `SCALE top_p_ones` | 0.003 |
| 149 | `CPY _(copy)` | 0.006 |
| 150 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 151 | `LOG top_p_bias` | 0.002 |
| 152 | `ADD top_p_logits` | 0.003 |
| 153 | `ARGMAX temp_max_idx` | 0.004 |
| 154 | `GET_ROWS node_8326` | 0.003 |
| 155 | `GET_ROWS node_8329` | 0.002 |
| 156 | `ARGMAX greedy_argmax` | 0.003 |
| 157 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 158 | `FILL node_8334` | 0.008 |
| 159 | `SET_ROWS _(reshaped)_(view)` | 0.002 |
| 160 | `ADD node_8338` | 0.029 |
| 161 | `TOP_K top_k` | 0.077 |
| 162 | `GET_ROWS top_k_rows` | 0.004 |
| 163 | `ARGSORT top_p_sorted_idx` | 0.002 |
| 164 | `GET_ROWS top_p_candidates` | 0.005 |
| 165 | `GET_ROWS top_p_sorted_logits` | 0.002 |
| 166 | `SOFT_MAX top_p_softmax` | 0.003 |
| 167 | `CUMSUM top_p_cdf` | 0.003 |
| 168 | `SCALE top_p_cdf_scaled` | 0.003 |
| 169 | `STEP top_p_mask` | 0.003 |
| 170 | `SUM top_p_index_f32` | 0.002 |
| 171 | `CLAMP node_8356` | 0.003 |
| 172 | `SCALE top_p_ones` | 0.003 |
| 173 | `CPY _(copy)` | 0.003 |
| 174 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.002 |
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
| 185 | `TOP_K top_k` | 0.075 |
| 186 | `GET_ROWS top_k_rows` | 0.002 |
| 187 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 188 | `GET_ROWS top_p_candidates` | 0.003 |
| 189 | `GET_ROWS top_p_sorted_logits` | -0.000 |
| 190 | `SOFT_MAX top_p_softmax` | 0.001 |
| 191 | `CUMSUM top_p_cdf` | 0.001 |
| 192 | `SCALE top_p_cdf_scaled` | -0.000 |
| 193 | `STEP top_p_mask` | 0.000 |
| 194 | `SUM top_p_index_f32` | 0.000 |
| 195 | `CLAMP node_8396` | -0.000 |
| 196 | `SCALE top_p_ones` | -0.000 |
| 197 | `CPY _(copy)` | -0.000 |
| 198 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 199 | `LOG top_p_bias` | 0.000 |
| 200 | `ADD top_p_logits` | 0.000 |
| 201 | `ARGMAX temp_max_idx` | -0.000 |
| 202 | `GET_ROWS node_8406` | 0.000 |
| 203 | `GET_ROWS node_8409` | 0.000 |
| 204 | `ARGMAX greedy_argmax` | -0.000 |
| 205 | `GET_ROWS greedy_sampled_token` | 0.000 |
| 206 | `FILL node_8414` | 0.005 |
| 207 | `SET_ROWS _(reshaped)_(view)` | -0.000 |
| 208 | `ADD node_8418` | 0.027 |
| 209 | `TOP_K top_k` | 0.074 |
| 210 | `GET_ROWS top_k_rows` | 0.002 |
| 211 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 212 | `GET_ROWS top_p_candidates` | 0.002 |
| 213 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 214 | `SOFT_MAX top_p_softmax` | 0.002 |
| 215 | `CUMSUM top_p_cdf` | 0.001 |
| 216 | `SCALE top_p_cdf_scaled` | -0.000 |
| 217 | `STEP top_p_mask` | -0.000 |
| 218 | `SUM top_p_index_f32` | 0.000 |
| 219 | `CLAMP node_8436` | 0.000 |
| 220 | `SCALE top_p_ones` | -0.000 |
| 221 | `CPY _(copy)` | -0.000 |
| 222 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 223 | `LOG top_p_bias` | -0.000 |
| 224 | `ADD top_p_logits` | 0.000 |
| 225 | `ARGMAX temp_max_idx` | 0.000 |
| 226 | `GET_ROWS node_8446` | 0.000 |
| 227 | `GET_ROWS node_8449` | 0.000 |
| 228 | `ARGMAX greedy_argmax` | -0.000 |
| 229 | `GET_ROWS greedy_sampled_token` | 0.000 |
| 230 | `SET_ROWS h_nextn_dev_(view)` | 0.007 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (104 passes) |
|---|---:|
| 0 | 10.37 |
| 1 | 9.84 |
| 2 | 10.01 |
| 3 | 10.09 |
| 4 | 7.77 |
| 5 | 9.67 |
| 6 | 8.26 |
| 7 | 9.44 |
| 8 | 7.29 |
| **all** | **82.73** |

