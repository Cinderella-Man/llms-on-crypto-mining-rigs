1164 evaluations on cards 0 to 8: the model's graph 0: 90, 1: 90, 2: 90, 3: 90, 4: 90, 5: 90, 6: 90, 7: 90, 8: 90; the draft's graphs 354 (card 8: 354), its last card 8
main passes per piece (cut at pauses over 3000 ms): 90; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 90 | 0 | 89 | 2: 1, 3: 1, 4: 87 | 84 | 112.31 | 145.95 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (84 passes) |
|---|---:|
| routed experts | 19.45 |
| shared expert | 3.45 |
| hyper-connections (BF16) | 12.20 |
| router | 2.33 |
| attention and recurrent projections | 22.52 |
| Gated DeltaNet state and conv | 5.97 |
| attention (FLASH_ATTN_EXT) | 7.38 |
| other ops without weights | 9.42 |
| other weights | 0.77 |
| **sum** | **83.49** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (84 passes) |
|---|---:|
| routed experts | 0.87 |
| shared expert | 0.17 |
| hyper-connections (BF16) | 0.52 |
| router | 0.10 |
| attention and recurrent projections | 0.86 |
| Gated DeltaNet state and conv | 0.17 |
| attention (FLASH_ATTN_EXT) | 0.66 |
| output layer | 3.12 |
| other ops without weights | 1.35 |
| other weights | 0.15 |
| **sum** | **7.97** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (84 passes) |
|---|---:|
| routed experts | 20.32 |
| shared expert | 3.62 |
| hyper-connections (BF16) | 12.73 |
| router | 2.43 |
| attention and recurrent projections | 23.38 |
| Gated DeltaNet state and conv | 6.14 |
| attention (FLASH_ATTN_EXT) | 8.04 |
| output layer | 3.12 |
| other ops without weights | 10.77 |
| other weights | 0.92 |
| **sum** | **91.46** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (84 passes) |
|---|---:|
| GATED_DELTA_NET | 5.78 |
| copies of the PLE conv history (cache_ple_r) | 0.01 |
| routed experts | 19.45 |
| shared expert, router, hyper-connections | 17.98 |
| everything else | 40.28 |
| **sum** | **83.49** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (84 passes) |
|---|---:|
| the head's product | 3.12 |
| the sampling chain after the product | 0.82 |
| the output's hyper-connection products | 0.11 |
| GATED_DELTA_NET | 0.16 |
| routed experts | 0.87 |
| shared expert, router, hyper-connections | 0.79 |
| everything else | 2.10 |
| **sum** | **7.97** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 84 of 84, 231 launch groups)

| Position | verify-r1 (84 passes) |
|---|---:|
| before the head's product | 4.03 |
| the head's product | 3.12 |
| after the head's product | 0.82 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (84 passes) |
|---|---:|
| MUL_MAT | 39.55 (699) |
| TOP_K | 0.50 (11) |
| GET_ROWS | 1.95 (188) |
| GATED_DELTA_NET | 5.78 (35) |
| SOFTPLUS | 0.08 (35) |
| SWIGLU | -0.00 (2) |
| SILU | 0.17 (93) |
| CPY | 0.55 (103) |
| SSM_CONV | 0.19 (35) |
| SIGMOID | 0.17 (93) |
| FLASH_ATTN_EXT | 7.38 (11) |
| CLAMP | 0.00 (1) |
| SCALE | 1.52 (196) |
| RANGE_MASK | 0.02 (8) |
| the other 18 ops | 25.64 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (84 passes) |
|---|---:|
| MUL_MAT | 4.85 (34) |
| TOP_K | 0.35 (5) |
| PAD | 0.21 (1) |
| STEP | 0.01 (4) |
| GET_ROWS | 0.14 (31) |
| GATED_DELTA_NET | 0.16 (1) |
| SOFTPLUS | 0.00 (1) |
| SILU | 0.00 (5) |
| CPY | 0.05 (12) |
| SSM_CONV | 0.01 (1) |
| SIGMOID | 0.01 (5) |
| LOG | 0.01 (4) |
| FLASH_ATTN_EXT | 0.66 (1) |
| CLAMP | 0.01 (4) |
| the other 19 ops | 1.50 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 129 | `ADD node_8287` | 0.003 |
| 130 | `ADD node_8289` | 0.005 |
| 131 | `SCALE result_norm` | 0.003 |
| 132 | `MUL_MAT output:q5_K:2560x248320` | 3.124 |
| 133 | `PAD node_8292` | 0.214 |
| 134 | `FILL node_8294` | 0.008 |
| 135 | `SET_ROWS _(reshaped)_(view)` | 0.002 |
| 136 | `ADD node_8298` | 0.029 |
| 137 | `TOP_K top_k` | 0.077 |
| 138 | `GET_ROWS top_k_rows` | 0.007 |
| 139 | `ARGSORT top_p_sorted_idx` | 0.002 |
| 140 | `GET_ROWS top_p_candidates` | 0.007 |
| 141 | `GET_ROWS top_p_sorted_logits` | 0.002 |
| 142 | `SOFT_MAX top_p_softmax` | 0.005 |
| 143 | `CUMSUM top_p_cdf` | 0.006 |
| 144 | `SCALE top_p_cdf_scaled` | 0.003 |
| 145 | `STEP top_p_mask` | 0.004 |
| 146 | `SUM top_p_index_f32` | 0.004 |
| 147 | `CLAMP node_8316` | 0.005 |
| 148 | `SCALE top_p_ones` | 0.003 |
| 149 | `CPY _(copy)` | 0.003 |
| 150 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 151 | `LOG top_p_bias` | 0.005 |
| 152 | `ADD top_p_logits` | 0.003 |
| 153 | `ARGMAX temp_max_idx` | 0.003 |
| 154 | `GET_ROWS node_8326` | 0.003 |
| 155 | `GET_ROWS node_8329` | 0.003 |
| 156 | `ARGMAX greedy_argmax` | 0.002 |
| 157 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 158 | `FILL node_8334` | 0.007 |
| 159 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 160 | `ADD node_8338` | 0.029 |
| 161 | `TOP_K top_k` | 0.077 |
| 162 | `GET_ROWS top_k_rows` | 0.004 |
| 163 | `ARGSORT top_p_sorted_idx` | 0.002 |
| 164 | `GET_ROWS top_p_candidates` | 0.005 |
| 165 | `GET_ROWS top_p_sorted_logits` | 0.002 |
| 166 | `SOFT_MAX top_p_softmax` | 0.003 |
| 167 | `CUMSUM top_p_cdf` | 0.003 |
| 168 | `SCALE top_p_cdf_scaled` | 0.002 |
| 169 | `STEP top_p_mask` | 0.003 |
| 170 | `SUM top_p_index_f32` | 0.003 |
| 171 | `CLAMP node_8356` | 0.002 |
| 172 | `SCALE top_p_ones` | 0.003 |
| 173 | `CPY _(copy)` | 0.003 |
| 174 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 175 | `LOG top_p_bias` | 0.002 |
| 176 | `ADD top_p_logits` | 0.003 |
| 177 | `ARGMAX temp_max_idx` | 0.002 |
| 178 | `GET_ROWS node_8366` | 0.003 |
| 179 | `GET_ROWS node_8369` | 0.002 |
| 180 | `ARGMAX greedy_argmax` | 0.003 |
| 181 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 182 | `FILL node_8374` | 0.008 |
| 183 | `SET_ROWS _(reshaped)_(view)` | 0.002 |
| 184 | `ADD node_8378` | 0.029 |
| 185 | `TOP_K top_k` | 0.075 |
| 186 | `GET_ROWS top_k_rows` | 0.002 |
| 187 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 188 | `GET_ROWS top_p_candidates` | 0.003 |
| 189 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 190 | `SOFT_MAX top_p_softmax` | 0.001 |
| 191 | `CUMSUM top_p_cdf` | 0.000 |
| 192 | `SCALE top_p_cdf_scaled` | -0.000 |
| 193 | `STEP top_p_mask` | 0.000 |
| 194 | `SUM top_p_index_f32` | 0.000 |
| 195 | `CLAMP node_8396` | -0.000 |
| 196 | `SCALE top_p_ones` | -0.001 |
| 197 | `CPY _(copy)` | -0.000 |
| 198 | `SET_ROWS top_p_mask_(reshaped)_(view)` | -0.000 |
| 199 | `LOG top_p_bias` | 0.000 |
| 200 | `ADD top_p_logits` | 0.000 |
| 201 | `ARGMAX temp_max_idx` | 0.000 |
| 202 | `GET_ROWS node_8406` | 0.000 |
| 203 | `GET_ROWS node_8409` | 0.000 |
| 204 | `ARGMAX greedy_argmax` | -0.000 |
| 205 | `GET_ROWS greedy_sampled_token` | 0.001 |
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
| 218 | `SUM top_p_index_f32` | -0.000 |
| 219 | `CLAMP node_8436` | 0.000 |
| 220 | `SCALE top_p_ones` | 0.000 |
| 221 | `CPY _(copy)` | -0.000 |
| 222 | `SET_ROWS top_p_mask_(reshaped)_(view)` | -0.000 |
| 223 | `LOG top_p_bias` | -0.000 |
| 224 | `ADD top_p_logits` | 0.000 |
| 225 | `ARGMAX temp_max_idx` | 0.000 |
| 226 | `GET_ROWS node_8446` | 0.000 |
| 227 | `GET_ROWS node_8449` | 0.000 |
| 228 | `ARGMAX greedy_argmax` | -0.000 |
| 229 | `GET_ROWS greedy_sampled_token` | -0.000 |
| 230 | `SET_ROWS h_nextn_dev_(view)` | 0.007 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (84 passes) |
|---|---:|
| 0 | 11.19 |
| 1 | 11.30 |
| 2 | 10.73 |
| 3 | 11.52 |
| 4 | 8.49 |
| 5 | 10.38 |
| 6 | 9.67 |
| 7 | 10.22 |
| 8 | 7.97 |
| **all** | **91.46** |

