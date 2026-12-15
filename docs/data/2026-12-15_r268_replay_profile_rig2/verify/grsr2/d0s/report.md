1255 evaluations on cards 0 to 8: the model's graph 0: 97, 1: 97, 2: 97, 3: 97, 4: 97, 5: 97, 6: 97, 7: 97, 8: 97; the draft's graphs 382 (card 8: 382), its last card 8
main passes per piece (cut at pauses over 3000 ms): 97; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 97 | 0 | 96 | 1: 1, 4: 95 | 92 | 103.93 | 135.94 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (92 passes) |
|---|---:|
| routed experts | 18.93 |
| shared expert | 3.45 |
| hyper-connections (BF16) | 12.24 |
| router | 2.31 |
| attention and recurrent projections | 22.41 |
| Gated DeltaNet state and conv | 5.91 |
| attention (FLASH_ATTN_EXT) | 0.93 |
| other ops without weights | 8.69 |
| other weights | 0.77 |
| **sum** | **75.64** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (92 passes) |
|---|---:|
| routed experts | 0.83 |
| shared expert | 0.17 |
| hyper-connections (BF16) | 0.52 |
| router | 0.10 |
| attention and recurrent projections | 0.83 |
| Gated DeltaNet state and conv | 0.17 |
| attention (FLASH_ATTN_EXT) | 0.08 |
| output layer | 3.12 |
| other ops without weights | 1.39 |
| other weights | 0.15 |
| **sum** | **7.36** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (92 passes) |
|---|---:|
| routed experts | 19.76 |
| shared expert | 3.62 |
| hyper-connections (BF16) | 12.76 |
| router | 2.41 |
| attention and recurrent projections | 23.24 |
| Gated DeltaNet state and conv | 6.07 |
| attention (FLASH_ATTN_EXT) | 1.02 |
| output layer | 3.12 |
| other ops without weights | 10.09 |
| other weights | 0.92 |
| **sum** | **83.01** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (92 passes) |
|---|---:|
| GATED_DELTA_NET | 5.72 |
| copies of the PLE conv history (cache_ple_r) | 0.01 |
| routed experts | 18.93 |
| shared expert, router, hyper-connections | 18.00 |
| everything else | 33.00 |
| **sum** | **75.64** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (92 passes) |
|---|---:|
| the head's product | 3.12 |
| the sampling chain after the product | 0.90 |
| the output's hyper-connection products | 0.11 |
| GATED_DELTA_NET | 0.16 |
| routed experts | 0.83 |
| shared expert, router, hyper-connections | 0.79 |
| everything else | 1.45 |
| **sum** | **7.36** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 92 of 92, 247 launch groups)

| Position | verify-r1 (92 passes) |
|---|---:|
| before the head's product | 3.34 |
| the head's product | 3.12 |
| after the head's product | 0.90 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (92 passes) |
|---|---:|
| CPY | 0.56 (103) |
| REPEAT | 0.01 (2) |
| CONCAT | 0.89 (47) |
| RANGE_MASK | 0.02 (8) |
| MUL | 0.53 (134) |
| SGN | 0.00 (1) |
| ROPE | 0.13 (44) |
| ABS | 0.00 (1) |
| SSM_CONV | 0.19 (35) |
| LIGHTNING_INDEXER | 0.12 (11) |
| MUL_MAT | 39.45 (699) |
| MUL_MAT_ID | 18.93 (92) |
| CONT | 1.27 (75) |
| SQRT | 0.00 (1) |
| the other 18 ops | 13.53 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (92 passes) |
|---|---:|
| CPY | 0.06 (16) |
| CONCAT | 0.06 (2) |
| RANGE_MASK | 0.00 (1) |
| MUL | 0.02 (5) |
| ROPE | 0.02 (4) |
| SSM_CONV | 0.01 (1) |
| LIGHTNING_INDEXER | 0.01 (1) |
| MUL_MAT | 4.82 (34) |
| SUB | 0.01 (4) |
| MUL_MAT_ID | 0.83 (4) |
| CONT | 0.04 (5) |
| ARGSORT | 0.03 (4) |
| SCALE | 0.09 (23) |
| SET_ROWS | 0.03 (14) |
| the other 19 ops | 1.33 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 129 | `ADD node_8287` | 0.006 |
| 130 | `ADD node_8289` | 0.007 |
| 131 | `SCALE result_norm` | 0.010 |
| 132 | `MUL_MAT output:q5_K:2560x248320` | 3.120 |
| 133 | `PAD node_8292` | 0.215 |
| 134 | `FILL node_8294` | 0.007 |
| 135 | `SET_ROWS _(reshaped)_(view)` | 0.004 |
| 136 | `ADD node_8298` | 0.030 |
| 137 | `TOP_K top_k` | 0.081 |
| 138 | `GET_ROWS top_k_rows` | 0.005 |
| 139 | `ARGSORT top_p_sorted_idx` | 0.010 |
| 140 | `GET_ROWS top_p_candidates` | 0.008 |
| 141 | `GET_ROWS top_p_sorted_logits` | 0.004 |
| 142 | `SOFT_MAX top_p_softmax` | 0.006 |
| 143 | `CUMSUM top_p_cdf` | 0.004 |
| 144 | `SCALE top_p_cdf_scaled` | 0.003 |
| 145 | `STEP top_p_mask` | 0.003 |
| 146 | `SUM top_p_index_f32` | 0.003 |
| 147 | `CLAMP node_8316` | 0.003 |
| 148 | `SCALE top_p_ones` | 0.003 |
| 149 | `CPY _(copy)` | 0.003 |
| 150 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.002 |
| 151 | `LOG top_p_bias` | 0.002 |
| 152 | `ADD top_p_logits` | 0.002 |
| 153 | `SOFT_MAX dist_probs` | 0.003 |
| 154 | `CUMSUM dist_cumsum` | 0.002 |
| 155 | `SUB dist_cumsum` | 0.003 |
| 156 | `STEP dist_mask` | 0.002 |
| 157 | `SUM dist_index_f32` | 0.003 |
| 158 | `CLAMP node_8330` | 0.003 |
| 159 | `SCALE node_8331` | 0.003 |
| 160 | `CPY dist_index_i32` | 0.003 |
| 161 | `GET_ROWS dist_sampled_token` | 0.003 |
| 162 | `FILL node_8335` | 0.008 |
| 163 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 164 | `ADD node_8339` | 0.029 |
| 165 | `TOP_K top_k` | 0.081 |
| 166 | `GET_ROWS top_k_rows` | 0.005 |
| 167 | `ARGSORT top_p_sorted_idx` | 0.009 |
| 168 | `GET_ROWS top_p_candidates` | 0.005 |
| 169 | `GET_ROWS top_p_sorted_logits` | 0.003 |
| 170 | `SOFT_MAX top_p_softmax` | 0.004 |
| 171 | `CUMSUM top_p_cdf` | 0.003 |
| 172 | `SCALE top_p_cdf_scaled` | 0.003 |
| 173 | `STEP top_p_mask` | 0.003 |
| 174 | `SUM top_p_index_f32` | 0.002 |
| 175 | `CLAMP node_8357` | 0.002 |
| 176 | `SCALE top_p_ones` | 0.003 |
| 177 | `CPY _(copy)` | 0.002 |
| 178 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.002 |
| 179 | `LOG top_p_bias` | 0.002 |
| 180 | `ADD top_p_logits` | 0.003 |
| 181 | `SOFT_MAX dist_probs` | 0.003 |
| 182 | `CUMSUM dist_cumsum` | 0.002 |
| 183 | `SUB dist_cumsum` | 0.003 |
| 184 | `STEP dist_mask` | 0.003 |
| 185 | `SUM dist_index_f32` | 0.003 |
| 186 | `CLAMP node_8371` | 0.002 |
| 187 | `SCALE node_8372` | 0.002 |
| 188 | `CPY dist_index_i32` | 0.003 |
| 189 | `GET_ROWS dist_sampled_token` | 0.003 |
| 190 | `FILL node_8376` | 0.008 |
| 191 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 192 | `ADD node_8380` | 0.029 |
| 193 | `TOP_K top_k` | 0.081 |
| 194 | `GET_ROWS top_k_rows` | 0.005 |
| 195 | `ARGSORT top_p_sorted_idx` | 0.009 |
| 196 | `GET_ROWS top_p_candidates` | 0.005 |
| 197 | `GET_ROWS top_p_sorted_logits` | 0.003 |
| 198 | `SOFT_MAX top_p_softmax` | 0.004 |
| 199 | `CUMSUM top_p_cdf` | 0.003 |
| 200 | `SCALE top_p_cdf_scaled` | 0.002 |
| 201 | `STEP top_p_mask` | -0.000 |
| 202 | `SUM top_p_index_f32` | -0.000 |
| 203 | `CLAMP node_8398` | 0.000 |
| 204 | `SCALE top_p_ones` | -0.000 |
| 205 | `CPY _(copy)` | -0.000 |
| 206 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 207 | `LOG top_p_bias` | -0.000 |
| 208 | `ADD top_p_logits` | 0.000 |
| 209 | `SOFT_MAX dist_probs` | 0.000 |
| 210 | `CUMSUM dist_cumsum` | -0.000 |
| 211 | `SUB dist_cumsum` | 0.000 |
| 212 | `STEP dist_mask` | -0.000 |
| 213 | `SUM dist_index_f32` | -0.000 |
| 214 | `CLAMP node_8412` | -0.000 |
| 215 | `SCALE node_8413` | 0.000 |
| 216 | `CPY dist_index_i32` | -0.000 |
| 217 | `GET_ROWS dist_sampled_token` | 0.001 |
| 218 | `FILL node_8417` | 0.006 |
| 219 | `SET_ROWS _(reshaped)_(view)` | 0.000 |
| 220 | `ADD node_8421` | 0.027 |
| 221 | `TOP_K top_k` | 0.077 |
| 222 | `GET_ROWS top_k_rows` | 0.003 |
| 223 | `ARGSORT top_p_sorted_idx` | 0.006 |
| 224 | `GET_ROWS top_p_candidates` | 0.003 |
| 225 | `GET_ROWS top_p_sorted_logits` | 0.001 |
| 226 | `SOFT_MAX top_p_softmax` | 0.001 |
| 227 | `CUMSUM top_p_cdf` | 0.001 |
| 228 | `SCALE top_p_cdf_scaled` | -0.000 |
| 229 | `STEP top_p_mask` | -0.000 |
| 230 | `SUM top_p_index_f32` | 0.000 |
| 231 | `CLAMP node_8439` | -0.001 |
| 232 | `SCALE top_p_ones` | -0.000 |
| 233 | `CPY _(copy)` | -0.000 |
| 234 | `SET_ROWS top_p_mask_(reshaped)_(view)` | -0.000 |
| 235 | `LOG top_p_bias` | -0.000 |
| 236 | `ADD top_p_logits` | 0.000 |
| 237 | `SOFT_MAX dist_probs` | -0.000 |
| 238 | `CUMSUM dist_cumsum` | 0.000 |
| 239 | `SUB dist_cumsum` | 0.000 |
| 240 | `STEP dist_mask` | -0.000 |
| 241 | `SUM dist_index_f32` | -0.000 |
| 242 | `CLAMP node_8453` | 0.000 |
| 243 | `SCALE node_8454` | -0.000 |
| 244 | `CPY dist_index_i32` | -0.000 |
| 245 | `GET_ROWS dist_sampled_token` | 0.000 |
| 246 | `SET_ROWS h_nextn_dev_(view)` | 0.007 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (92 passes) |
|---|---:|
| 0 | 10.43 |
| 1 | 9.92 |
| 2 | 9.95 |
| 3 | 10.10 |
| 4 | 7.78 |
| 5 | 9.70 |
| 6 | 8.27 |
| 7 | 9.50 |
| 8 | 7.36 |
| **all** | **83.01** |

