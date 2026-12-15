1398 evaluations on cards 0 to 8: the model's graph 0: 108, 1: 108, 2: 108, 3: 108, 4: 108, 5: 108, 6: 108, 7: 108, 8: 108; the draft's graphs 426 (card 8: 426), its last card 8
main passes per piece (cut at pauses over 3000 ms): 108; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 108 | 0 | 107 | 1: 1, 4: 106 | 103 | 103.83 | 135.57 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (103 passes) |
|---|---:|
| routed experts | 19.15 |
| shared expert | 3.44 |
| hyper-connections (BF16) | 12.25 |
| router | 2.31 |
| attention and recurrent projections | 22.39 |
| Gated DeltaNet state and conv | 5.82 |
| attention (FLASH_ATTN_EXT) | 0.90 |
| other ops without weights | 8.60 |
| other weights | 0.78 |
| **sum** | **75.64** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (103 passes) |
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

| Part | verify-r1 (103 passes) |
|---|---:|
| routed experts | 19.98 |
| shared expert | 3.61 |
| hyper-connections (BF16) | 12.78 |
| router | 2.41 |
| attention and recurrent projections | 23.22 |
| Gated DeltaNet state and conv | 5.99 |
| attention (FLASH_ATTN_EXT) | 0.98 |
| output layer | 3.12 |
| other ops without weights | 9.92 |
| other weights | 0.93 |
| **sum** | **82.93** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (103 passes) |
|---|---:|
| GATED_DELTA_NET | 5.62 |
| copies of the PLE conv history (cache_ple_r) | 0.01 |
| routed experts | 19.15 |
| shared expert, router, hyper-connections | 18.00 |
| everything else | 32.87 |
| **sum** | **75.64** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (103 passes) |
|---|---:|
| the head's product | 3.12 |
| the sampling chain after the product | 0.84 |
| the output's hyper-connection products | 0.11 |
| GATED_DELTA_NET | 0.16 |
| routed experts | 0.83 |
| shared expert, router, hyper-connections | 0.80 |
| everything else | 1.44 |
| **sum** | **7.29** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 103 of 103, 231 launch groups)

| Position | verify-r1 (103 passes) |
|---|---:|
| before the head's product | 3.32 |
| the head's product | 3.12 |
| after the head's product | 0.84 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (103 passes) |
|---|---:|
| SSM_CONV | 0.20 (35) |
| SWIGLU | -0.00 (2) |
| GATED_DELTA_NET | 5.62 (35) |
| MUL | 0.50 (134) |
| REPEAT | 0.01 (2) |
| ADD | 0.29 (119) |
| MUL_MAT | 39.39 (699) |
| TOP_K_MASK | 0.08 (11) |
| CONCAT | 0.85 (47) |
| SOFT_MAX | 0.50 (46) |
| RANGE_MASK | 0.02 (8) |
| DSV4_HC_PRE | 0.50 (92) |
| CONT | 1.26 (75) |
| LIGHTNING_INDEXER | 0.11 (11) |
| the other 18 ops | 26.30 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (103 passes) |
|---|---:|
| SSM_CONV | 0.01 (1) |
| GATED_DELTA_NET | 0.16 (1) |
| MUL | 0.02 (5) |
| STEP | 0.01 (4) |
| ADD | 0.15 (17) |
| MUL_MAT | 4.83 (34) |
| TOP_K_MASK | 0.01 (1) |
| SUM | 0.01 (4) |
| PAD | 0.21 (1) |
| CONCAT | 0.03 (2) |
| SOFT_MAX | 0.03 (6) |
| RANGE_MASK | 0.00 (1) |
| DSV4_HC_PRE | 0.02 (4) |
| CONT | 0.04 (5) |
| the other 19 ops | 1.76 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 129 | `ADD node_8287` | 0.004 |
| 130 | `ADD node_8289` | 0.003 |
| 131 | `SCALE result_norm` | 0.004 |
| 132 | `MUL_MAT output:q5_K:2560x248320` | 3.122 |
| 133 | `PAD node_8292` | 0.214 |
| 134 | `FILL node_8294` | 0.008 |
| 135 | `SET_ROWS _(reshaped)_(view)` | 0.002 |
| 136 | `ADD node_8298` | 0.031 |
| 137 | `TOP_K top_k` | 0.083 |
| 138 | `GET_ROWS top_k_rows` | 0.010 |
| 139 | `ARGSORT top_p_sorted_idx` | 0.006 |
| 140 | `GET_ROWS top_p_candidates` | 0.009 |
| 141 | `GET_ROWS top_p_sorted_logits` | 0.004 |
| 142 | `SOFT_MAX top_p_softmax` | 0.006 |
| 143 | `CUMSUM top_p_cdf` | 0.006 |
| 144 | `SCALE top_p_cdf_scaled` | 0.007 |
| 145 | `STEP top_p_mask` | 0.004 |
| 146 | `SUM top_p_index_f32` | 0.004 |
| 147 | `CLAMP node_8316` | 0.004 |
| 148 | `SCALE top_p_ones` | 0.003 |
| 149 | `CPY _(copy)` | 0.003 |
| 150 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 151 | `LOG top_p_bias` | 0.002 |
| 152 | `ADD top_p_logits` | 0.003 |
| 153 | `ARGMAX temp_max_idx` | 0.003 |
| 154 | `GET_ROWS node_8326` | 0.003 |
| 155 | `GET_ROWS node_8329` | 0.003 |
| 156 | `ARGMAX greedy_argmax` | 0.003 |
| 157 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 158 | `FILL node_8334` | 0.008 |
| 159 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 160 | `ADD node_8338` | 0.029 |
| 161 | `TOP_K top_k` | 0.078 |
| 162 | `GET_ROWS top_k_rows` | 0.004 |
| 163 | `ARGSORT top_p_sorted_idx` | 0.002 |
| 164 | `GET_ROWS top_p_candidates` | 0.005 |
| 165 | `GET_ROWS top_p_sorted_logits` | 0.002 |
| 166 | `SOFT_MAX top_p_softmax` | 0.003 |
| 167 | `CUMSUM top_p_cdf` | 0.003 |
| 168 | `SCALE top_p_cdf_scaled` | 0.003 |
| 169 | `STEP top_p_mask` | 0.003 |
| 170 | `SUM top_p_index_f32` | 0.003 |
| 171 | `CLAMP node_8356` | 0.002 |
| 172 | `SCALE top_p_ones` | 0.003 |
| 173 | `CPY _(copy)` | 0.003 |
| 174 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 175 | `LOG top_p_bias` | 0.002 |
| 176 | `ADD top_p_logits` | 0.003 |
| 177 | `ARGMAX temp_max_idx` | 0.003 |
| 178 | `GET_ROWS node_8366` | 0.003 |
| 179 | `GET_ROWS node_8369` | 0.003 |
| 180 | `ARGMAX greedy_argmax` | 0.003 |
| 181 | `GET_ROWS greedy_sampled_token` | 0.003 |
| 182 | `FILL node_8374` | 0.008 |
| 183 | `SET_ROWS _(reshaped)_(view)` | 0.002 |
| 184 | `ADD node_8378` | 0.029 |
| 185 | `TOP_K top_k` | 0.076 |
| 186 | `GET_ROWS top_k_rows` | 0.002 |
| 187 | `ARGSORT top_p_sorted_idx` | 0.000 |
| 188 | `GET_ROWS top_p_candidates` | 0.003 |
| 189 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 190 | `SOFT_MAX top_p_softmax` | 0.001 |
| 191 | `CUMSUM top_p_cdf` | 0.001 |
| 192 | `SCALE top_p_cdf_scaled` | -0.000 |
| 193 | `STEP top_p_mask` | 0.001 |
| 194 | `SUM top_p_index_f32` | 0.000 |
| 195 | `CLAMP node_8396` | -0.000 |
| 196 | `SCALE top_p_ones` | -0.000 |
| 197 | `CPY _(copy)` | -0.000 |
| 198 | `SET_ROWS top_p_mask_(reshaped)_(view)` | -0.000 |
| 199 | `LOG top_p_bias` | 0.000 |
| 200 | `ADD top_p_logits` | 0.000 |
| 201 | `ARGMAX temp_max_idx` | 0.000 |
| 202 | `GET_ROWS node_8406` | 0.000 |
| 203 | `GET_ROWS node_8409` | 0.000 |
| 204 | `ARGMAX greedy_argmax` | -0.000 |
| 205 | `GET_ROWS greedy_sampled_token` | 0.000 |
| 206 | `FILL node_8414` | 0.006 |
| 207 | `SET_ROWS _(reshaped)_(view)` | -0.000 |
| 208 | `ADD node_8418` | 0.027 |
| 209 | `TOP_K top_k` | 0.074 |
| 210 | `GET_ROWS top_k_rows` | 0.002 |
| 211 | `ARGSORT top_p_sorted_idx` | -0.000 |
| 212 | `GET_ROWS top_p_candidates` | 0.002 |
| 213 | `GET_ROWS top_p_sorted_logits` | -0.000 |
| 214 | `SOFT_MAX top_p_softmax` | 0.002 |
| 215 | `CUMSUM top_p_cdf` | 0.001 |
| 216 | `SCALE top_p_cdf_scaled` | -0.000 |
| 217 | `STEP top_p_mask` | -0.000 |
| 218 | `SUM top_p_index_f32` | 0.000 |
| 219 | `CLAMP node_8436` | -0.000 |
| 220 | `SCALE top_p_ones` | 0.000 |
| 221 | `CPY _(copy)` | -0.000 |
| 222 | `SET_ROWS top_p_mask_(reshaped)_(view)` | -0.000 |
| 223 | `LOG top_p_bias` | -0.000 |
| 224 | `ADD top_p_logits` | 0.000 |
| 225 | `ARGMAX temp_max_idx` | 0.000 |
| 226 | `GET_ROWS node_8446` | 0.000 |
| 227 | `GET_ROWS node_8449` | 0.000 |
| 228 | `ARGMAX greedy_argmax` | -0.000 |
| 229 | `GET_ROWS greedy_sampled_token` | 0.000 |
| 230 | `SET_ROWS h_nextn_dev_(view)` | 0.007 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (103 passes) |
|---|---:|
| 0 | 10.38 |
| 1 | 9.87 |
| 2 | 10.02 |
| 3 | 10.12 |
| 4 | 7.81 |
| 5 | 9.71 |
| 6 | 8.27 |
| 7 | 9.46 |
| 8 | 7.29 |
| **all** | **82.93** |

